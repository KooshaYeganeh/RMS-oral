"""
RMS-ORAL: Clinical Decision System (updated)

Models
  1. YOLO11-N   - lightweight OPG detector (caries, periapical lesion, impacted tooth)
  2. YOLO26m    - 9-class OPG detector (OralXrays-9)
  3. EfficientNet/ViT - intraoral photo classifier
                  (healthy / benign / OPMD / cancer)

Modalities are kept separate:
  * OPG (panoramic X-ray)  -> YOLO detectors
  * Intraoral photograph   -> lesion classifier + existing decision engine

RESEARCH USE ONLY. The upstream licenses (CC BY-NC 4.0, AGPL-3.0) restrict
commercial use and none of the models are clinically validated.
"""

import os
import sys
import uuid
import base64
import io
import traceback
import warnings
from datetime import datetime

import numpy as np
import torch
from flask import Flask, request, jsonify, render_template
from PIL import Image
from werkzeug.utils import secure_filename
from huggingface_hub import hf_hub_download, list_repo_files

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from clinical.decision_engine import ClinicalDecisionEngine
from clinical.safety import SafetyChecker
from utils.image_quality import ImageQualityAssessor

torch.set_num_threads(2)
torch.set_num_interop_threads(1)


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = Config.UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
HF_TOKEN = os.environ.get("HF_TOKEN")  # needed for the gated lesion classifier
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RESEARCH_DISCLAIMER = (
    "Research/educational use only. Models are not clinically validated and "
    "carry non-commercial licenses (CC BY-NC 4.0 / AGPL-3.0). Findings must be "
    "confirmed by a qualified clinician."
)

quality_assessor = ImageQualityAssessor()
safety_checker = SafetyChecker()
decision_engine = ClinicalDecisionEngine()


# ======================================================================
# Model: YOLO OPG detectors
# ======================================================================
class OPGDetector:
    """Ultralytics detector pulled from the HF Hub. Loads lazily."""

    def __init__(self, key, repo_id, filename=None, license_="", imgsz=1024,
                 conf=0.25, description=""):
        self.key = key
        self.repo_id = repo_id
        self.filename = filename
        self.license = license_
        self.imgsz = imgsz
        self.conf = conf
        self.description = description
        self.model = None
        self.load_error = None

    def _resolve_weights(self):
        if self.filename:
            return hf_hub_download(self.repo_id, self.filename, token=HF_TOKEN)
        # Auto-discover: prefer best.pt, then any .pt, then .onnx
        files = list_repo_files(self.repo_id, token=HF_TOKEN)
        for pred in (lambda f: f.endswith("best.pt"),
                     lambda f: f.endswith(".pt"),
                     lambda f: f.endswith(".onnx")):
            match = next((f for f in files if pred(f)), None)
            if match:
                return hf_hub_download(self.repo_id, match, token=HF_TOKEN)
        raise FileNotFoundError(f"No weights (.pt/.onnx) found in {self.repo_id}")

    def load(self):
        if self.model is not None or self.load_error:
            return self.model is not None
        try:
            from ultralytics import YOLO
            print(f"[{self.key}] loading from {self.repo_id} ...")
            self.model = YOLO(self._resolve_weights())
            print(f"[{self.key}] ready. classes: {self.model.names}")
        except Exception as e:  # keep the app alive if one model fails
            self.load_error = str(e)
            print(f"[{self.key}] FAILED: {e}")
        return self.model is not None

    def detect(self, image, conf=None):
        if not self.load():
            raise RuntimeError(f"{self.key} unavailable: {self.load_error}")
        results = self.model.predict(
            source=np.array(image), imgsz=self.imgsz,
            conf=conf if conf is not None else self.conf,
            device=DEVICE, verbose=False,
        )
        r = results[0]
        names = self.model.names
        dets = []
        if r.boxes is not None:
            for box in r.boxes:
                cls = int(box.cls)
                dets.append({
                    "model": self.key,
                    "class_id": cls,
                    "class_name": names[cls],
                    "confidence": round(float(box.conf), 4),
                    "bbox": [round(v, 1) for v in box.xyxy.cpu().numpy()[0].tolist()],
                })
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        return dets, r

    def status(self):
        return {
            "loaded": self.model is not None,
            "error": self.load_error,
            "repo": self.repo_id,
            "license": self.license,
            "description": self.description,
        }


# Repo IDs can be overridden by env vars if upstream repos move.
OPG_MODELS = {
    "yolo11n": OPGDetector(
        key="yolo11n",
        repo_id=os.environ.get("YOLO11N_REPO", "zengzic/dental-panoramic-detector"),
        filename=os.environ.get("YOLO11N_FILE"),  # None = auto-discover
        license_="CC BY-NC 4.0",
        imgsz=1024, conf=0.25,
        description="Lightweight (5.2 MB): caries, periapical lesions, impacted teeth. mAP50 ~62.2%.",
    ),
    "yolo26m": OPGDetector(
        key="yolo26m",
        repo_id=os.environ.get("YOLO26M_REPO", "EuricoGVP/YOLO26_Dental_Detection"),
        filename=os.environ.get("YOLO26M_FILE"),
        license_="AGPL-3.0 (research/education only)",
        imgsz=1024, conf=0.25,
        description="9 classes (OralXrays-9): apical periodontitis, decay, wisdom teeth, missing teeth, implants, crowns, bridges, restorations.",
    ),
}
DEFAULT_OPG_MODEL = os.environ.get("DEFAULT_OPG_MODEL", "yolo11n")


def annotated_b64(result):
    """Render YOLO boxes onto the image and return a base64 JPEG."""
    arr = result.plot()  # BGR numpy
    img = Image.fromarray(arr[..., ::-1])
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def run_opg(image, model_choice="yolo11n", conf=None, annotate=True):
    """model_choice: yolo11n | yolo26m | both"""
    keys = list(OPG_MODELS) if model_choice == "both" else [model_choice]
    if any(k not in OPG_MODELS for k in keys):
        raise ValueError(f"Unknown model '{model_choice}'. Use: {list(OPG_MODELS)} or 'both'")

    all_dets, images, errors = [], {}, {}
    for k in keys:
        try:
            dets, raw = OPG_MODELS[k].detect(image, conf)
            all_dets.extend(dets)
            if annotate:
                images[k] = annotated_b64(raw)
        except Exception as e:
            errors[k] = str(e)

    summary = {}
    for d in all_dets:
        key = f"{d['model']}:{d['class_name']}"
        summary[key] = summary.get(key, 0) + 1

    return {
        "count": len(all_dets),
        "detections": all_dets,
        "summary": summary,
        "annotated_images": images,
        "errors": errors,
        "disclaimer": RESEARCH_DISCLAIMER,
    }


# ======================================================================
# Model: oral lesion classifier (intraoral photographs)
# ======================================================================
class OralLesionClassifier:
    """
    4-class classifier: healthy / benign / OPMD / cancer.

    Gated repo: accept the conditions on Hugging Face and set HF_TOKEN.
    The checkpoint layout is defined by the upstream project
    (github.com/FerSaiyan/oral-lesion-multisource-classification). This
    loader supports a timm state_dict and a TorchScript file; set
    LESION_FILE / LESION_ARCH to match the checkpoint you choose.
    """
    LABELS = ["healthy", "benign", "opmd", "cancer"]  # verify order vs. upstream config

    def __init__(self):
        self.repo_id = os.environ.get("LESION_REPO", "Fertroll10/oral-lesions-multisource-classification")
        self.filename = os.environ.get("LESION_FILE")  # e.g. the EfficientNet-B3 checkpoint
        self.arch = os.environ.get("LESION_ARCH", "efficientnet_b3")  # or vit_base_patch16_224
        self.img_size = int(os.environ.get("LESION_IMG_SIZE", "300"))  # 300 for B3, 224 for ViT-B
        self.model = None
        self.load_error = None
        self.license = "CC BY-NC 4.0 (gated)"

    def load(self):
        if self.model is not None or self.load_error:
            return self.model is not None
        try:
            import timm
            if not self.filename:
                files = list_repo_files(self.repo_id, token=HF_TOKEN)
                cands = [f for f in files if f.endswith((".pt", ".pth", ".bin", ".safetensors"))]
                if not cands:
                    raise FileNotFoundError("No checkpoint found; set LESION_FILE")
                pref = [f for f in cands if self.arch.split("_")[0] in f.lower()]
                self.filename = (pref or cands)[0]
            path = hf_hub_download(self.repo_id, self.filename, token=HF_TOKEN)

            try:
                model = torch.jit.load(path, map_location=DEVICE)
            except Exception:
                model = timm.create_model(self.arch, pretrained=False,
                                          num_classes=len(self.LABELS))
                if path.endswith(".safetensors"):
                    from safetensors.torch import load_file
                    state = load_file(path)
                else:
                    state = torch.load(path, map_location="cpu", weights_only=True)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                state = {k.replace("module.", "", 1): v for k, v in state.items()}
                model.load_state_dict(state, strict=False)
            self.model = model.to(DEVICE).eval()
            print(f"[lesion] ready ({self.arch}, {self.filename})")
        except Exception as e:
            self.load_error = str(e)
            print(f"[lesion] FAILED: {e}")
        return self.model is not None

    def _preprocess(self, image):
        img = image.resize((self.img_size, self.img_size), Image.BICUBIC)
        x = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
        return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

    @torch.no_grad()
    def predict(self, image):
        if not self.load():
            raise RuntimeError(f"Lesion classifier unavailable: {self.load_error}")
        probs = torch.softmax(self.model(self._preprocess(image)), dim=1)[0].cpu().numpy()
        order = np.argsort(-probs)
        top = int(order[0])
        entropy = float(-(probs * np.log(probs + 1e-9)).sum() / np.log(len(probs)))
        return {
            "label": self.LABELS[top],
            "confidence": round(float(probs[top]), 4),
            "probabilities": {self.LABELS[i]: round(float(probs[i]), 4) for i in range(len(self.LABELS))},
            "normalized_entropy": round(entropy, 4),  # 0 = certain, 1 = uniform
            "needs_urgent_review": self.LABELS[top] in ("opmd", "cancer")
                                   or float(probs[3]) >= 0.15,
            "disclaimer": RESEARCH_DISCLAIMER,
        }

    def status(self):
        return {"loaded": self.model is not None, "error": self.load_error,
                "repo": self.repo_id, "arch": self.arch, "license": self.license}


lesion_classifier = OralLesionClassifier()


# ======================================================================
# Helpers
# ======================================================================
def convert_to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, torch.Tensor):
        return obj.cpu().numpy().tolist()
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_to_serializable(i) for i in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def safe_jsonify(data):
    try:
        return jsonify(convert_to_serializable(data))
    except Exception as e:
        return jsonify({"error": f"Serialization error: {e}"}), 500


def load_upload(file_storage, persist=False):
    """Validate extension, open as RGB. Optionally save under a safe unique name."""
    name = secure_filename(file_storage.filename or "")
    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"Unsupported file type '{ext}'")
    if persist:
        path = os.path.join(app.config["UPLOAD_FOLDER"], f"{uuid.uuid4().hex}{ext}")
        file_storage.save(path)
        return Image.open(path).convert("RGB")
    return Image.open(file_storage).convert("RGB")


def parse_conf(value):
    try:
        return min(max(float(value), 0.01), 0.99) if value else None
    except ValueError:
        return None


# ======================================================================
# Routes
# ======================================================================
@app.route("/", methods=["GET", "POST"])
def index():
    """Intraoral photo analysis: decision engine + lesion classifier."""
    result, error = None, None
    try:
        if request.method == "POST":
            file = request.files.get("image")
            if not file:
                return jsonify({"error": "no image"}), 400

            image = load_upload(file, persist=True)
            patient_id = request.form.get("patient_id")

            analysis = decision_engine.analyze(image, patient_id)

            # Intraoral classifier (optional - degrades gracefully)
            try:
                analysis["lesion_classification"] = lesion_classifier.predict(image)
            except Exception as e:
                analysis["lesion_classification"] = {"error": str(e)}

            if analysis.get("success", False):
                safe = convert_to_serializable(analysis)

                tracking = safe.get("tracking")
                if isinstance(tracking, dict):
                    for key in ("size_percentage", "size_change", "previous_area", "current_area"):
                        if tracking.get(key) is not None:
                            try:
                                tracking[key] = float(tracking[key])
                            except (ValueError, TypeError):
                                tracking[key] = 0.0

                result = {
                    "risk_score": safe.get("risk_score", 0),
                    "risk_level": safe.get("risk_level", "low"),
                    "risk_message": safe.get("risk_message", ""),
                    "lesion_count": safe.get("lesion_count", 0),
                    "clinical_terms": ", ".join(safe.get("clinical_features", {}).get("terms", [])),
                    "recommendation": safe.get("recommendation", ""),
                    "explanation": safe.get("explanation", ""),
                    "uncertainty": safe.get("uncertainty", 0),
                    "differential": safe.get("differential", []),
                    "guidelines": safe.get("guidelines", []),
                    "multi_labels": safe.get("multi_labels", {}),
                    "lesion_classification": safe.get("lesion_classification"),
                    "tracking": tracking,
                    "report": safe.get("report", ""),
                    "disclaimer": RESEARCH_DISCLAIMER,
                    "detailed": safe,
                }
            else:
                error = analysis.get("error", "Analysis failed")
    except Exception as e:
        error = str(e)
        traceback.print_exc()
    return render_template("index.html", result=result, error=error)


@app.route("/opg-detection", methods=["GET", "POST"])
def opg_detection():
    """Panoramic X-ray detection page. Form fields: image, model, conf."""
    result, error = None, None
    try:
        if request.method == "POST":
            file = request.files.get("image")
            if not file:
                return render_template("opg_detection.html", error="No image uploaded",
                                       models=OPG_MODELS)
            image = load_upload(file)
            result = run_opg(
                image,
                model_choice=request.form.get("model", DEFAULT_OPG_MODEL),
                conf=parse_conf(request.form.get("conf")),
            )
    except Exception as e:
        error = str(e)
        traceback.print_exc()
    return render_template("opg_detection.html", result=result, error=error,
                           models=OPG_MODELS, default_model=DEFAULT_OPG_MODEL)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Intraoral photo: decision engine + 4-class lesion classifier."""
    try:
        file = request.files.get("image")
        if not file:
            return jsonify({"error": "no image"}), 400
        image = load_upload(file)
        result = decision_engine.analyze(image, request.form.get("patient_id"))
        try:
            result["lesion_classification"] = lesion_classifier.predict(image)
        except Exception as e:
            result["lesion_classification"] = {"error": str(e)}
        return safe_jsonify(result)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/classify-lesion", methods=["POST"])
def api_classify_lesion():
    """Intraoral photo -> healthy / benign / OPMD / cancer."""
    try:
        file = request.files.get("image")
        if not file:
            return jsonify({"error": "no image"}), 400
        return safe_jsonify({"success": True, **lesion_classifier.predict(load_upload(file))})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 503


@app.route("/api/opg", methods=["POST"])
def api_opg():
    """
    Panoramic X-ray detection.
    form: image, model=yolo11n|yolo26m|both, conf=0.25, annotate=true|false
    """
    try:
        file = request.files.get("image")
        if not file:
            return jsonify({"error": "no image"}), 400
        out = run_opg(
            load_upload(file),
            model_choice=request.form.get("model", DEFAULT_OPG_MODEL),
            conf=parse_conf(request.form.get("conf")),
            annotate=request.form.get("annotate", "true").lower() == "true",
        )
        return safe_jsonify({"success": True, **out})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/health", methods=["GET"])
def api_health():
    return {
        "status": "ok",
        "device": DEVICE,
        "engine_models": decision_engine.get_model_status(),
        "opg_models": {k: m.status() for k, m in OPG_MODELS.items()},
        "lesion_classifier": lesion_classifier.status(),
        "timestamp": datetime.now().isoformat(),
    }


@app.route("/api/track/<patient_id>", methods=["GET"])
def api_track(patient_id):
    history = decision_engine.tracking_history.get(patient_id, [])
    return safe_jsonify({"success": True, "patient_id": patient_id,
                         "history": history, "count": len(history)})


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print("=" * 60)
    print("RMS-ORAL: Clinical Decision System (research build)")
    print(f"Device: {DEVICE} | OPG default: {DEFAULT_OPG_MODEL}")
    print("=" * 60)
    # Warm the detectors at startup so the first request isn't slow
    # (skip the Flask reloader's parent process in debug mode).
    if not debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        OPG_MODELS[DEFAULT_OPG_MODEL].load()
    app.run(host="0.0.0.0", port=5005, debug=debug)
