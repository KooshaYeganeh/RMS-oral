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
import logging
import threading
from datetime import datetime, timezone

import numpy as np
import torch
from flask import Flask, request, jsonify, render_template
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.utils import secure_filename
from pathlib import Path
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from clinical.decision_engine import ClinicalDecisionEngine
from clinical.safety import SafetyChecker
from utils.image_quality import ImageQualityAssessor

# Keep CPU thread usage predictable on workstation and low-resource deployments.
try:
    torch.set_num_threads(max(1, int(os.environ.get("TORCH_NUM_THREADS", "2"))))
    torch.set_num_interop_threads(max(1, int(os.environ.get("TORCH_NUM_INTEROP_THREADS", "1"))))
except RuntimeError:
    pass  # PyTorch may already have initialized its thread pools.

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("rms_oral")


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = Config.UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
app.config["JSON_SORT_KEYS"] = False
app.config["MAX_IMAGE_PIXELS"] = int(os.environ.get("MAX_IMAGE_PIXELS", "40000000"))
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEVICE = os.environ.get("RMS_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.startswith("cuda") and not torch.cuda.is_available():
    logger.warning("CUDA requested but unavailable; falling back to CPU")
    DEVICE = "cpu"

APP_VERSION = os.environ.get("RMS_APP_VERSION", "development")
OPG_IMAGE_SIZE = int(os.environ.get("OPG_IMAGE_SIZE", "1024"))
OPG_CONFIDENCE = float(os.environ.get("OPG_CONFIDENCE", "0.25"))
PRELOAD_OPG_MODELS = os.environ.get("PRELOAD_OPG_MODELS", "default").lower()

YOLO11N_WEIGHTS = MODELS_DIR / "opg" / "yolo11n" / "best.pt"
YOLO26M_WEIGHTS = MODELS_DIR / "opg" / "yolo26m" / "best.pt"
EFFICIENTNET_DIR = MODELS_DIR / "intraoral" / "efficientnet-b3" / "EfficientNet-B3" / "pooled"
VIT_DIR = MODELS_DIR / "intraoral" / "vit-base" / "ViT-Base" / "pooled"

RESEARCH_DISCLAIMER = (
    "Research/educational use only. Models are not clinically validated and "
    "have different license obligations (including CC BY-NC 4.0 and AGPL-3.0); verify each model and dataset license before commercial deployment. Findings must be "
    "confirmed by a qualified clinician."
)

quality_assessor = ImageQualityAssessor()
safety_checker = SafetyChecker()
decision_engine = ClinicalDecisionEngine()


# ======================================================================
# Model: YOLO OPG detectors
# ======================================================================
# Model: local YOLO OPG detectors
# ======================================================================
class OPGDetector:
    """Ultralytics detector loaded from a local checkpoint."""

    def __init__(self, key, weights_path, license_="", imgsz=1024,
                 conf=0.25, description=""):
        self.key = key
        self.weights_path = Path(weights_path)
        self.license = license_
        self.imgsz = imgsz
        self.conf = conf
        self.description = description
        self.model = None
        self.load_error = None
        self._load_lock = threading.RLock()
        self._inference_lock = threading.RLock()
        self.loaded_at = None
        self.model_task = None
        self.class_names = None

    def _resolve_weights(self):
        path = self.weights_path
        if not path.is_absolute():
            path = BASE_DIR / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Local weights not found for {self.key}: {path}")
        if path.stat().st_size == 0:
            raise RuntimeError(f"Checkpoint is empty: {path}")
        return str(path)

    def load(self, retry=False):
        """Thread-safe, local-only checkpoint loading. Never downloads weights."""
        with self._load_lock:
            if self.model is not None:
                return True
            if self.load_error and not retry:
                return False
            try:
                from ultralytics import YOLO
                path = self._resolve_weights()
                logger.info("Loading %s checkpoint: %s", self.key, path)
                model = YOLO(path)
                task = getattr(model, "task", None)
                if task != "detect":
                    raise RuntimeError(f"{self.key}: expected detection checkpoint, got task={task!r}")
                self.model = model
                self.model_task = task
                self.class_names = model.names
                self.loaded_at = datetime.now(timezone.utc).isoformat()
                self.load_error = None
                logger.info("%s ready: task=%s classes=%s", self.key, task, self.class_names)
            except Exception as exc:
                self.model = None
                self.load_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Failed to load %s", self.key)
            return self.model is not None

    def detect(self, image, conf=None):
        if not self.load():
            raise RuntimeError(f"{self.key} unavailable: {self.load_error}")
        threshold = self.conf if conf is None else float(conf)
        if not 0.0 < threshold < 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1")
        # Ultralytics predictors share mutable state; serialize calls per model.
        with self._inference_lock:
            results = self.model.predict(
                source=np.asarray(image.convert("RGB")),
                imgsz=self.imgsz,
                conf=threshold,
                device=DEVICE,
                verbose=False,
                save=False,
                stream=False,
            )
        r = results[0]
        names = self.model.names
        dets = []
        if r.boxes is not None:
            for box in r.boxes:
                cls = int(box.cls.item())
                class_name = names.get(cls, str(cls)) if isinstance(names, dict) else names[cls]
                dets.append({
                    "model": self.key,
                    "class_id": cls,
                    "class_name": class_name,
                    "confidence": round(float(box.conf.item()), 4),
                    "bbox": [round(v, 1) for v in box.xyxy.detach().cpu().numpy()[0].tolist()],
                })
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        return dets, r

    def status(self):
        return {
            "loaded": self.model is not None,
            "error": self.load_error,
            "weights": str(self.weights_path),
            "weights_exist": self.weights_path.is_file(),
            "license": self.license,
            "description": self.description,
            "task": self.model_task,
            "classes": self.class_names,
            "loaded_at": self.loaded_at,
            "device": DEVICE,
        }


OPG_MODELS = {
    "yolo11n": OPGDetector(
        key="yolo11n",
        weights_path=YOLO11N_WEIGHTS,
        license_="CC BY-NC 4.0",
        imgsz=OPG_IMAGE_SIZE, conf=OPG_CONFIDENCE,
        description="Local YOLO11n panoramic dental X-ray detector.",
    ),
    "yolo26m": OPGDetector(
        key="yolo26m",
        weights_path=YOLO26M_WEIGHTS,
        license_="AGPL-3.0",
        imgsz=OPG_IMAGE_SIZE, conf=OPG_CONFIDENCE,
        description="Local YOLO26m panoramic dental X-ray detector.",
    ),
}
DEFAULT_OPG_MODEL = os.environ.get("DEFAULT_OPG_MODEL", "yolo26m")
if DEFAULT_OPG_MODEL not in OPG_MODELS:
    raise ValueError(f"Invalid DEFAULT_OPG_MODEL={DEFAULT_OPG_MODEL!r}; choose from {list(OPG_MODELS)}")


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

    if not any(k not in errors for k in keys):
        raise RuntimeError("All requested OPG models failed: " + "; ".join(
            f"{key}: {message}" for key, message in errors.items()
        ))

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
        "models_executed": [key for key in keys if key not in errors],
        "disclaimer": RESEARCH_DISCLAIMER,
    }


# ======================================================================
# Model: oral lesion classifier (intraoral photographs)
# ======================================================================
# Models: local intraoral classifiers (EfficientNet-B3 + ViT-Base)
# ======================================================================
# Published output order from the upstream model card:
# benign_lesion, cancer, healthy, opmd.
LESION_LABELS = ["benign_lesion", "cancer", "healthy", "opmd"]


def _config_value(config, *keys, default=None):
    for key in keys:
        value = config.get(key)
        if value is not None:
            return value
    return default


def _labels_from_config(config):
    for key in ("class_order", "class_names", "labels", "classes"):
        value = config.get(key)
        if isinstance(value, list) and len(value) == 4:
            return [str(x) for x in value]
    class_to_idx = config.get("class_to_idx")
    if isinstance(class_to_idx, dict) and len(class_to_idx) == 4:
        return [label for label, _ in sorted(class_to_idx.items(), key=lambda item: int(item[1]))]
    return list(LESION_LABELS)


def _resize_and_pad(image, image_size):
    """Match the upstream preprocessing: resize longest edge, then zero-pad square."""
    image = image.convert("RGB")
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")
    scale = float(image_size) / max(width, height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = image.resize((new_width, new_height), Image.BICUBIC)
    canvas = Image.new("RGB", (image_size, image_size), (0, 0, 0))
    canvas.paste(resized, ((image_size - new_width) // 2, (image_size - new_height) // 2))
    return canvas


class enetv2(torch.nn.Module):
    """EfficientNet wrapper matching the upstream checkpoint architecture."""
    def __init__(self, backbone, out_dim=4, dropout_rate=0.5):
        super().__init__()
        try:
            import geffnet
        except ImportError as exc:
            raise ImportError("EfficientNet requires geffnet; install with: pip install geffnet") from exc
        self.enet = geffnet.create_model(backbone.replace("-", "_"), pretrained=False)
        self.dropout = torch.nn.Dropout(float(dropout_rate))
        in_ch = self.enet.classifier.in_features
        self.myfc = torch.nn.Linear(in_ch, out_dim)
        self.enet.classifier = torch.nn.Identity()

    def extract(self, x):
        return self.enet(x)

    def forward(self, x):
        x = self.extract(x)
        if x.dim() == 4:
            x = x.squeeze(-1).squeeze(-1)
        return self.myfc(self.dropout(x))


class ViTFineTuner(torch.nn.Module):
    """ViT wrapper matching the upstream checkpoint architecture."""
    def __init__(self, model_name="vit_base_patch16_224", out_dim=4, dropout_rate=0.5):
        super().__init__()
        import timm
        self.vit_model = timm.create_model(model_name, pretrained=False)
        if hasattr(self.vit_model, "head") and isinstance(self.vit_model.head, torch.nn.Linear):
            num_features = self.vit_model.head.in_features
        elif hasattr(self.vit_model, "fc") and isinstance(self.vit_model.fc, torch.nn.Linear):
            num_features = self.vit_model.fc.in_features
        elif getattr(self.vit_model, "num_features", 0):
            num_features = self.vit_model.num_features
        elif hasattr(self.vit_model, "embed_dim"):
            num_features = self.vit_model.embed_dim
        else:
            raise AttributeError(f"Cannot determine feature dimension for {model_name}")
        self.vit_model.head = torch.nn.Linear(num_features, out_dim)
        self.dropout = torch.nn.Dropout(float(dropout_rate))

    def forward(self, x):
        features = self.vit_model.forward_features(x)
        return self.vit_model.head(self.dropout(features[:, 0]))


class LocalLesionModel:
    """A local checkpoint loaded using its matching upstream architecture and config."""
    def __init__(self, key, model_dir, expected_type, default_image_size, default_arch=None):
        self.key = key
        self.model_dir = Path(model_dir)
        self.config_path = self.model_dir / "config.json"
        self.weights_path = self.model_dir / "model.safetensors"
        self.expected_type = expected_type
        self.default_image_size = int(default_image_size)
        self.default_arch = default_arch
        self.config = {}
        self.labels = list(LESION_LABELS)
        self.image_size = self.default_image_size
        self.arch = default_arch
        self.model = None
        self.load_error = None

    def load(self):
        if self.model is not None or self.load_error:
            return self.model is not None
        try:
            if not self.config_path.is_file():
                raise FileNotFoundError(f"Missing config: {self.config_path}")
            if not self.weights_path.is_file():
                raise FileNotFoundError(f"Missing weights: {self.weights_path}")

            with self.config_path.open("r", encoding="utf-8") as handle:
                self.config = json.load(handle)

            model_type = str(_config_value(self.config, "model_type", default="")).lower()
            if model_type and model_type != self.expected_type:
                raise ValueError(
                    f"{self.key}: config model_type={model_type!r}; expected {self.expected_type!r}"
                )

            self.labels = _labels_from_config(self.config)
            preprocessing_cfg = self.config.get("preprocessing", {})
            if not isinstance(preprocessing_cfg, dict):
                preprocessing_cfg = {}
            image_size = _config_value(
                self.config, "img_size", "image_size", "input_size",
                default=_config_value(
                    preprocessing_cfg, "img_size", "image_size", "input_size",
                    default=self.default_image_size
                )
            )
            self.image_size = int(image_size)
            dropout_rate = float(_config_value(
                self.config, "dropout_rate", "dropout", default=0.5
            ))

            from safetensors.torch import load_file
            state_dict = load_file(str(self.weights_path), device="cpu")

            if self.expected_type == "effnet":
                self.arch = _config_value(
                    self.config, "enet_backbone", "backbone", default=self.default_arch
                )
                if not self.arch:
                    raise ValueError("EfficientNet config does not specify enet_backbone")
                model = enetv2(self.arch, out_dim=len(self.labels), dropout_rate=dropout_rate)
            else:
                self.arch = _config_value(
                    self.config, "vit_model_name", "model_name", default=self.default_arch
                )
                if not self.arch:
                    raise ValueError("ViT config does not specify vit_model_name")
                model = ViTFineTuner(self.arch, out_dim=len(self.labels), dropout_rate=dropout_rate)

            # The upstream repository specifies strict=True for these released state_dicts.
            model.load_state_dict(state_dict, strict=True)
            self.model = model.to(DEVICE).eval()
            print(
                f"[{self.key}] ready: arch={self.arch}, "
                f"image_size={self.image_size}, labels={self.labels}"
            )
        except Exception as exc:
            self.load_error = str(exc)
            print(f"[{self.key}] FAILED: {exc}")
        return self.model is not None

    def preprocess(self, image):
        padded = _resize_and_pad(image, self.image_size)
        x = np.asarray(padded, dtype=np.float32) / 255.0
        preprocessing = self.config.get("preprocessing", {})
        if not isinstance(preprocessing, dict):
            preprocessing = {}
        normalization = preprocessing.get("normalization", {})
        if not isinstance(normalization, dict):
            normalization = {}
        # Support both flat and nested config layouts used by model exporters.
        mean = normalization.get("mean", preprocessing.get(
            "mean", self.config.get("mean", [0.485, 0.456, 0.406])
        ))
        std = normalization.get("std", preprocessing.get(
            "std", self.config.get("std", [0.229, 0.224, 0.225])
        ))
        mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        if np.any(std == 0):
            raise ValueError(f"{self.key}: config contains zero standard deviation")
        x = (x - mean) / std
        return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

    @torch.no_grad()
    def predict(self, image):
        if not self.load():
            raise RuntimeError(f"{self.key} unavailable: {self.load_error}")
        logits = self.model(self.preprocess(image))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        if len(probs) != len(self.labels):
            raise RuntimeError(f"{self.key}: output count does not match class labels")

        top = int(np.argmax(probs))
        probability_map = {self.labels[i]: round(float(probs[i]), 4) for i in range(len(self.labels))}
        screening_score = sum(
            float(probs[i]) for i, label in enumerate(self.labels)
            if label.lower() in ("opmd", "cancer")
        )
        return {
            "model": self.key,
            "architecture": self.arch,
            "label": self.labels[top],
            "confidence": round(float(probs[top]), 4),
            "probabilities": probability_map,
            "screening_score_opmd_plus_cancer": round(screening_score, 4),
            "screening_flag": screening_score >= 0.5,
            "disclaimer": RESEARCH_DISCLAIMER,
        }

    def status(self):
        return {
            "loaded": self.model is not None,
            "error": self.load_error,
            "config": str(self.config_path),
            "weights": str(self.weights_path),
            "config_exists": self.config_path.is_file(),
            "weights_exist": self.weights_path.is_file(),
            "architecture": self.arch,
            "image_size": self.image_size,
            "labels": self.labels,
            "license": "CC BY-NC 4.0",
        }


class OralLesionClassifier:
    """Run both checkpoints separately; do not average unvalidated outputs."""
    def __init__(self):
        self.models = {
            "efficientnet_b3": LocalLesionModel(
                "efficientnet_b3", EFFICIENTNET_DIR, "effnet", 300,
                "tf_efficientnet_b3_ns"
            ),
            "vit_base": LocalLesionModel(
                "vit_base", VIT_DIR, "vit", 224,
                "vit_base_patch16_224"
            ),
        }

    def predict(self, image):
        predictions, errors = {}, {}
        for key, model in self.models.items():
            try:
                predictions[key] = model.predict(image)
            except Exception as exc:
                errors[key] = str(exc)

        if not predictions:
            raise RuntimeError(
                "No intraoral classifier could run: " +
                "; ".join(f"{key}: {error}" for key, error in errors.items())
            )

        primary_key = "efficientnet_b3" if "efficientnet_b3" in predictions else next(iter(predictions))
        primary = dict(predictions[primary_key])
        primary.update({
            "primary_model": primary_key,
            "model_predictions": predictions,
            "model_errors": errors,
            "needs_urgent_review": bool(primary["screening_flag"]),
            "disclaimer": RESEARCH_DISCLAIMER,
        })
        return primary

    def status(self):
        return {
            "models": {key: model.status() for key, model in self.models.items()},
            "license": "CC BY-NC 4.0",
            "note": "Each checkpoint is reported independently; no ensemble averaging.",
        }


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
    """Validate and normalize an uploaded image; never trust its filename alone."""
    name = secure_filename(file_storage.filename or "upload")
    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"Unsupported file type '{ext or "<none>"}'")

    raw = file_storage.read()
    if not raw:
        raise ValueError("Uploaded image is empty")
    if len(raw) > app.config["MAX_CONTENT_LENGTH"]:
        raise ValueError("Uploaded image exceeds the configured size limit")

    try:
        with Image.open(io.BytesIO(raw)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw)) as source:
            width, height = source.size
            if width < 16 or height < 16:
                raise ValueError("Image dimensions are too small")
            if width * height > app.config["MAX_IMAGE_PIXELS"]:
                raise ValueError("Image exceeds the configured pixel limit")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or unsupported image: {exc}") from exc

    if persist:
        path = os.path.join(app.config["UPLOAD_FOLDER"], f"{uuid.uuid4().hex}{ext}")
        # Persist a normalized image rather than the untrusted original payload.
        image.save(path, format="JPEG", quality=95) if ext in {".jpg", ".jpeg"} else image.save(path)
    return image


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
        logger.exception("OPG page request failed")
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
    """Liveness/status endpoint. Does not force-load every heavyweight model."""
    try:
        import ultralytics
        ultralytics_version = getattr(ultralytics, "__version__", "unknown")
    except Exception:
        ultralytics_version = None
    return safe_jsonify({
        "status": "ok",
        "application": "RMS-ORAL",
        "version": APP_VERSION,
        "device": DEVICE,
        "runtime": {
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
            "ultralytics": ultralytics_version,
        },
        "engine_models": decision_engine.get_model_status(),
        "opg_models": {k: m.status() for k, m in OPG_MODELS.items()},
        "lesion_classifier": lesion_classifier.status(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "disclaimer": RESEARCH_DISCLAIMER,
    })


@app.route("/api/ready", methods=["GET"])
def api_ready():
    """Readiness endpoint for a deployment probe; checks configured default OPG model."""
    ready = OPG_MODELS[DEFAULT_OPG_MODEL].load()
    return safe_jsonify({
        "status": "ready" if ready else "not_ready",
        "default_opg_model": DEFAULT_OPG_MODEL,
        "default_opg_loaded": ready,
        "error": OPG_MODELS[DEFAULT_OPG_MODEL].load_error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }), (200 if ready else 503)


@app.route("/api/track/<patient_id>", methods=["GET"])
def api_track(patient_id):
    history = decision_engine.tracking_history.get(patient_id, [])
    return safe_jsonify({"success": True, "patient_id": patient_id,
                         "history": history, "count": len(history)})


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"success": False, "error": "Upload exceeds the configured maximum size"}), 413


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    host = os.environ.get("FLASK_HOST", "0.0.0.0")
    port = int(os.environ.get("FLASK_PORT", "5005"))
    logger.info("Starting RMS-ORAL %s | device=%s | default OPG=%s", APP_VERSION, DEVICE, DEFAULT_OPG_MODEL)
    logger.info("Model loading policy: %s", PRELOAD_OPG_MODELS)

    # 'default' loads only the selected OPG model; 'all' loads both; 'none' is lazy.
    # Avoid duplicate initialization in the Flask debug reloader parent process.
    should_initialize = not debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true"
    if should_initialize:
        if PRELOAD_OPG_MODELS == "all":
            for detector in OPG_MODELS.values():
                detector.load()
        elif PRELOAD_OPG_MODELS == "default":
            OPG_MODELS[DEFAULT_OPG_MODEL].load()
        elif PRELOAD_OPG_MODELS != "none":
            raise ValueError("PRELOAD_OPG_MODELS must be: default, all, or none")

    # Flask's development server is for local testing only. Use a production WSGI
    # server (e.g. Gunicorn/uWSGI) behind a TLS reverse proxy for deployment.
    app.run(host=host, port=port, debug=debug, threaded=True)
