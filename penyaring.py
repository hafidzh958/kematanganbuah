"""Pemeriksa jenis buah dari potongan foto dan pendeteksi pendamping."""
from pathlib import Path
import hashlib
import os
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import pil_to_tensor

FRUITS = ("pisang", "mangga", "tomat")
TYPES = (*FRUITS, "latar")
STAGES = ("mentah", "setengah matang", "matang")
WEIGHTS = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
VISION_FILE = WEIGHTS.url.rsplit("/", 1)[1]
FEATURE_VERSION = "ssdlite-coco-a79551df-pad320-avg01-v1"

DISTRACTORS = {
    "person", "remote", "keyboard", "mouse", "laptop", "bottle", "cup",
    "chair", "couch", "bed", "dining table", "clock", "scissors", "hair drier", "toothbrush",
    "motorcycle", "airplane", "car", "shoe", "teddy bear", "book", "handbag", "backpack",
    "umbrella", "tie", "suitcase", "vase", "sports ball"
}


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    common = intersection(a, b)
    return common / max(1, area(a) + area(b) - common)


def centered_in(box, other):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return other[0] <= x <= other[2] and other[1] <= y <= other[3]


def face_match(box, faces):
    for face in faces:
        common = intersection(box, face)
        if centered_in(box, face) and common / max(1, area(box)) >= 0.45:
            return True
        if iou(box, face) >= 0.25 or common / max(1, area(face)) >= 0.60:
            return True
    return False


def face_regions(rgb, frontal_cascade, profile_cascade=None):
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    scale = min(1.0, 480 / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    eq = cv2.equalizeHist(gray)
    h_img, w_img = eq.shape
    raw_boxes = []

    for x, y, w, h in frontal_cascade.detectMultiScale(eq, scaleFactor=1.15, minNeighbors=6, minSize=(42, 42)):
        raw_boxes.append((x, y, x + w, y + h))

    if profile_cascade is not None and not profile_cascade.empty():
        for x, y, w, h in profile_cascade.detectMultiScale(eq, scaleFactor=1.15, minNeighbors=6, minSize=(42, 42)):
            raw_boxes.append((x, y, x + w, y + h))
        flipped = cv2.flip(eq, 1)
        for x, y, w, h in profile_cascade.detectMultiScale(flipped, scaleFactor=1.15, minNeighbors=6, minSize=(42, 42)):
            raw_boxes.append((w_img - (x + w), y, w_img - x, y + h))

    regions = []
    for x1, y1, x2, y2 in raw_boxes:
        pad_x = (x2 - x1) * 0.10
        pad_y = (y2 - y1) * 0.12
        regions.append([
            round(max(0, x1 - pad_x) / scale),
            round(max(0, y1 - pad_y) / scale),
            round(min(w_img, x2 + pad_x) / scale),
            round(min(h_img, y2 + pad_y) / scale),
        ])
    return regions


def crop_context(rgb, box, fraction=0.12):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * fraction, (y2 - y1) * fraction
    return rgb.crop((max(0, int(x1 - dx)), max(0, int(y1 - dy)),
                     min(rgb.width, int(np.ceil(x2 + dx))), min(rgb.height, int(np.ceil(y2 + dy)))))


def probabilities(array, width):
    p = np.asarray(array, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != width or not np.isfinite(p).all():
        raise ValueError("Bentuk atau nilai peluang model tidak sesuai.")
    if (p < -0.00001).any() or not np.allclose(p.sum(1), 1, atol=0.02):
        raise ValueError("Model harus mengeluarkan peluang softmax.")
    return p


def file_digest(path):
    with open(path, "rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha(src)


def _sha(src):
    h = hashlib.sha256()
    for part in iter(lambda: src.read(2**20), b""):
        h.update(part)
    return h.hexdigest()


class Vision:
    def __init__(self, bundled=None):
        cv2.setNumThreads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if bundled is not None and Path(bundled).is_file():
            if not file_digest(bundled).startswith("a79551df"):
                raise ValueError("Bobot pendamping tidak cocok dengan versi web.")
            self.model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=91)
            self.model.load_state_dict(torch.load(bundled, map_location="cpu", weights_only=True))
        else:
            self.model = ssdlite320_mobilenet_v3_large(weights=WEIGHTS)
        self.model.to(self.device).eval()
        haar_dir = Path(cv2.data.haarcascades)
        self.face = cv2.CascadeClassifier(str(haar_dir / "haarcascade_frontalface_default.xml"))
        self.profile_face = cv2.CascadeClassifier(str(haar_dir / "haarcascade_profileface.xml"))
        if self.face.empty():
            raise RuntimeError("Data pendeteksi wajah OpenCV tidak ditemukan. Pasang opencv-python.")

    @torch.inference_mode()
    def features(self, crops):
        arrays = []
        for crop in crops:
            img = ImageOps.pad(crop.convert("RGB"), (320, 320), method=Image.Resampling.BILINEAR,
                               color=(127, 127, 127))
            arrays.append(pil_to_tensor(img))
        x = torch.stack(arrays).to(self.device).float().div_(127.5).sub_(1.0)
        maps = self.model.backbone(x)
        blocks = [torch.nn.functional.normalize(maps[key].mean((2, 3)), dim=1) for key in ("0", "1")]
        return torch.cat(blocks, dim=1).cpu().numpy()

    @torch.inference_mode()
    def scene(self, rgb):
        out = self.model([pil_to_tensor(rgb).to(self.device).float().div_(255)])[0]
        bananas, distractions, heads, round_fruits = [], [], [], []
        for box, label, score in zip(out["boxes"].tolist(), out["labels"].tolist(), out["scores"].tolist()):
            name = WEIGHTS.meta["categories"][label]
            if name == "banana" and score >= 0.25:
                bananas.append((box, score))
            elif name in {"apple", "orange"} and score >= 0.22:
                round_fruits.append((box, score))
            if name == "person" and score >= 0.50:
                x1, y1, x2, y2 = box
                heads.append([x1, y1, x2, y1 + 0.35 * (y2 - y1)])
            elif name in DISTRACTORS and score >= 0.68:
                distractions.append(box)
        self.last_round_fruits = round_fruits
        return bananas, distractions, heads


class CropHead:
    def __init__(self, coef, bias, names):
        self.coef = np.asarray(coef, dtype=np.float32)
        self.bias = np.asarray(bias, dtype=np.float32)
        self.names = tuple(names)
        if self.coef.shape != (len(self.names), 1152) or self.bias.shape != (len(self.names),):
            raise ValueError("Ukuran bobot pemeriksa crop salah.")
        if not np.isfinite(self.coef).all() or not np.isfinite(self.bias).all():
            raise ValueError("Bobot pemeriksa crop tidak valid.")

    def predict(self, features):
        z = features @ self.coef.T + self.bias
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)

    def save(self, path, source):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
            tmp = Path(f.name)
        try:
            np.savez_compressed(tmp, coef=self.coef, bias=self.bias, names=self.names,
                                version=FEATURE_VERSION, source=source)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, names, source=None):
        with np.load(path, allow_pickle=False) as f:
            if str(f["version"]) != FEATURE_VERSION or tuple(f["names"].tolist()) != tuple(names):
                raise ValueError("Versi atau kelas pemeriksa crop berbeda.")
            if source is not None and str(f["source"]) != source:
                raise ValueError("Dataset untuk pemeriksa crop telah berubah.")
            return cls(f["coef"], f["bias"], names)
