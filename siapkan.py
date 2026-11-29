"""Latih lapisan pemeriksa dari split latih V2. Backbone sudah dibekukan."""
import csv
import hashlib
import io
import os
import random
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
import torch
from tqdm.auto import tqdm

from penyaring import FRUITS, STAGES, TYPES, WEIGHTS, VISION_FILE, CropHead, Vision, file_digest

DATASET = "BUAH_YOLO_V2_20261117_152638_717835.zip"
MANGO_REL = "dataset_klasifikasi/Alphonso_Mango_Ripening_750/dataset_bersih/hasil_model_mobilenetv2/mobilenetv2_final_best.keras"


def dataset_path(project):
    return Path(project) / "dataset_deteksi" / "dataset_olahan" / DATASET


def index_split(z, split):
    images, labels = {}, {}
    for entry in z.infolist():
        p = PurePosixPath(entry.filename)
        if "__MACOSX" in p.parts or len(p.parts) < 3:
            continue
        if p.parts[-3:-1] == ("images", split) and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            table = images
        elif p.parts[-3:-1] == ("labels", split) and p.suffix.lower() == ".txt":
            table = labels
        else:
            continue
        if p.stem in table:
            raise ValueError(f"Nama berulang pada {split}: {p.stem}")
        table[p.stem] = entry
    if not images or images.keys() != labels.keys():
        raise ValueError(f"Pasangan gambar dan label split {split} tidak lengkap.")
    return images, labels


def parse_labels(data):
    labels = []
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        if cls not in (0, 1, 2) or not np.isfinite([x, y, w, h]).all() or min(w, h) <= 0:
            raise ValueError(f"Anotasi YOLO tidak sah: {line}")
        labels.append((int(cls), (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return labels


def read_rgb(z, entry):
    with Image.open(io.BytesIO(z.read(entry))) as im:
        return im.convert("RGB")


def pixel_box(unit, size):
    w, h = size
    box = np.clip(np.array(unit) * [w, h, w, h], [0, 0, 0, 0], [w, h, w, h])
    return [int(np.floor(box[0])), int(np.floor(box[1])), int(np.ceil(box[2])), int(np.ceil(box[3]))]


def signature(z):
    images, labels = index_split(z, "train")
    h = hashlib.sha256(b"balanced-crops-v2-20261123")
    for e in sorted([*images.values(), *labels.values()], key=lambda e: e.filename):
        h.update(f"{e.filename}:{e.CRC}:{e.file_size}\n".encode())
    return h.hexdigest()


def train_samples(z, cap=220):
    images, labels = index_split(z, "train")
    rng = random.Random(2311)
    keys = sorted(images)
    rng.shuffle(keys)
    count = Counter()
    for key in tqdm(keys, desc="Memilih potongan latih", leave=False):
        if all(count[i] >= cap for i in range(4)):
            break
        annotations = parse_labels(z.read(labels[key]))
        rng.shuffle(annotations)
        if annotations:
            todo = []
            per_image = Counter()
            for cls, box in annotations:
                if count[cls] + per_image[cls] < cap and per_image[cls] < 2:
                    todo.append((cls, box))
                    per_image[cls] += 1
        elif count[3] < cap:
            s = rng.choice((0.36, 0.55, 0.75, 1.0))
            x, y = rng.uniform(0, 1 - s), rng.uniform(0, 1 - s)
            todo = [(3, (x, y, x + s, y + s))]
        else:
            todo = []
        if not todo:
            continue
        image = read_rgb(z, images[key])
        for cls, box in todo:
            b = pixel_box(box, image.size)
            if min(b[2] - b[0], b[3] - b[1]) >= 5:
                count[cls] += 1
                yield image.crop(b), cls


def encode(vision, samples):
    features, labels, batch = [], [], []
    for im, cls in samples:
        batch.append(im)
        labels.append(cls)
        if len(batch) == 16:
            features.append(vision.features(batch))
            batch = []
    if batch:
        features.append(vision.features(batch))
    if not features:
        raise ValueError("Contoh latih tidak ditemukan.")
    return np.concatenate(features), np.array(labels)


def fit_head(vision, samples, names):
    x, y = encode(vision, samples)
    counts = np.bincount(y, minlength=len(names))
    if len(counts) != len(names) or min(counts) < 5:
        raise ValueError(f"Contoh per kelas terlalu sedikit: {dict(zip(names, counts))}")
    clf = LogisticRegression(C=40, class_weight="balanced", max_iter=700, random_state=2311).fit(x, y)
    print("Contoh pada pemeriksa crop", dict(zip(names, counts.tolist())))
    return CropHead(clf.coef_, clf.intercept_, names)


def cached(path, names, sig):
    if path.is_file():
        try:
            return CropHead.load(path, names, sig)
        except (ValueError, OSError, EOFError, zipfile.BadZipFile):
            pass
    return None


def banana_samples(z, manifest, cap):
    keys = defaultdict(list)
    for member in z.namelist():
        p = PurePosixPath(member)
        if "__MACOSX" not in p.parts and not p.name.startswith("."):
            keys[p.name].append(member)
    with manifest.open(encoding="utf-8-sig", newline="") as src:
        rows = [r for r in csv.DictReader(src) if r.get("fruit_type") == "pisang"]
    random.Random(2311).shuffle(rows)
    counts = Counter()
    directories = ("unripe", "half_ripe", "ripe")
    for row in rows:
        stage = row["project_class"].removeprefix("pisang_").replace("_", " ")
        if stage not in STAGES:
            continue
        cls = STAGES.index(stage)
        if counts[cls] >= cap:
            continue
        choices = [m for m in keys[row["original_file_name"]]
                   if directories[cls] in {part.lower() for part in PurePosixPath(m).parts[:-1]}]
        for m in choices:
            data = z.read(m)
            if hashlib.sha256(data).hexdigest() != row.get("file_sha256", "").strip().lower():
                continue
            with Image.open(io.BytesIO(data)) as im:
                yield im.convert("RGB"), cls
            counts[cls] += 1
            break


def prepare_banana(project, cache, work, vision):
    folder = project / "split_dataset/split_20261026_025130"
    train, val = folder / "train_manifest.csv", folder / "val_manifest.csv"
    source = project / "dataset_asli/Pisang.zip"
    if not all(p.is_file() for p in (train, val, source)):
        return None
    sig = hashlib.sha256((file_digest(train) + file_digest(val) + "banana-stages-1").encode()).hexdigest()
    target = cache / f"tahap_pisang_{sig[:16]}.npz"
    if cached(target, STAGES, sig):
        return target
    with zipfile.ZipFile(source) as outer:
        nested = [n for n in outer.namelist() if PurePosixPath(n).name.lower() == "banana ripeness dataset.zip"
                  and "__MACOSX" not in PurePosixPath(n).parts]
        if nested:
            local = work / "banana_inner.zip"
            with outer.open(nested[0]) as src, local.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        else:
            local = source
    with zipfile.ZipFile(local) as z:
        head = fit_head(vision, banana_samples(z, train, 130), STAGES)
        x, y = encode(vision, banana_samples(z, val, 80))
    pred = head.predict(x).argmax(1)
    cm = confusion_matrix(y, pred, labels=range(3))
    ok = (cm.sum(1) >= 5).all() and (np.diag(cm) / np.maximum(1, cm.sum(1)) >= 0.45).all() and balanced_accuracy_score(y, pred) >= 0.65
    if not ok:
        return None
    head.save(target, sig)
    return target


def prepare(project, work, basic=None, adapt=True, banana_grades=True):
    project, work = Path(project), Path(work)
    source = dataset_path(project)
    cache = project / "export_web" / "pemeriksa_crop_20261123"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=cache):
            pass
    except OSError:
        cache = work / "cache"
        cache.mkdir(exist_ok=True)
    if basic is not None and Path(basic).is_file():
        CropHead.load(basic, TYPES)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    official = cache / VISION_FILE
    vision = Vision(official)
    if not official.is_file():
        downloaded = Path(torch.hub.get_dir()) / "checkpoints" / VISION_FILE
        if not file_digest(downloaded).startswith("a79551df"):
            raise ValueError("Checksum pendeteksi pendamping tidak sesuai.")
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as f:
            temp = Path(f.name)
        try:
            shutil.copyfile(downloaded, temp)
            os.replace(temp, official)
        finally:
            temp.unlink(missing_ok=True)
    paths = {VISION_FILE: official}
    if basic is not None and Path(basic).is_file():
        paths["jenis_crop.npz"] = Path(basic)
    else:
        existing_heads = sorted(cache.glob("jenis_crop_*.npz"))
        if existing_heads:
            paths["jenis_crop.npz"] = existing_heads[-1]
    if adapt and source.is_file():
        with zipfile.ZipFile(source) as z:
            sig = signature(z)
        target = cache / f"jenis_crop_{sig[:16]}.npz"
        if not cached(target, TYPES, sig):
            local = work / DATASET
            print("Menyalin dataset V2 untuk persiapan pertama…", flush=True)
            shutil.copyfile(source, local)
            with zipfile.ZipFile(local) as z:
                fit_head(vision, train_samples(z), TYPES).save(target, sig)
        paths["jenis_crop.npz"] = target
        if basic is not None and Path(basic).is_file():
            paths["dasar_crop.npz"] = Path(basic)
        print("Pemeriksa jenis telah disesuaikan dengan split latih V2.")
    if "jenis_crop.npz" not in paths or not Path(paths["jenis_crop.npz"]).is_file():
        raise FileNotFoundError(f"Bobot jenis_crop belum ditemukan di {cache} maupun dari {source}.")
    if banana_grades:
        try:
            banana = prepare_banana(project, cache, work, vision)
        except Exception:
            banana = None
        if banana:
            paths["tahap_pisang.npz"] = banana
    for bp in (cache / "pisang_stage.keras", project / "export_web" / "pisang_stage.keras"):
        if bp.is_file():
            paths["pisang_stage.keras"] = bp
            break
    if (project / MANGO_REL).is_file():
        paths["alphonso.keras"] = project / MANGO_REL
    return paths
