from pathlib import Path
import gc
import json
import math

import numpy as np
from PIL import Image, ImageDraw
import torch

from penyaring import (FRUITS, TYPES, STAGES, VISION_FILE, CropHead, Vision, area,
                       crop_context, face_regions, face_match, intersection, iou, probabilities)

YOLO_DEVICE = 0 if torch.cuda.is_available() else "cpu"
YOLO_ARGS = dict(iou=0.45, imgsz=640, max_det=100, batch=1, rect=True, agnostic_nms=True,
                 augment=False, device=YOLO_DEVICE, save=False, verbose=False)


def prepare_crop(crop):
    w, h = crop.size
    scale = min(224 / w, 224 / h)
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    canvas = Image.new("RGB", (224, 224))
    canvas.paste(crop.resize(size, Image.Resampling.LANCZOS), ((224 - size[0]) // 2, (224 - size[1]) // 2))
    return np.asarray(canvas, dtype=np.float32)


def tighten_crop(crop, inset=0.06):
    w, h = crop.size
    dx, dy = int(w * inset), int(h * inset)
    if w - 2 * dx < 24 or h - 2 * dy < 24:
        return crop
    return crop.crop((dx, dy, w - dx, h - dy))


def banana_body_crops(crop):
    """Ambil potongan badan pisang tanpa bonggol atas agar penilaian kematangan fokus ke kulit buah."""
    w, h = crop.size
    crops = [tighten_crop(crop, 0.06)]
    if w >= 48 and h >= 48:
        body = crop.crop((int(w * 0.08), int(h * 0.25), int(w * 0.92), int(h * 0.94)))
        if body.width >= 24 and body.height >= 24:
            crops.append(body)
        lower_mid = crop.crop((int(w * 0.12), int(h * 0.32), int(w * 0.88), int(h * 0.88)))
        if lower_mid.width >= 24 and lower_mid.height >= 24:
            crops.append(lower_mid)
    return crops


def is_blurry_background(crop, threshold=28.0):
    gray = np.asarray(crop.convert("L").resize((96, 96)), dtype=np.float32)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
    )
    return float(lap.var()) < threshold


def bounds(box, size):
    if not np.isfinite(box).all():
        return None
    w, h = size
    x1, y1, x2, y2 = np.clip(box, (0, 0, 0, 0), (w, h, w, h))
    b = [math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)]
    return b if area(b) else None


def foreground_box(image):
    """Cari kotak objek utama pada foto close-up (mis. buah tunggal di latar putih/seragam)."""
    w, h = image.size
    if w < 32 or h < 32:
        return None
    small = np.asarray(image.resize((120, 120), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate([small[0, :], small[-1, :], small[:, 0], small[:, -1]], axis=0)
    bg_color = np.median(border, axis=0)
    border_spread = float(np.abs(border - bg_color).mean())
    if border_spread <= 24.0:
        dist = np.linalg.norm(small - bg_color, axis=2)
        mask = dist > 26.0
        ys, xs = np.where(mask)
        if len(xs) >= 80:
            x1 = max(0, int(xs.min() / 120.0 * w) - int(w * 0.03))
            y1 = max(0, int(ys.min() / 120.0 * h) - int(h * 0.03))
            x2 = min(w, int((xs.max() + 1) / 120.0 * w) + int(w * 0.03))
            y2 = min(h, int((ys.max() + 1) / 120.0 * h) + int(h * 0.03))
            box = bounds([x1, y1, x2, y2], image.size)
            if box is not None and 0.06 <= area(box) / max(1, w * h) <= 0.96:
                return box
    return bounds([int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)], image.size)


def boxes_adjacent(a, b, pad_ratio=0.14):
    """Cek apakah dua kotak beririsan atau bersentuhan (untuk menggabungkan potongan satu sisir pisang)."""
    wa, ha = a[2] - a[0], a[3] - a[1]
    wb, hb = b[2] - b[0], b[3] - b[1]
    px = max(wa, wb) * pad_ratio
    py = max(ha, hb) * pad_ratio
    exp_a = [a[0] - px, a[1] - py, a[2] + px, a[3] + py]
    return intersection(exp_a, b) > 0


def stable_stage(prob, minimum, margin):
    best, second = np.argsort(prob)[-2:][::-1]
    if prob[best] >= minimum and prob[best] - prob[second] >= margin:
        return int(best)
    return None


def summarize(rows, processed, debug_note=""):
    for number, row in enumerate(rows, 1):
        row["no"] = number
    n = sum(r["kematangan_tampil"] is not None for r in rows)
    msg = f"{len(rows)} buah terdeteksi. Kematangan dapat ditampilkan untuk {n} buah."
    if not rows:
        msg = "Belum ada buah yang terkonfirmasi."
        if debug_note:
            msg += f" ({debug_note})"
    return dict(status="ada_label" if n else ("jenis_saja" if rows else "tanpa_deteksi"),
                pesan=msg, jumlah_crop_mobilenet=processed, jumlah_label_kematangan=n, objek=rows)


class Engine:
    def __init__(self, yolo, mobile, names, vision, type_head,
                 mango_stage=None, banana_stage=None, background_head=None,
                 banana_keras=None, banana_detector=None):
        self.yolo, self.mobile, self.names = yolo, mobile, names
        self.vision, self.type_head = vision, type_head
        self.mango_stage, self.banana_stage = mango_stage, banana_stage
        self.banana_keras = banana_keras
        self.background_head = background_head
        self.banana_detector = banana_detector
        expected = {f"{f}_{s.replace(' ', '_')}" for f in FRUITS for s in STAGES}
        if len(names) != 9 or set(names) != expected or yolo.names != {0: "banana", 1: "mango", 2: "tomato"}:
            raise ValueError("Urutan atau nama kelas buah berbeda dari ekspor proyek.")
        self.stage_index = {f: [names.index(f + "_" + s.replace(" ", "_")) for s in STAGES] for f in FRUITS}

    def _run_yolo_pass(self, image, conf=0.10, imgsz=640, rescue=False):
        args = dict(YOLO_ARGS, imgsz=imgsz)
        with torch.inference_mode():
            result = self.yolo.predict(source=image, conf=conf, classes=None, **args)[0]
        if tuple(result.orig_shape) != (image.height, image.width):
            raise ValueError("Koordinat YOLO berbeda dari ukuran foto.")
        found = result.boxes.cpu().numpy()
        img_area = max(1, image.width * image.height)
        rows = []
        for raw, cls, score in zip(found.xyxy, found.cls, found.conf):
            box = bounds(raw, image.size)
            fruit = FRUITS[int(cls)]
            if box and np.isfinite(score):
                ratio = area(box) / img_area
                if rescue and not (0.02 <= ratio <= 0.95):
                    continue
                if not rescue and fruit == "tomat" and score < np.float32(0.10):
                    continue
                rows.append(dict(xyxy=box, jenis_yolo=fruit, skor_yolo=float(score),
                                 pendamping=0.0, sumber="YOLO", pass_penyelamat=rescue))
        if rescue:
            rows.sort(key=lambda r: r["skor_yolo"], reverse=True)
            rows = rows[:4]
        return rows

    def _run_yolo_padded_pass(self, image, conf=0.06, imgsz=640, pad_ratio=0.40):
        """Perluas latar di sekeliling foto close-up agar YOLO mengenali buah berukuran sangat besar."""
        w, h = image.size
        px, py = max(24, int(w * pad_ratio)), max(24, int(h * pad_ratio))
        canvas = Image.new("RGB", (w + 2 * px, h + 2 * py), (242, 242, 242))
        canvas.paste(image, (px, py))
        padded_rows = self._run_yolo_pass(canvas, conf=conf, imgsz=imgsz, rescue=True)
        mapped = []
        for r in padded_rows:
            x1, y1, x2, y2 = r["xyxy"]
            box = bounds([x1 - px, y1 - py, x2 - px, y2 - py], image.size)
            if box is not None and area(box) / max(1, w * h) >= 0.04:
                mapped.append(dict(r, xyxy=box))
        return mapped

    def _run_banana_detector(self, image, conf=0.22, imgsz=640):
        """Deteksi pisang per-1 buah memakai model khusus models/pisang_satuan.pt."""
        if self.banana_detector is None:
            return []
        args = dict(YOLO_ARGS, iou=0.55, imgsz=imgsz)
        with torch.inference_mode():
            result = self.banana_detector.predict(source=image, conf=conf, classes=None, **args)[0]
        if tuple(result.orig_shape) != (image.height, image.width):
            raise ValueError("Koordinat model pisang satuan berbeda dari ukuran foto.")
        found = result.boxes.cpu().numpy()
        rows = []
        for raw, score in zip(found.xyxy, found.conf):
            box = bounds(raw, image.size)
            if box and np.isfinite(score):
                rows.append(dict(xyxy=box, jenis_yolo="pisang", skor_yolo=float(score),
                                 pendamping=0.0, sumber="YOLO pisang satuan", pass_penyelamat=False))
        return rows

    def yolo_candidates(self, image, camera=False):
        base_imgsz = 416 if camera else 640
        rows = self._run_yolo_pass(image, conf=0.10, imgsz=base_imgsz, rescue=False)
        if self.banana_detector is not None:
            rows = [r for r in rows if r["jenis_yolo"] != "pisang"]
            rows.extend(self._run_banana_detector(image, conf=0.22 if not camera else 0.25, imgsz=416))
        if not rows and not camera:
            rows = self._run_yolo_pass(image, conf=0.045, imgsz=960, rescue=True)
            if self.banana_detector is not None:
                rows = [r for r in rows if r["jenis_yolo"] != "pisang"]
                rows.extend(self._run_banana_detector(image, conf=0.14, imgsz=640))
            if not rows:
                rows = self._run_yolo_padded_pass(image, conf=0.06, imgsz=640, pad_ratio=0.40)
        elif not rows and camera:
            rows = self._run_yolo_pass(image, conf=0.06, imgsz=416, rescue=True)
        return rows

    def mango_candidates(self, image, raw, camera=False):
        original = sorted((r for r in raw if r["jenis_yolo"] == "mangga"), key=lambda r: -r["skor_yolo"])
        if camera:
            return [dict(p) for p in original if p["skor_yolo"] >= 0.14]

        if any(p.get("pass_penyelamat") for p in original):
            return [dict(p) for p in original]

        if original and original[0]["skor_yolo"] >= 0.55:
            return [dict(p) for p in original if p["skor_yolo"] > 0.22]

        result = self.yolo.predict(source=image, conf=0.12, classes=[1], **dict(YOLO_ARGS, imgsz=896))[0]
        boxes = result.boxes.cpu().numpy()
        large = []
        for raw_box, score in zip(boxes.xyxy, boxes.conf):
            box = bounds(raw_box, image.size)
            if box and np.isfinite(score):
                large.append(dict(xyxy=box, jenis_yolo="mangga", skor_yolo=float(score), pendamping=0.0, sumber="YOLO"))
        used = set()
        selected = []
        for p in original:
            overlap, j = max(((iou(p["xyxy"], o["xyxy"]), j) for j, o in enumerate(large) if j not in used),
                             default=(0, None))
            if overlap >= 0.40:
                used.add(j)
                other = large[j]
                if p["skor_yolo"] > 0.22:
                    selected.append(dict(p, score_confirmation_mangga=other["skor_yolo"]))
                elif other["skor_yolo"] >= 0.30:
                    selected.append(dict(other, resolusi_tinggi_saja=True))
            elif p["skor_yolo"] > 0.22:
                selected.append(dict(p))
        for j, o in enumerate(large):
            if j not in used and o["skor_yolo"] >= 0.32:
                selected.append(dict(o, resolusi_tinggi_saja=True))
        return selected

    def candidates(self, image, camera, raw):
        bananas, clutter, heads = self.vision.scene(image)
        faces = face_regions(image, self.vision.face, self.vision.profile_face) + heads
        rows = [dict(row) for row in raw if row["jenis_yolo"] != "mangga"] + self.mango_candidates(image, raw, camera)
        for raw_box, score in bananas:
            box = bounds(raw_box, image.size)
            if box is None:
                continue
            if self.banana_detector is not None:
                for r in rows:
                    if r["jenis_yolo"] == "pisang" and r["sumber"] == "YOLO pisang satuan":
                        inter = intersection(box, r["xyxy"])
                        if area(r["xyxy"]) > 0 and inter / area(r["xyxy"]) >= 0.45:
                            r["pendamping"] = max(r["pendamping"], float(score))
                continue
            matches = [(iou(box, r["xyxy"]), r) for r in rows if r["jenis_yolo"] == "pisang" and r["sumber"] == "YOLO"]
            match = max(matches, key=lambda p: p[0], default=(0, None))
            if match[0] >= 0.35:
                match[1]["pendamping"] = max(match[1]["pendamping"], float(score))
                if area(box) > area(match[1]["xyxy"]) * 1.25 and score >= 0.55:
                    match[1]["xyxy"] = box
                    match[1]["sumber"] = "dua detektor"
            else:
                rows.append(dict(xyxy=box, jenis_yolo="pisang", skor_yolo=None, pendamping=float(score),
                                 sumber="detektor pisang"))
        for raw_box, score in getattr(self.vision, "last_round_fruits", ()):
            box = bounds(raw_box, image.size)
            if box is None:
                continue
            covered = any(
                iou(box, r["xyxy"]) >= 0.35
                for r in rows
                if r["jenis_yolo"] in {"tomat", "mangga"}
            )
            if not covered:
                rows.append(dict(xyxy=box, jenis_yolo="tomat", skor_yolo=None, pendamping=float(score),
                                 sumber="detektor buah bulat"))
        clean = []
        for r in rows:
            if face_match(r["xyxy"], faces):
                continue
            if any(iou(r["xyxy"], b) >= 0.55 for b in clutter):
                if r["jenis_yolo"] not in {"mangga", "tomat"}:
                    continue
                r["tumpang_tindih_benda"] = True
            clean.append(r)
        tomatoes = [r for r in clean if r["jenis_yolo"] == "tomat" and (r["skor_yolo"] or 0) >= 0.35]
        for r in clean:
            if r["jenis_yolo"] == "tomat":
                r["tomat_lain"] = any(iou(r["xyxy"], t["xyxy"]) < 0.15 for t in tomatoes)
        return clean

    def _run_mango_specialist(self, crop):
        import tensorflow as tf
        trimmed = tighten_crop(crop, 0.05)
        x = tf.image.resize_with_pad(tf.convert_to_tensor(np.asarray(trimmed)), 224, 224)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        return probabilities(self.mango_stage(x[None], training=False), 3)[0]

    def _run_banana_specialist(self, crop):
        import tensorflow as tf
        x = tf.image.resize_with_pad(tf.convert_to_tensor(np.asarray(crop)), 224, 224)
        return probabilities(self.banana_keras(x[None], training=False), 3)[0]

    def grade(self, fruit, p, context_p, crop, feature):
        indices = self.stage_index[fruit]
        tight, wide = p[indices], context_p[indices]
        stage = stable_stage(tight, 0.45, 0.08)

        t_sub = tight / max(1e-6, float(tight.sum()))
        w_sub = wide / max(1e-6, float(wide.sum()))
        average = (t_sub + w_sub) / 2.0

        if fruit == "tomat":
            if stage is not None and p.argmax() == indices[stage]:
                return STAGES[stage]
            if float(tight.sum()) >= 0.50:
                idx = stable_stage(average, 0.52, 0.12)
                if idx is not None:
                    return STAGES[idx]
            return None

        if fruit == "mangga":
            if self.mango_stage is not None:
                pred = self._run_mango_specialist(crop)
                if float(t_sub[0]) >= 0.70 and float(w_sub[0]) >= 0.65:
                    blend = 0.30 * pred + 0.70 * average
                else:
                    blend = 0.55 * pred + 0.45 * average
                idx = stable_stage(blend, 0.44, 0.07)
                if idx is not None:
                    return STAGES[idx]
                special = stable_stage(pred, 0.48, 0.08)
                if special is not None:
                    return STAGES[special]
            idx = stable_stage(average, 0.46, 0.08)
            return STAGES[idx] if idx is not None else None

        if fruit == "pisang":
            body_crops = banana_body_crops(crop)
            body_p = probabilities(self.mobile(np.stack([prepare_crop(c) for c in body_crops]), training=False), 9)
            body_subs = []
            for bp in body_p:
                sub = bp[indices]
                body_subs.append(sub / max(1e-6, float(sub.sum())))
            probs_list = [average, *body_subs, *body_subs]
            if self.banana_keras is not None:
                probs_list.append(self._run_banana_specialist(body_crops[-1]))
            elif self.banana_stage is not None:
                inner_feat = self.vision.features([body_crops[-1]])[0]
                probs_list.append(self.banana_stage.predict(inner_feat[None])[0])
            blend = np.mean(probs_list, axis=0)
            idx = stable_stage(blend, 0.42, 0.06)
            if idx is not None:
                return STAGES[idx]

        idx = stable_stage(average, 0.48, 0.10)
        if idx is not None and int(t_sub.argmax()) == int(w_sub.argmax()) == idx:
            return STAGES[idx]
        return None

    def resolve_fruit_and_accept(self, row, type_p, mobile_p, crop, camera):
        fruit = row["jenis_yolo"]
        d = row["skor_yolo"] or 0.0
        latar_limit = 0.86 if camera else 0.88

        if row.get("pass_penyelamat"):
            if is_blurry_background(crop, threshold=28.0):
                return None
            best_idx = int(type_p[:3].argmax())
            best_fruit = FRUITS[best_idx]
            mobile_agrees = self.names[int(mobile_p.argmax())].startswith(best_fruit + "_")
            support = float(mobile_p[self.stage_index[best_fruit]].sum())
            if type_p[3] < 0.25 and float(type_p[best_idx]) >= 0.60 and mobile_agrees and support >= 0.60:
                return best_fruit
            return None

        if row["sumber"] == "detektor buah bulat":
            if is_blurry_background(crop, threshold=20.0):
                return None
            best_idx = int(type_p[:3].argmax())
            best_fruit = FRUITS[best_idx]
            if best_fruit not in {"tomat", "mangga"}:
                return None
            mobile_agrees = self.names[int(mobile_p.argmax())].startswith(best_fruit + "_")
            support = float(mobile_p[self.stage_index[best_fruit]].sum())
            if type_p[3] < 0.30 and float(type_p[best_idx]) >= 0.55 and mobile_agrees and support >= 0.55:
                return best_fruit
            return None

        # Koreksi silang tomat <-> mangga TANPA batas skor YOLO atas (mengatasi mangga oranye oval & tumpukan mangga hijau lonjong)
        if fruit == "tomat":
            x1, y1, x2, y2 = row["xyxy"]
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            aspect = max(bw, bh) / min(bw, bh)
            mango_q = float(type_p[1])
            tomato_q = float(type_p[2])
            mobile_top = self.names[int(mobile_p.argmax())]
            mango_support = float(mobile_p[self.stage_index["mangga"]].sum())
            tomato_support = float(mobile_p[self.stage_index["tomat"]].sum())
            if (
                (mango_q >= 0.28 and mango_q > tomato_q)
                or (mango_support >= 0.42 and mango_support > tomato_support)
                or (mobile_top.startswith("mangga_") and mango_q >= 0.20)
                or (mango_q + mango_support >= 0.70 and mango_q > tomato_q * 0.80)
                or (row.get("ada_jangkar_mangga") and ((aspect >= 1.28 and tomato_q < 0.75) or (tomato_q < 0.55 and mango_q >= 0.14)))
                or (aspect >= 1.38 and tomato_q < 0.65 and (mango_q >= 0.20 or mobile_top == "tomat_mentah"))
            ):
                fruit = "mangga"

        # Koreksi silang pisang -> mangga / tomat (mengatasi mangga kuning/potongan atau tomat yang dikira pisang)
        if fruit == "pisang":
            mango_q = float(type_p[1])
            tomato_q = float(type_p[2])
            banana_q = float(type_p[0])
            mobile_top = self.names[int(mobile_p.argmax())]
            mango_support = float(mobile_p[self.stage_index["mangga"]].sum())
            tomato_support = float(mobile_p[self.stage_index["tomat"]].sum())
            banana_support = float(mobile_p[self.stage_index["pisang"]].sum())
            if (
                (mango_q >= 0.32 and mango_q >= banana_q * 0.85 and mango_support > banana_support)
                or (mobile_top.startswith("mangga_") and mango_support >= 0.45 and mango_q >= 0.22 and banana_q < 0.65)
                or (mango_support >= 0.55 and mango_support > banana_support * 1.25 and d < 0.55)
            ):
                fruit = "mangga"
            elif (
                d < 0.40
                and tomato_q >= 0.45
                and tomato_q > banana_q
                and mobile_top.startswith("tomat_")
                and tomato_support >= 0.55
            ):
                fruit = "tomat"

        idx = FRUITS.index(fruit)
        q = float(type_p[idx])
        same = int(type_p.argmax()) == idx

        if row.get("tumpang_tindih_benda"):
            return fruit if (same and q >= 0.70 and d >= 0.35) else None

        mobile_agrees = self.names[int(mobile_p.argmax())].startswith(fruit + "_")
        support = float(mobile_p[self.stage_index[fruit]].sum())

        if fruit == "tomat":
            if not row.get("tomat_lain") and type_p[3] >= latar_limit and d < 0.55:
                return None
            if same and q >= 0.35 and d >= 0.12:
                return fruit
            if mobile_agrees and support >= 0.52 and d >= 0.12 and type_p[3] < latar_limit:
                return fruit
            return fruit if (d >= 0.25 and type_p[3] < latar_limit) else None

        if fruit == "mangga":
            if row.get("resolusi_tinggi_saja"):
                return fruit if (same and q >= 0.45) else None
            if row.get("mangga_lain") and d > 0.16 and type_p[3] < latar_limit:
                return fruit
            if type_p[3] >= latar_limit:
                return None
            if same and q >= 0.32 and d >= 0.14:
                return fruit
            if mobile_agrees and support >= 0.50 and d >= 0.15:
                return fruit
            alternative = int(type_p[:3].argmax())
            conflict = (alternative != idx and type_p[alternative] >= 0.80
                        and mobile_p[self.stage_index[FRUITS[alternative]]].sum() >= 0.75)
            return fruit if (d >= 0.20 and not conflict) else None

        # Jalur pisang
        if type_p[3] >= (0.82 if camera else 0.85):
            return None
        if row["sumber"] == "detektor pisang":
            return fruit if (
                row["pendamping"] >= 0.42
                and ((same and q >= 0.32) or (row["pendamping"] >= 0.65 and mobile_agrees and support >= 0.50))
            ) else None
        if d >= 0.10 and row["pendamping"] >= 0.75 and q >= 0.14:
            return fruit
        dual = row["pendamping"] >= 0.35 and d >= 0.14
        if same and q >= 0.32 and (d >= 0.15 or row["pendamping"] >= 0.35):
            return fruit
        if d >= 0.25 and mobile_agrees and support >= 0.55 and q >= 0.15:
            return fruit
        return fruit if (dual and mobile_agrees and support >= 0.50 and q >= 0.18) else None

    def _merge_banana_bunches(self, image, items):
        """Gabungkan kotak pisang yang saling bersentuhan dalam satu sisir agar terdeteksi utuh."""
        bananas = [r for r in items if r["jenis"] == "pisang"]
        others = [r for r in items if r["jenis"] != "pisang"]
        if len(bananas) < 2:
            return items

        merged = True
        while merged:
            merged = False
            next_list = []
            used = set()
            for i in range(len(bananas)):
                if i in used:
                    continue
                curr = dict(bananas[i])
                box = list(curr["xyxy"])
                for j in range(i + 1, len(bananas)):
                    if j in used:
                        continue
                    other_box = bananas[j]["xyxy"]
                    if boxes_adjacent(box, other_box, pad_ratio=0.14):
                        box = [
                            min(box[0], other_box[0]),
                            min(box[1], other_box[1]),
                            max(box[2], other_box[2]),
                            max(box[3], other_box[3]),
                        ]
                        curr["skor_yolo"] = max(curr["skor_yolo"] or 0.0, bananas[j]["skor_yolo"] or 0.0)
                        curr["pendamping"] = max(curr["pendamping"], bananas[j]["pendamping"])
                        curr["skor_jenis"] = max(curr["skor_jenis"], bananas[j]["skor_jenis"])
                        used.add(j)
                        merged = True
                if i in used or any(j in used for j in range(len(bananas))):
                    curr["xyxy"] = box
                next_list.append(curr)
            bananas = next_list

        # Evaluasi ulang kematangan pada kotak sisir pisang yang baru digabung
        for b in bananas:
            crop = image.crop(b["xyxy"])
            ctx = crop_context(image, b["xyxy"])
            feat = self.vision.features([crop])[0]
            all_p = probabilities(self.mobile(np.stack([prepare_crop(crop), prepare_crop(ctx)]), training=False), 9)
            b["kematangan_tampil"] = self.grade("pisang", all_p[0], all_p[1], crop, feat)

        return others + bananas

    def _closeup_fallback(self, image):
        """Cadangan khusus foto close-up buah tunggal ketika YOLO tidak menemukan kotak."""
        box = foreground_box(image)
        if box is None:
            return None, "kotak objek tidak ditemukan"
        faces = face_regions(image, self.vision.face, self.vision.profile_face)
        if face_match(box, faces):
            return None, "terdeteksi wajah"
        crop = image.crop(box)
        ctx = crop_context(image, box)
        feat = self.vision.features([crop])[0]
        q = self.type_head.predict(feat[None])[0]
        all_p = probabilities(self.mobile(np.stack([prepare_crop(crop), prepare_crop(ctx)]), training=False), 9)
        p, ctx_p = all_p[0], all_p[1]

        label = self.names[int(p.argmax())]
        mobile_fruit = label.split("_", 1)[0]
        mobile_idx = FRUITS.index(mobile_fruit)
        mobile_support = float(p[self.stage_index[mobile_fruit]].sum())
        mobile_max = float(p.max())

        q_best_idx = int(q[:3].argmax())
        q_best_fruit = FRUITS[q_best_idx]
        latar_p = float(q[3])

        chosen = None
        if latar_p < 0.45 and float(q[q_best_idx]) >= 0.45 and mobile_fruit == q_best_fruit and mobile_support >= 0.55:
            chosen = q_best_fruit
        elif mobile_support >= 0.80 and mobile_max >= 0.70 and latar_p < 0.80 and float(q[mobile_idx]) >= 0.10:
            chosen = mobile_fruit

        if chosen is None:
            note = f"close-up: jenis={q_best_fruit} {q[q_best_idx]:.2f}, latar={latar_p:.2f}, mobilenet={label} {mobile_max:.2f}"
            return None, note

        chosen_idx = FRUITS.index(chosen)
        grade = self.grade(chosen, p, ctx_p, crop, feat)
        return dict(
            xyxy=box,
            jenis_yolo=chosen,
            skor_yolo=None,
            pendamping=max(float(q[chosen_idx]), mobile_max),
            sumber="fallback close-up",
            pass_penyelamat=True,
            jenis=chosen,
            jenis_sepakat=(mobile_fruit == chosen),
            label_mobilenet=label,
            skor_mobilenet=mobile_max,
            skor_jenis=float(q[chosen_idx]),
            kematangan_tampil=grade,
        ), ""

    def analyze(self, image, camera=False, raw=None):
        raw = self.yolo_candidates(image, camera=camera) if raw is None else raw
        rows = self.candidates(image, camera, raw)
        if not rows:
            fb_note = ""
            if not camera:
                fallback, fb_note = self._closeup_fallback(image)
                if fallback is not None:
                    return summarize([fallback], 1)
            if raw:
                top_raw = max(raw, key=lambda r: r["skor_yolo"] or 0)
                note = f"kandidat mentah {top_raw['jenis_yolo']} {top_raw['skor_yolo']:.2f} tersaring konteks"
            else:
                note = fb_note or "YOLO tidak mendeteksi objek >= 0.045"
            return summarize([], 0, note)
        accepted = []
        rejected_notes = []
        mango_indices = [i for i, r in enumerate(rows) if r["jenis_yolo"] == "mangga"]
        all_features = []
        for start in range(0, len(rows), 16):
            crops = [image.crop(row["xyxy"]) for row in rows[start:start + 16]]
            all_features.extend(self.vision.features(crops))
        anchors = []
        if mango_indices:
            mango_scores = self.type_head.predict(np.stack([all_features[i] for i in mango_indices]))
            for i, q in zip(mango_indices, mango_scores):
                r = rows[i]
                if (not r.get("tumpang_tindih_benda") and (r["skor_yolo"] or 0) >= 0.35 and q[1] >= 0.55):
                    anchors.append(r["xyxy"])
        for i in mango_indices:
            rows[i]["mangga_lain"] = any(iou(rows[i]["xyxy"], b) < 0.15 for b in anchors)
        has_mango_anchor = bool(anchors)
        for r in rows:
            r["ada_jangkar_mangga"] = has_mango_anchor
        for start in range(0, len(rows), 16):
            chunk = rows[start:start + 16]
            crops = [image.crop(r["xyxy"]) for r in chunk]
            contexts = [crop_context(image, r["xyxy"]) for r in chunk]
            feat = np.stack(all_features[start:start + len(chunk)])
            scores = self.type_head.predict(feat)
            base_scores = self.background_head.predict(feat) if self.background_head is not None else None
            all_p = probabilities(self.mobile(np.stack([prepare_crop(c) for c in crops + contexts]), training=False), 9)
            if len(all_p) != 2 * len(chunk):
                raise ValueError("MobileNet mengembalikan jumlah prediksi yang tidak sesuai.")
            for j, (row, q, p) in enumerate(zip(chunk, scores, all_p[:len(chunk)])):
                if row["jenis_yolo"] != "tomat" and base_scores is not None and base_scores[j, 3] >= 0.88:
                    rejected_notes.append((row["skor_yolo"] or 0, f"{row['jenis_yolo']} YOLO {row['skor_yolo'] or 0:.2f}, dasar_latar {base_scores[j, 3]:.2f}"))
                    continue
                resolved_fruit = self.resolve_fruit_and_accept(row, q, p, crops[j], camera)
                if resolved_fruit is None:
                    rejected_notes.append((row["skor_yolo"] or 0, f"{row['jenis_yolo']} YOLO {row['skor_yolo'] or 0:.2f}, latar {q[3]:.2f}"))
                    continue
                grade = self.grade(resolved_fruit, p, all_p[j + len(chunk)], crops[j], feat[j])
                label = self.names[int(p.argmax())]
                row.update(jenis=resolved_fruit, jenis_sepakat=label.startswith(resolved_fruit + "_"),
                           label_mobilenet=label, skor_mobilenet=float(p.max()),
                           skor_jenis=float(q[FRUITS.index(resolved_fruit)]),
                           kematangan_tampil=grade)
                accepted.append(row)

        if not camera and self.banana_detector is None:
            accepted = self._merge_banana_bunches(image, accepted)

        accepted.sort(
            key=lambda r: (
                not r.get("resolusi_tinggi_saja", False),
                (r["skor_yolo"] or r["pendamping"] or 0.0) * (0.5 + 0.5 * r["skor_jenis"]),
            ),
            reverse=True,
        )
        bunches = [r["xyxy"] for r in accepted if r["jenis"] == "pisang" and r["pendamping"] >= 0.75]
        final = []
        for r in accepted:
            if (r["jenis"] == "tomat" and (r["skor_yolo"] or 0) < 0.45 and r["skor_jenis"] < 0.30
                    and any(area(r["xyxy"]) < 0.18 * area(b) and intersection(r["xyxy"], b) > 0.9 * area(r["xyxy"]) for b in bunches)):
                continue
            if r.get("resolusi_tinggi_saja") and any(s["jenis"] == "mangga" and iou(r["xyxy"], s["xyxy"]) >= 0.45 for s in final):
                continue

            is_duplicate = False
            contained_children = 0
            for s in final:
                both_single_banana = (
                    self.banana_detector is not None
                    and r["jenis"] == "pisang"
                    and s["jenis"] == "pisang"
                )
                iou_limit = 0.50 if both_single_banana else 0.36
                contain_limit = 0.80 if both_single_banana else 0.62
                if iou(r["xyxy"], s["xyxy"]) >= iou_limit:
                    is_duplicate = True
                    break
                inter = intersection(r["xyxy"], s["xyxy"])
                smaller = min(area(r["xyxy"]), area(s["xyxy"]))
                if smaller > 0 and inter / smaller >= contain_limit:
                    is_duplicate = True
                    break
                if area(s["xyxy"]) > 0 and inter / area(s["xyxy"]) >= 0.60:
                    contained_children += 1
            if is_duplicate or contained_children >= 2:
                continue
            final.append(r)

        cleaned_final = []
        for i, r in enumerate(final):
            children = sum(
                1 for j, s in enumerate(final)
                if i != j and area(r["xyxy"]) > 1.4 * area(s["xyxy"])
                and intersection(r["xyxy"], s["xyxy"]) / max(1, area(s["xyxy"])) >= 0.60
            )
            if children < 2:
                cleaned_final.append(r)
        final = cleaned_final

        if any(r.get("pass_penyelamat") for r in final):
            final = final[:1]
        fb_note = ""
        if not final and not camera:
            fallback, fb_note = self._closeup_fallback(image)
            if fallback is not None:
                return summarize([fallback], len(rows) + 1)
        debug_note = (max(rejected_notes, key=lambda x: x[0])[1] if (not final and rejected_notes) else "") or fb_note
        if camera:
            gc.collect()
        return summarize(final, len(rows), debug_note)

    def original(self, image, raw):
        rows = [dict(r) for r in raw if (r["skor_yolo"] or 0) > float(np.float32(0.30))]
        for start in range(0, len(rows), 16):
            chunk = rows[start:start + 16]
            probs = probabilities(self.mobile(np.stack([prepare_crop(image.crop(r["xyxy"])) for r in chunk]),
                                            training=False), 9)
            for r, p in zip(chunk, probs):
                fruit, stage = self.names[int(p.argmax())].split("_", 1)
                r.update(jenis=r["jenis_yolo"], kematangan_tampil=stage.replace("_", " ") if fruit == r["jenis_yolo"] else None)
        return summarize(rows, len(rows))


def load_engine(root, yolo_weights=None, mobile_path=None, labels_path=None, mango_path=None):
    import tensorflow as tf
    from ultralytics import YOLO
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = Path(root)
    names = json.loads(Path(labels_path or root / "class_names.json").read_text(encoding="utf-8-sig"))
    if isinstance(names, dict):
        names = names["class_names"]
    model = tf.keras.models.load_model(mobile_path or root / "best_model.keras", compile=False)
    if tuple(model.input_shape[1:]) != (224, 224, 3) or tuple(model.output_shape[1:]) != (9,):
        raise ValueError("Periksa MobileNet sembilan kelas yang dipilih.")
    mp = Path(mango_path or root / "alphonso.keras")
    mango = tf.keras.models.load_model(mp, compile=False) if mp.is_file() else None
    if mango is not None and (tuple(mango.input_shape[1:]) != (224, 224, 3) or tuple(mango.output_shape[1:]) != (3,)):
        raise ValueError("Ukuran model khusus mangga berbeda.")
    bp_keras = root / "pisang_stage.keras"
    banana_keras = tf.keras.models.load_model(bp_keras, compile=False) if bp_keras.is_file() else None
    banana_det_path = root / "pisang_satuan.pt"
    banana_detector = YOLO(str(banana_det_path)) if banana_det_path.is_file() else None
    if banana_detector is not None:
        print("Mode deteksi pisang per-1 buah aktif (models/pisang_satuan.pt)")
    banana_path = root / "tahap_pisang.npz"
    return Engine(YOLO(str(yolo_weights or root / "best.pt")), model, names, Vision(root / VISION_FILE),
                  CropHead.load(root / "jenis_crop.npz", TYPES), mango,
                  CropHead.load(banana_path, STAGES) if banana_path.is_file() else None,
                  CropHead.load(root / "dasar_crop.npz", TYPES) if (root / "dasar_crop.npz").is_file() else None,
                  banana_keras=banana_keras, banana_detector=banana_detector)


def preview(rgb, record):
    img = rgb.copy()
    img.thumbnail((880, 520), Image.Resampling.LANCZOS)
    sx, sy = img.width / rgb.width, img.height / rgb.height
    draw = ImageDraw.Draw(img)
    for r in record["objek"]:
        b = r["xyxy"]
        rect = tuple(int(k * v) for k, v in zip(b, [sx, sy, sx, sy]))
        color = "#146442" if r["kematangan_tampil"] else "#845014"
        text = f"{r['jenis']} | {r['kematangan_tampil'] or 'kematangan belum pasti'}"
        w = int(draw.textlength(text)) + 5
        x, y = max(0, min(rect[0], img.width - w)), max(0, rect[1] - 15)
        draw.rectangle(rect, outline=color, width=2)
        draw.rectangle((x, y, x + w, y + 14), fill=color)
        draw.text((x + 2, y + 1), text, fill="white")
    return img
