from pathlib import Path
import json
import math

import cv2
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


def hsv_color_ratios(crop):
    """Hitung rasio piksel hijau, kuning, oranye/merah, dan gelap pada area tengah buah."""
    center = tighten_crop(crop, 0.12).convert("RGB")
    rgb = np.asarray(center, dtype=np.uint8)
    if rgb.size == 0:
        return 0.0, 0.0, 0.0, 0.0

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    green_ratio = float(np.mean((h >= 36) & (h <= 90) & (s >= 45) & (v >= 30)))
    yellow_ratio = float(np.mean((h >= 19) & (h <= 34) & (s >= 75) & (v >= 100)))
    orange_red_ratio = float(np.mean(((h <= 18) | (h >= 165)) & (s >= 60) & (v >= 45)))
    dark_ratio = float(np.mean(v <= 80))
    return green_ratio, yellow_ratio, orange_red_ratio, dark_ratio


def hsv_ripeness_hint(crop, fruit):
    """Hitung penyeimbang probabilitas kematangan berbasis rasio warna HSV pada area tengah buah."""
    hint = np.zeros(3, dtype=np.float32)
    green_ratio, yellow_ratio, orange_red_ratio, dark_ratio = hsv_color_ratios(crop)

    if fruit == "pisang":
        if yellow_ratio >= 0.35 and 0.015 <= dark_ratio <= 0.45 and green_ratio < 0.18 and orange_red_ratio < 0.35:
            hint[2] = 0.18
    elif fruit in ("mangga", "tomat"):
        if green_ratio > 0.65:
            hint[0] = 0.18
    return hint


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


def boxes_adjacent(a, b, pad_ratio=0.10):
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
                 mango_stage=None, banana_stage=None, background_head=None, banana_keras=None):
        self.yolo, self.mobile, self.names = yolo, mobile, names
        self.vision, self.type_head = vision, type_head
        self.mango_stage, self.banana_stage = mango_stage, banana_stage
        self.banana_keras = banana_keras
        self.background_head = background_head
        expected = {f"{f}_{s.replace(' ', '_')}" for f in FRUITS for s in STAGES}
        if len(names) != 9 or set(names) != expected or yolo.names != {0: "banana", 1: "mango", 2: "tomato"}:
            raise ValueError("Urutan atau nama kelas buah berbeda dari ekspor proyek.")
        self.stage_index = {f: [names.index(f + "_" + s.replace(" ", "_")) for s in STAGES] for f in FRUITS}

    def _run_yolo_pass(self, image, conf=0.12, imgsz=640, rescue=False):
        args = dict(YOLO_ARGS, imgsz=imgsz)
        classes = None if rescue else [0, 1, 2]
        result = self.yolo.predict(source=image, conf=conf, classes=classes, **args)[0]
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
                if rescue and not (0.02 <= ratio <= 0.65):
                    continue
                rows.append(dict(xyxy=box, jenis_yolo=fruit, skor_yolo=float(score),
                                 pendamping=0.0, sumber="FALLBACK" if rescue else "YOLO",
                                 pass_penyelamat=rescue))
        if rescue:
            rows.sort(key=lambda r: r["skor_yolo"], reverse=True)
            rows = rows[:4]
        return rows

    def yolo_candidates(self, image, camera=False):
        rows = self._run_yolo_pass(image, conf=0.12, imgsz=640, rescue=False)
        if not rows and not camera:
            rows = self._run_yolo_pass(image, conf=0.045, imgsz=960, rescue=True)
        return rows

    def mango_candidates(self, image, raw, camera=False):
        original = sorted((r for r in raw if r["jenis_yolo"] == "mangga"), key=lambda r: -r["skor_yolo"])
        if camera:
            return [dict(p) for p in original if p["skor_yolo"] >= 0.12]

        if any(p.get("pass_penyelamat") for p in original):
            return [dict(p) for p in original]

        if len(original) >= 2 and original[0]["skor_yolo"] >= 0.55:
            return [dict(p) for p in original if p["skor_yolo"] >= 0.12]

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
                if p["skor_yolo"] >= 0.12:
                    selected.append(dict(p, score_confirmation_mangga=other["skor_yolo"]))
                elif other["skor_yolo"] >= 0.18:
                    selected.append(dict(other, resolusi_tinggi_saja=True))
            elif p["skor_yolo"] >= 0.12:
                selected.append(dict(p))
        for j, o in enumerate(large):
            if j not in used and o["skor_yolo"] >= 0.18:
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
            matches = [(iou(box, r["xyxy"]), r) for r in rows if r["jenis_yolo"] == "pisang" and r["sumber"] == "YOLO"]
            match = max(matches, key=lambda p: p[0], default=(0, None))
            if match[0] >= 0.35:
                match[1]["pendamping"] = max(match[1]["pendamping"], float(score))
                if area(box) > area(match[1]["xyxy"]) * 1.25 and score >= 0.55:
                    match[1]["xyxy"] = box
                    match[1]["sumber"] = "dua detektor"
            else:
                rows.append(dict(xyxy=box, jenis_yolo="pisang", skor_yolo=None, pendamping=float(score),
                                 sumber="FALLBACK"))
        clean = []
        for r in rows:
            if face_match(r["xyxy"], faces):
                continue
            if any(iou(r["xyxy"], b) >= 0.55 for b in clutter):
                if r["jenis_yolo"] != "mangga":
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
        hint = hsv_ripeness_hint(crop, fruit)
        tight, wide = p[indices], context_p[indices]

        if fruit == "tomat":
            p_adj = p.copy()
            p_adj[indices] += hint
            stage = stable_stage(p_adj[indices], 0.45, 0.08)
            return STAGES[stage] if stage is not None and p_adj.argmax() == indices[stage] else None

        t_sub = tight / max(1e-6, float(tight.sum()))
        w_sub = wide / max(1e-6, float(wide.sum()))
        average = (t_sub + w_sub) / 2.0

        if fruit == "mangga":
            if self.mango_stage is not None:
                pred = self._run_mango_specialist(crop)
                if float(t_sub[0]) >= 0.70 and float(w_sub[0]) >= 0.65:
                    blend = 0.30 * pred + 0.70 * average
                else:
                    blend = 0.55 * pred + 0.45 * average
                idx = stable_stage(blend + hint, 0.44, 0.07)
                if idx is not None:
                    return STAGES[idx]
                special = stable_stage(pred + hint, 0.48, 0.08)
                if special is not None:
                    return STAGES[special]
            idx = stable_stage(average + hint, 0.46, 0.08)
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
            blend = np.mean(probs_list, axis=0) + hint
            idx = stable_stage(blend, 0.42, 0.06)
            if idx is not None:
                return STAGES[idx]

        idx = stable_stage(average + hint, 0.48, 0.10)
        if idx is not None and int((t_sub + hint).argmax()) == int((w_sub + hint).argmax()) == idx:
            return STAGES[idx]
        return None

    def resolve_fruit_and_accept(self, row, type_p, mobile_p, crop, camera):
        fruit = row.get("jenis_yolo")
        d = row.get("skor_yolo") or 0.0
        latar_limit = 0.45

        if row.get("pass_penyelamat"):
            if is_blurry_background(tighten_crop(crop, 0.15), threshold=28.0):
                return None
            best_idx = int(type_p[:3].argmax())
            best_fruit = FRUITS[best_idx]
            mobile_agrees = self.names[int(mobile_p.argmax())].startswith(best_fruit + "_")
            support = float(mobile_p[self.stage_index[best_fruit]].sum())
            if type_p[3] < 0.25 and float(type_p[best_idx]) >= 0.68 and mobile_agrees and support >= 0.68:
                return best_fruit
            return None

        if float(type_p[3]) >= latar_limit or (int(type_p.argmax()) == 3 and float(type_p[3]) >= 0.42):
            return None

        if d < 0.45 and is_blurry_background(tighten_crop(crop, 0.15), threshold=28.0):
            return None

        supports = [float(mobile_p[self.stage_index[f]].sum()) for f in FRUITS]
        mobile_top = self.names[int(mobile_p.argmax())]

        # Tolak kandidat non-YOLO kecuali CropHead >= 0.75 DAN MobileNet kelas sama >= 0.70
        if not fruit or row.get("skor_yolo") is None or fruit not in FRUITS:
            best_idx = int(type_p[:3].argmax())
            best_fruit = FRUITS[best_idx]
            if (float(type_p[best_idx]) >= 0.75
                    and mobile_top.startswith(best_fruit + "_")
                    and float(mobile_p.max()) >= 0.70):
                return best_fruit
            return None

        green_ratio, _, _, _ = hsv_color_ratios(crop)
        if d < 0.35 and green_ratio > 0.70 and mobile_top.endswith("_setengah_matang"):
            return None

        # Koreksi silang dua arah jika CropHead dan MobileNet sepakat pada buah alternatif
        orig_idx = FRUITS.index(fruit)
        crop_alt = int(type_p[:3].argmax())
        mobile_alt = int(np.argmax(supports))
        if crop_alt != orig_idx and crop_alt == mobile_alt:
            alt_score = float(type_p[crop_alt]) + supports[crop_alt]
            orig_score = float(type_p[orig_idx]) + supports[orig_idx]
            if alt_score >= 0.72 and alt_score > orig_score:
                fruit = FRUITS[crop_alt]

        idx = FRUITS.index(fruit)
        q = float(type_p[idx])
        same = int(type_p.argmax()) == idx

        if row.get("tumpang_tindih_benda"):
            return fruit if (same and q >= 0.70 and d >= 0.35) else None

        mobile_agrees = mobile_top.startswith(fruit + "_")
        support = supports[idx]

        # Verifikasi gabungan untuk kandidat YOLO ambang rendah (conf >= 0.12)
        if d >= 0.12 and q >= 0.40 and support >= 0.40:
            return fruit

        if fruit == "tomat":
            if not row.get("tomat_lain") and type_p[3] >= latar_limit and d < 0.55:
                return None
            if same and q >= 0.35 and d >= 0.15:
                return fruit
            if mobile_agrees and support >= 0.55 and d >= 0.18 and type_p[3] < latar_limit:
                return fruit
            return fruit if (d >= 0.25 and type_p[3] < latar_limit) else None

        if fruit == "mangga":
            if d >= 0.25 and (q >= 0.45 or support >= 0.45):
                return fruit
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
        if float(type_p[3]) >= latar_limit:
            return None
        if row.get("sumber") in {"detektor pisang", "FALLBACK"}:
            return fruit if (row["pendamping"] >= 0.38 and ((same and q >= 0.22) or row["pendamping"] >= 0.60)) else None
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

        img_area = max(1, image.width * image.height)

        def dominant_tone(box):
            green_ratio, yellow_ratio, _, _ = hsv_color_ratios(image.crop(box))
            return yellow_ratio - green_ratio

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
                tone_curr = dominant_tone(box)
                for j in range(i + 1, len(bananas)):
                    if j in used:
                        continue
                    other_box = bananas[j]["xyxy"]
                    if not boxes_adjacent(box, other_box, pad_ratio=0.10):
                        continue
                    cand_box = [
                        min(box[0], other_box[0]),
                        min(box[1], other_box[1]),
                        max(box[2], other_box[2]),
                        max(box[3], other_box[3]),
                    ]
                    if area(cand_box) > 0.45 * img_area:
                        continue
                    if abs(tone_curr - dominant_tone(other_box)) >= 0.35:
                        continue
                    box = cand_box
                    tone_curr = dominant_tone(box)
                    curr["skor_yolo"] = max(curr["skor_yolo"] or 0.0, bananas[j]["skor_yolo"] or 0.0)
                    curr["pendamping"] = max(curr["pendamping"], bananas[j]["pendamping"])
                    curr["skor_jenis"] = max(curr["skor_jenis"], bananas[j]["skor_jenis"])
                    used.add(j)
                    merged = True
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

    def analyze(self, image, camera=False, raw=None):
        raw = self.yolo_candidates(image, camera=camera) if raw is None else raw
        for r in raw:
            sumber_raw = "FALLBACK" if (r.get("sumber") == "FALLBACK" or r.get("skor_yolo") is None or r.get("pass_penyelamat")) else "YOLO"
            print(f"[DEBUG] KANDIDAT sumber={sumber_raw} | YOLO={r.get('jenis_yolo')}({r.get('skor_yolo') or 0:.2f}) | xyxy={r.get('xyxy')}")
        rows = self.candidates(image, camera, raw)
        if not rows:
            if raw:
                top_raw = max(raw, key=lambda r: r["skor_yolo"] or 0)
                note = f"kandidat mentah {top_raw['jenis_yolo']} {top_raw['skor_yolo']:.2f} tersaring konteks"
            else:
                note = "YOLO tidak mendeteksi objek >= 0.045"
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
                label = self.names[int(p.argmax())]
                resolved_fruit = None
                grade = None
                sumber_tag = "FALLBACK" if (row.get("sumber") == "FALLBACK" or row.get("skor_yolo") is None or row.get("pass_penyelamat")) else "YOLO"
                if row["jenis_yolo"] != "tomat" and base_scores is not None and base_scores[j, 3] >= 0.88:
                    rejected_notes.append((row["skor_yolo"] or 0, f"{row['jenis_yolo']} YOLO {row['skor_yolo'] or 0:.2f}, dasar_latar {base_scores[j, 3]:.2f}"))
                else:
                    resolved_fruit = self.resolve_fruit_and_accept(row, q, p, crops[j], camera)
                    if resolved_fruit is None:
                        rejected_notes.append((row["skor_yolo"] or 0, f"{row['jenis_yolo']} YOLO {row['skor_yolo'] or 0:.2f}, latar {q[3]:.2f}"))
                    else:
                        grade = self.grade(resolved_fruit, p, all_p[j + len(chunk)], crops[j], feat[j])
                print(f"[DEBUG] sumber={sumber_tag} | YOLO={row['jenis_yolo']}({row['skor_yolo'] or 0:.2f}) | CropHead={dict(zip(TYPES, np.round(q, 2)))} | MobileNet={label}({p.max():.2f}) -> HASIL={resolved_fruit} | {grade}")
                if resolved_fruit is None:
                    continue
                row.update(jenis=resolved_fruit, jenis_sepakat=label.startswith(resolved_fruit + "_"),
                           label_mobilenet=label, skor_mobilenet=float(p.max()),
                           skor_jenis=float(q[FRUITS.index(resolved_fruit)]),
                           kematangan_tampil=grade)
                accepted.append(row)

        if not camera:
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
                if iou(r["xyxy"], s["xyxy"]) >= 0.30:
                    is_duplicate = True
                    break
                inter = intersection(r["xyxy"], s["xyxy"])
                smaller = min(area(r["xyxy"]), area(s["xyxy"]))
                if smaller > 0 and inter / smaller >= 0.55:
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
        debug_note = max(rejected_notes, key=lambda x: x[0])[1] if (not final and rejected_notes) else ""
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
    banana_path = root / "tahap_pisang.npz"
    return Engine(YOLO(str(yolo_weights or root / "best.pt")), model, names, Vision(root / VISION_FILE),
                  CropHead.load(root / "jenis_crop.npz", TYPES), mango,
                  CropHead.load(banana_path, STAGES) if banana_path.is_file() else None,
                  CropHead.load(root / "dasar_crop.npz", TYPES) if (root / "dasar_crop.npz").is_file() else None,
                  banana_keras=banana_keras)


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
