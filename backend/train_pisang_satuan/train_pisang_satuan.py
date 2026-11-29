"""Script training YOLO detektor pisang per-1 buah (pisang_satuan.pt).

Cara pakai (setelah ekstrak dataset YOLO dari Roboflow/Kaggle):
    ..\\venv\\Scripts\\python.exe train_pisang_satuan.py --data dataset/data.yaml --epochs 50

Hasil akhir otomatis disalin ke:
    ../models/pisang_satuan.pt
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


def normalize_to_single_class(data_yaml: Path, work_dir: Path) -> Path:
    """Satukan semua kelas di dataset (mis. ripe/unripe/overripe) menjadi 1 kelas: banana.

    Kematangan pisang tetap diklasifikasikan oleh MobileNet + pisang_stage.keras,
    sehingga YOLO cukup fokus mendeteksi kotak setiap 1 buah pisang dengan akurat.
    """
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    src_root = data_yaml.parent.resolve()
    dst_root = work_dir / "dataset_single_class"
    if dst_root.exists():
        shutil.rmtree(dst_root)
    shutil.copytree(src_root, dst_root)

    for txt in dst_root.rglob("*.txt"):
        if txt.name.lower() in {"readme.txt", "classes.txt"}:
            continue
        lines = []
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                parts[0] = "0"
                lines.append(" ".join(parts))
        txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    cfg["nc"] = 1
    cfg["names"] = ["banana"]
    cfg["path"] = str(dst_root)
    out_yaml = dst_root / "data.yaml"
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih model YOLO deteksi pisang per-1 buah.")
    parser.add_argument("--data", required=True, help="Path ke file data.yaml dataset YOLO")
    parser.add_argument("--model", default="yolo11n.pt", help="Model dasar Ultralytics (default: yolo11n.pt)")
    parser.add_argument("--epochs", type=int, default=50, help="Jumlah epoch training (default: 50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran gambar training (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--device", default="", help="Device training, mis. '0' untuk GPU atau 'cpu'")
    parser.add_argument("--keep-classes", action="store_true", help="Jangan satukan kelas menjadi 1 kelas banana")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_yaml = Path(args.data).resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml tidak ditemukan: {data_yaml}")

    if not args.keep_classes:
        print("Menyatukan semua label menjadi 1 kelas ('banana') agar deteksi lokasi per-1 pisang lebih fokus...")
        data_yaml = normalize_to_single_class(data_yaml, script_dir / "work")

    model = YOLO(args.model)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device or None,
        project=str(script_dir / "runs"),
        name="pisang_satuan",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Bobot best.pt tidak ditemukan di {best_pt}")

    target = script_dir.parent / "models" / "pisang_satuan.pt"
    shutil.copy2(best_pt, target)
    print(f"\nSelesai! Model dipasang ke: {target}")
    print("Restart backend (run_lokal.py) untuk mengaktifkan deteksi pisang per-1 buah.")


if __name__ == "__main__":
    main()
