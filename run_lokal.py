from pathlib import Path
from mesin import load_engine, YOLO_DEVICE
from app import create_app

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    print("Memuat model deteksi kematangan buah... (Device:", YOLO_DEVICE, ")")
    engine = load_engine(ROOT)
    app = create_app(engine, ROOT)
    print("\nServer aktif! Buka di browser: http://127.0.0.1:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
