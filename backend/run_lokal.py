"""Jalankan backend AI Flask secara lokal di http://127.0.0.1:5000 untuk dipanggil Next.js."""
from pathlib import Path

from flask import jsonify

from app import create_app
from mesin import YOLO_DEVICE, load_engine

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


def build_local_app():
    engine = load_engine(MODEL_DIR)
    app = create_app(engine, ROOT)

    @app.get("/health")
    def health():
        return jsonify(status="ok", device=str(YOLO_DEVICE), service="periksa-buah-lokal")

    @app.route("/prediksi", methods=["OPTIONS"])
    def predict_options():
        return "", 204

    @app.after_request
    def add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        return response

    return app


if __name__ == "__main__":
    print("Memuat 7 file model deteksi kematangan buah... (Device:", YOLO_DEVICE, ")")
    app = build_local_app()
    print("\nBackend AI aktif di: http://127.0.0.1:5000")
    print("Jalankan frontend Next.js di terminal kedua lalu buka http://localhost:3000\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
