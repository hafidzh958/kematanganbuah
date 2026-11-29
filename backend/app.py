import base64
import io
import os
import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError
from mesin import load_engine, preview


def create_app(engine, directory):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    model_lock = threading.Lock()

    @app.get("/")
    def halaman():
        return send_file(Path(directory) / "index.html", max_age=0)

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error="Ukuran unggahan melebihi 16 MB."), 413

    @app.post("/prediksi")
    def predict():
        foto = request.files.get("foto")
        mode = request.form.get("mode", "unggah")
        if foto is None or mode not in {"unggah", "kamera"}:
            return jsonify(error="Pilih foto dan sumber yang sesuai."), 400
        try:
            with Image.open(foto.stream) as raw:
                if raw.format not in {"JPEG", "PNG", "WEBP"} or raw.width * raw.height > 32_000_000:
                    return jsonify(error="Gunakan JPG, PNG, atau WebP hingga 32 megapiksel."), 400
                rgb = ImageOps.exif_transpose(raw).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            return jsonify(error="Foto gagal dibaca."), 400
        with model_lock:
            try:
                record = engine.analyze(rgb, camera=mode == "kamera")
            except RuntimeError as exc:
                if "not enough memory" in str(exc).lower():
                    return jsonify(error="RAM perangkat sedang penuh saat memproses gambar. Tutup beberapa tab browser lalu coba lagi."), 503
                return jsonify(error=f"Gagal menganalisis gambar: {exc}"), 500
            except Exception as exc:
                return jsonify(error=f"Gagal menganalisis gambar: {exc}"), 500
        if mode == "unggah":
            pic = io.BytesIO()
            preview(rgb, record).save(pic, "JPEG", quality=90)
            record["gambar"] = base64.b64encode(pic.getvalue()).decode("ascii")
        resp = jsonify(record)
        resp.headers["Cache-Control"] = "no-store"
        return resp
    return app
