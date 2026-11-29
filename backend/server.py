"""WSGI entrypoint untuk deployment produksi (Hugging Face Spaces / Docker / Gunicorn)."""
import os

from run_lokal import build_local_app

app = build_local_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    app.run(host="0.0.0.0", port=port, debug=False)
