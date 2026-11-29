# Matangin — Deteksi Kematangan Buah Berbasis AI

**Matangin** adalah aplikasi web *computer vision* untuk mendeteksi dan mengklasifikasikan tingkat kematangan buah **Mangga**, **Pisang**, dan **Tomat** secara visual (*Mentah*, *Setengah Matang*, *Matang*, atau *Belum Pasti*) lengkap dengan skor *confidence* dan saran penyimpanan.

- **Live Demo**: https://kematanganbuah.vercel.app
- **Model Weights**: [`backend/models/`](./backend/models)

---

## Hasil & Tampilan Proyek

### 1. Antarmuka Web (Next.js 15 — Responsif Desktop & Mobile)

![Tampilan Beranda Matangin](./docs/screenshots/hero-desktop.png)

### 2. Contoh Hasil Deteksi AI

| Deteksi Pisang | Deteksi Tomat |
| :---: | :---: |
| ![Hasil Deteksi Pisang](./docs/screenshots/hasil-pisang.jpg) | ![Hasil Deteksi Tomat](./docs/screenshots/hasil-tomat.jpg) |

---

## Fitur Utama

- **Deteksi Multi-Objek & 3 Komoditas**: Mendukung **Mangga**, **Pisang** (termasuk deteksi buah satuan), dan **Tomat** (termasuk foto *close-up*).
- **2 Mode Input**:
  - **Unggah Foto** (`JPG`, `PNG`, `WebP` hingga 16 MB) dengan gambar hasil anotasi *bounding box*.
  - **Kamera Langsung** untuk inspeksi *real-time* langsung dari browser desktop maupun HP.
- **Klasifikasi 4 Status Kematangan**: `Mentah`, `Setengah Matang`, `Matang`, dan `Belum Pasti` (jika pencahayaan/fokus kurang jelas).
- **Saran Penyimpanan Otomatis**: Rekomendasi penanganan buah sesuai jenis dan tingkat kematangan yang terdeteksi.

---

## Arsitektur & Daftar Model AI

Pipeline inferensi menggabungkan deteksi objek berbasis **YOLOv8 + MobileNetV3 SSDLite** dengan klasifikasi kematangan **Keras/TensorFlow** khusus per komoditas:

| File Model | Framework | Fungsi |
| :--- | :--- | :--- |
| [`backend/models/best.pt`](./backend/models/best.pt) | Ultralytics YOLO | Detektor objek buah utama (Mangga, Pisang, Tomat) |
| [`backend/models/pisang_satuan.pt`](./backend/models/pisang_satuan.pt) | Ultralytics YOLO | Detektor khusus pisang satuan dalam satu sisir/tandan |
| [`backend/models/best_model.keras`](./backend/models/best_model.keras) | TensorFlow / Keras | Klasifikasi tingkat kematangan umum |
| [`backend/models/alphonso.keras`](./backend/models/alphonso.keras) | TensorFlow / Keras | Klasifikasi tingkat kematangan khusus Mangga |
| [`backend/models/pisang_stage.keras`](./backend/models/pisang_stage.keras) | TensorFlow / Keras | Klasifikasi tahap kematangan khusus Pisang |
| [`backend/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth`](./backend/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth) | PyTorch / TorchVision | Detektor pendamping & penyaring non-buah |
| [`backend/models/class_names.json`](./backend/models/class_names.json) & [`jenis_crop.npz`](./backend/models/jenis_crop.npz) | Metadata / NumPy | Pemetaan label kelas dan fitur pengenalan jenis buah |

---

## Struktur Proyek

```text
kematanganbuah/
├── backend/                  # Backend AI Python (Flask + YOLO + TensorFlow + PyTorch)
│   ├── models/               # Bobot model terlatih (.pt, .keras, .pth, .npz, .json)
│   ├── train_pisang_satuan/  # Skrip & notebook pelatihan detektor pisang satuan
│   ├── app.py                # Endpoint Flask (/prediksi)
│   ├── mesin.py              # Pipeline inferensi & penggabungan skor model
│   ├── penyaring.py          # Penyaring objek & konteks crop
│   ├── run_lokal.py          # Runner lokal (http://127.0.0.1:5000)
│   ├── server.py             # Entrypoint WSGI produksi (Gunicorn)
│   └── Dockerfile            # Container siap deploy (CPU-only PyTorch + TF CPU)
├── frontend/                 # Frontend Next.js 15 (App Router + TypeScript)
│   ├── public/images/        # Aset visual komoditas
│   └── src/
│       ├── app/api/health/   # Proxy cek status backend
│       ├── app/api/prediksi/ # Proxy inferensi ke backend AI
│       └── components/       # UI interaktif Matangin
└── docs/screenshots/         # Tangkapan layar & contoh output deteksi
```

---

## Cara Menjalankan Secara Lokal

### Prasyarat
- **Python 3.10 – 3.12** (disarankan 3.11 atau 3.12)
- **Node.js 20+**

### 1. Clone Repository
```bash
git clone https://github.com/hafidzh958/kematanganbuah.git
cd kematanganbuah
```

### 2. Jalankan Backend AI (Terminal 1)
```bash
cd backend
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
python run_lokal.py
```
Tunggu hingga muncul: `Backend AI aktif di: http://127.0.0.1:5000`

### 3. Jalankan Frontend Next.js (Terminal 2)
```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```
Buka browser di **http://localhost:3000** (cek koneksi backend di **http://localhost:3000/api/health**).

---

## Deployment

- **Frontend**: Dideploy ke **Vercel** (Root Directory: `frontend`) dengan environment variable `BACKEND_API_URL` yang mengarah ke URL backend publik.
- **Backend**: Tersedia [`backend/Dockerfile`](./backend/Dockerfile) dan [`backend/server.py`](./backend/server.py) (Gunicorn port `7860`) untuk deployment ke platform container seperti Railway, VPS, atau Docker host lainnya.
