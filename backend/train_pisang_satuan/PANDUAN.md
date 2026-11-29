# Panduan Menyiapkan Model Deteksi Pisang Per-1 Buah

Backend (`mesin.py`) sekarang sudah mendukung mode **deteksi pisang per-1 buah** secara otomatis begitu file `models/pisang_satuan.pt` tersedia.

Saat `models/pisang_satuan.pt` ada:
- Deteksi **pisang** memakai `models/pisang_satuan.pt` (per 1 buah, tidak digabung menjadi 1 sisir).
- Deteksi **mangga & tomat** tetap memakai `models/best.pt` seperti biasa.
- Penilaian **kematangan** tiap 1 buah pisang tetap memakai `best_model.keras` + `pisang_stage.keras`.

---

## Cara Melatih `pisang_satuan.pt` (Disarankan: Google Colab GPU T4)

Karena laptop saat ini berjalan di CPU, training di **Google Colab (T4 GPU gratis)** jauh lebih cepat (~5–10 menit dibanding berjam-jam di CPU):

1. Buka [Google Colab](https://colab.research.google.com/) dan unggah file `train_pisang_satuan.ipynb` dari folder ini.
2. Pilih menu **Runtime → Change runtime type → T4 GPU**.
3. Ambil API key gratis di [Roboflow](https://app.roboflow.com/) lalu isi `ROBOFLOW_API_KEY` di sel ke-2.
   - Pastikan dataset yang dipilih melabeli **setiap 1 buah pisang** (contoh: `banana-single-fruit-v2` di Roboflow Universe, atau dataset buatan sendiri).
4. Jalankan semua sel (1 sampai 5).
5. File `pisang_satuan.pt` akan otomatis terunduh. Salin file tersebut ke:
   ```text
   backend/models/pisang_satuan.pt
   ```
6. Restart backend:
   ```powershell
   cd "D:\Zaidan Semester 5\kematanganbuah_nextjs_lengkap\kematanganbuah_lengkap\backend"
   .\venv\Scripts\python.exe run_lokal.py
   ```
   Jika berhasil, terminal akan menampilkan:
   `Mode deteksi pisang per-1 buah aktif (models/pisang_satuan.pt)`

---

## Opsi Training Lokal (Jika Sudah Punya Dataset & GPU Lokal)

Ekstrak dataset format YOLO (`data.yaml` + folder `train/` dan `valid/`), lalu jalankan:
```powershell
cd "D:\Zaidan Semester 5\kematanganbuah_nextjs_lengkap\kematanganbuah_lengkap\backend\train_pisang_satuan"
..\venv\Scripts\python.exe train_pisang_satuan.py --data path\ke\data.yaml --epochs 50
```
Model hasil training akan otomatis disalin ke `backend/models/pisang_satuan.pt`.
