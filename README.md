# Periksa Buah - Paket Lengkap Lokal (Next.js + Backend AI Python)

Paket ini sudah berisi:
- **`backend/`**: Backend AI Python (`mesin.py` versi terbaru yang sudah memperbaiki kasus tumpukan mangga hijau & close-up tomat, `penyaring.py`, `app.py`, `run_lokal.py`) lengkap dengan **7 file bobot model** di `backend/models/`.
- **`frontend/`**: Frontend **Next.js 15 (App Router + TypeScript)** yang sudah terkonfigurasi otomatis ke `http://127.0.0.1:5000`.

## Persyaratan di Laptop Windows
- **Python 3.10 - 3.12** (disarankan 3.11 atau 3.12 agar TensorFlow & PyTorch lancar)
- **Node.js 20+**

## Cara Menjalankan di `D:\Zaidan Semester 5\kematanganbuah_lengkap`

### Terminal 1: Jalankan Backend AI (Python)
Buka PowerShell/CMD pertama:
```powershell
cd "D:\Zaidan Semester 5\kematanganbuah_lengkap\backend"
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python run_lokal.py
```
Tunggu hingga muncul tulisan:
`Backend AI aktif di: http://127.0.0.1:5000`

### Terminal 2: Jalankan Frontend (Next.js)
Buka PowerShell/CMD kedua:
```powershell
cd "D:\Zaidan Semester 5\kematanganbuah_lengkap\frontend"
npm install
npm run dev
```
Lalu buka browser dan akses: **http://localhost:3000**

## Catatan
- Pastikan **Terminal 1 (Python)** tetap terbuka selama kamu memakai web di `http://localhost:3000`.
- Untuk cek koneksi antara Next.js dan Backend AI, buka `http://localhost:3000/api/health`.
- Jika ingin ganti alamat backend (misal nanti di-deploy), ubah nilai `BACKEND_API_URL` di file `frontend/.env.local`.
