import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const maxDuration = 60;

function getBackendBaseUrl(): string {
  const raw = process.env.BACKEND_API_URL?.trim() || "http://127.0.0.1:5000";
  return raw.replace(/\/+$/, "");
}

export async function POST(request: NextRequest) {
  const backendBase = getBackendBaseUrl();

  try {
    const incomingForm = await request.formData();
    const foto = incomingForm.get("foto");
    const mode = incomingForm.get("mode");

    if (!foto || !(foto instanceof Blob)) {
      return NextResponse.json(
        { error: "Pilih foto dan sumber yang sesuai." },
        { status: 400 }
      );
    }

    const forwardForm = new FormData();
    const filename =
      "name" in foto && typeof foto.name === "string" && foto.name
        ? foto.name
        : "kamera.jpg";
    forwardForm.append("foto", foto, filename);
    forwardForm.append("mode", typeof mode === "string" ? mode : "unggah");

    const upstream = await fetch(`${backendBase}/prediksi`, {
      method: "POST",
      body: forwardForm,
      cache: "no-store",
    });

    const contentType = upstream.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      const text = await upstream.text();
      return NextResponse.json(
        {
          error:
            "Backend AI belum merespons JSON. Pastikan `python run_lokal.py` sudah berjalan di terminal backend.",
          detail: text.slice(0, 200),
        },
        { status: upstream.status >= 400 ? upstream.status : 502 }
      );
    }

    const payload = await upstream.json();
    return NextResponse.json(payload, {
      status: upstream.status,
      headers: { "Cache-Control": "no-store" },
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Koneksi ke backend gagal.";
    return NextResponse.json(
      {
        error: `Backend AI (${backendBase}) tidak terjangkau. Pastikan python run_lokal.py sedang berjalan. (${message})`,
      },
      { status: 502 }
    );
  }
}
