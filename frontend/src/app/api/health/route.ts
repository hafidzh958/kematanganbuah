import { NextResponse } from "next/server";

export const runtime = "nodejs";

export async function GET() {
  const base = (process.env.BACKEND_API_URL?.trim() || "http://127.0.0.1:5000").replace(
    /\/+$/,
    ""
  );
  try {
    const res = await fetch(`${base}/health`, { cache: "no-store" });
    const data = await res.json().catch(() => ({}));
    return NextResponse.json({
      frontend: "ok",
      backend_url: base,
      backend_http_status: res.status,
      backend_response: data,
    });
  } catch (err) {
    return NextResponse.json(
      {
        frontend: "ok",
        backend_url: base,
        backend_error: err instanceof Error ? err.message : "Unreachable",
      },
      { status: 502 }
    );
  }
}
