"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

type FruitKey = "pisang" | "mangga" | "tomat";
type WheelPos = "left" | "center" | "right";
type InputMode = "upload" | "camera";
type StatusTone = "idle" | "loading" | "error";

interface FruitInfo {
  name: string;
  titleLines: [string, string];
  dome: string;
  copy: string;
  cues: string;
  storage: string;
  image: string;
  alt: string;
  width: number;
  height: number;
}

interface DetectionItem {
  no?: number;
  jenis: string;
  kematangan_tampil: string | null;
  xyxy: [number, number, number, number];
  skor_mobilenet?: number | null;
  skor_jenis?: number | null;
  skor_yolo?: number | null;
  pendamping?: number | null;
}

interface PredictionResponse {
  status?: string;
  pesan?: string;
  gambar?: string;
  objek?: DetectionItem[];
  error?: string;
}

interface RipenessMeta {
  key: "unripe" | "half" | "ripe" | "uncertain";
  label: string;
  tagClass: string;
  barClass: string;
  dotClass: string;
  strokeColor: string;
}

const FRUIT_DATA: Record<FruitKey, FruitInfo> = {
  mangga: {
    name: "Mangga",
    titleLines: ["MANGGA", "HARUM SEGAR"],
    dome: "Deteksi kulit hijau mentah, semburat mengkal, hingga matang harum siap sortasi.",
    copy: "Klasifikasi tingkat kematangan mangga dari mentah hijau pekat, setengah matang, hingga matang sempurna agar penanganan pascapanen dan penyimpanan dingin lebih tepat.",
    cues: "Hijau tua menandakan mentah, semburat kuning jingga berarti setengah matang, dan warna hangat merata menandakan siap santap.",
    storage:
      "Biarkan mangga mentah di suhu ruang, lalu pindahkan ke chiller 4-8 C saat matang agar awet 3-5 hari.",
    image: "/images/mangga.webp",
    alt: "Buah mangga matang dengan daun hijau",
    width: 270,
    height: 305,
  },
  pisang: {
    name: "Pisang",
    titleLines: ["PISANG", "KUNING MANIS"],
    dome: "Mengenali pisang satuan maupun satu sisir utuh dari kulit hijau ke kuning matang.",
    copy: "Menilai kematangan langsung pada bagian badan kulit pisang untuk memisahkan pisang mentah, setengah matang untuk pajangan, dan matang siap konsumsi.",
    cues: "Kulit hijau cerah berarti mentah, kuning kehijauan berarti setengah matang, dan kuning penuh menandakan matang.",
    storage:
      "Gantung pisang setengah matang di tempat teduh suhu ruang; simpan pisang matang di chiller 4-8 C agar segar 2-3 hari.",
    image: "/images/pisang.webp",
    alt: "Sisir pisang kuning segar",
    width: 333,
    height: 249,
  },
  tomat: {
    name: "Tomat",
    titleLines: ["TOMAT", "MERAH SEGAR"],
    dome: "Membedakan rona kulit tomat dari hijau keras, jingga transisi, hingga merah penuh.",
    copy: "Memantau perubahan warna kulit tomat secara presisi untuk menjaga tekstur renyah dan menghindari penyimpanan suhu dingin yang terlalu dini.",
    cues: "Hijau muda menandakan mentah, jingga kemerahan berarti setengah matang, dan merah merata berarti matang penuh.",
    storage:
      "Simpan tomat mentah di suhu ruang dengan tangkai menghadap atas; simpan tomat matang di laci sayur kulkas.",
    image: "/images/tomat.webp",
    alt: "Buah tomat merah segar",
    width: 317,
    height: 229,
  },
};

const FRUIT_THUMBS: Record<string, string> = {
  mangga: "/images/mangga.webp",
  pisang: "/images/pisang.webp",
  tomat: "/images/tomat.webp",
};

const WHEEL_ORDER: FruitKey[] = ["pisang", "mangga", "tomat"];

const PAGE_SECTIONS = [
  { id: "beranda", num: "01", label: "Beranda" },
  { id: "sorotan", num: "02", label: "Sorotan" },
  { id: "komoditas", num: "03", label: "3 Buah" },
  { id: "detektor", num: "04", label: "Detektor" },
] as const;

type SectionId = (typeof PAGE_SECTIONS)[number]["id"];

function getRipenessMeta(stageText: string | null | undefined): RipenessMeta {
  const raw = (stageText || "").trim();
  const lower = raw.toLowerCase();

  if (!raw || lower.includes("belum pasti") || lower.includes("tidak pasti")) {
    return {
      key: "uncertain",
      label: raw || "Belum Pasti",
      tagClass: "tag-uncertain",
      barClass: "bar-uncertain",
      dotClass: "dot-uncertain",
      strokeColor: "#756367",
    };
  }
  if (lower.includes("setengah") || lower.includes("mengkal")) {
    return {
      key: "half",
      label: raw,
      tagClass: "tag-half",
      barClass: "bar-half",
      dotClass: "dot-half",
      strokeColor: "#d48308",
    };
  }
  if (lower.includes("mentah")) {
    return {
      key: "unripe",
      label: raw,
      tagClass: "tag-unripe",
      barClass: "bar-unripe",
      dotClass: "dot-unripe",
      strokeColor: "#1e7a48",
    };
  }
  if (lower.includes("matang")) {
    return {
      key: "ripe",
      label: raw,
      tagClass: "tag-ripe",
      barClass: "bar-ripe",
      dotClass: "dot-ripe",
      strokeColor: "#c42c1a",
    };
  }
  return {
    key: "uncertain",
    label: raw,
    tagClass: "tag-uncertain",
    barClass: "bar-uncertain",
    dotClass: "dot-uncertain",
    strokeColor: "#756367",
  };
}

function getStorageAdvice(
  jenis: string | undefined,
  ripenessKey: RipenessMeta["key"]
): string {
  const fruit = (jenis || "").toLowerCase();
  if (ripenessKey === "unripe") {
    if (fruit.includes("pisang"))
      return "Simpan di suhu ruang (20-25 C) dengan sirkulasi udara baik agar matang merata.";
    if (fruit.includes("mangga"))
      return "Biarkan di suhu ruang hingga beraroma harum dan sedikit empuk sebelum didinginkan.";
    if (fruit.includes("tomat"))
      return "Simpan di suhu ruang dengan tangkai di atas; hindari kulkas agar tekstur terjaga.";
    return "Simpan di suhu ruang yang sejuk dan kering untuk proses pematangan alami.";
  }
  if (ripenessKey === "half") {
    if (fruit.includes("pisang"))
      return "Simpan atau gantung di tempat teduh suhu ruang; siap konsumsi dalam 1-2 hari.";
    if (fruit.includes("mangga"))
      return "Simpan di suhu ruang 1-2 hari hingga matang penuh, atau dinginkan untuk menunda.";
    if (fruit.includes("tomat"))
      return "Simpan di suhu ruang jauh dari panas berlebih; konsumsi optimal dalam 2-3 hari.";
    return "Simpan di suhu ruang untuk pematangan penuh, atau masuk kulkas untuk memperlambat.";
  }
  if (ripenessKey === "ripe") {
    if (fruit.includes("pisang"))
      return "Segera konsumsi atau simpan di chiller (4-8 C) untuk memperpanjang kesegaran 2-3 hari.";
    if (fruit.includes("mangga"))
      return "Simpan di kulkas (4-8 C) dalam wadah berlubang dan konsumsi dalam 3-5 hari.";
    if (fruit.includes("tomat"))
      return "Simpan di laci sayur kulkas; keluarkan 30 menit ke suhu ruang sebelum disajikan.";
    return "Segera konsumsi atau simpan di lemari pendingin (4-8 C) agar mutu tidak cepat turun.";
  }
  return "Periksa ulang dengan pencahayaan merata dan fokus jelas untuk saran penyimpanan akurat.";
}

function toPercent(val: number | null | undefined): number | null {
  if (typeof val !== "number" || Number.isNaN(val)) return null;
  const pct = val <= 1 ? val * 100 : val;
  return Math.max(0, Math.min(100, Math.round(pct)));
}

function overlap(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  const calcArea = (r: [number, number, number, number]) =>
    Math.max(0, r[2] - r[0]) * Math.max(0, r[3] - r[1]);
  const inner: [number, number, number, number] = [
    Math.max(a[0], b[0]),
    Math.max(a[1], b[1]),
    Math.min(a[2], b[2]),
    Math.min(a[3], b[3]),
  ];
  const both = calcArea(inner);
  return both / Math.max(1, calcArea(a) + calcArea(b) - both);
}

const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export default function PeriksaBuahApp() {
  const [wheelIndex, setWheelIndex] = useState<number>(1);
  const [activeSection, setActiveSection] = useState<SectionId>("beranda");
  const [activeMode, setActiveMode] = useState<InputMode>("upload");
  const [statusMessage, setStatusMessage] = useState<string>(
    "Pilih foto atau aktifkan kamera laptop."
  );
  const [statusTone, setStatusTone] = useState<StatusTone>("idle");
  const [isDropActive, setIsDropActive] = useState<boolean>(false);
  const [isCameraActive, setIsCameraActive] = useState<boolean>(false);
  const [isCameraPending, setIsCameraPending] = useState<boolean>(false);
  const [previewSrc, setPreviewSrc] = useState<string | null>(null);
  const [results, setResults] = useState<DetectionItem[]>([]);
  const [showResults, setShowResults] = useState<boolean>(false);

  const stackRef = useRef<HTMLElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const tabUploadRef = useRef<HTMLButtonElement | null>(null);
  const tabCameraRef = useRef<HTMLButtonElement | null>(null);

  const versionRef = useRef<number>(0);
  const streamRef = useRef<MediaStream | null>(null);
  const pendingRef = useRef<boolean>(false);
  const historyRef = useRef<DetectionItem[][]>([]);
  const previousSizeRef = useRef<string>("");

  const centerKey = WHEEL_ORDER[wheelIndex];
  const leftKey =
    WHEEL_ORDER[(wheelIndex - 1 + WHEEL_ORDER.length) % WHEEL_ORDER.length];
  const rightKey = WHEEL_ORDER[(wheelIndex + 1) % WHEEL_ORDER.length];
  const activeFruit = FRUIT_DATA[centerKey];

  const getWheelPos = (key: FruitKey): WheelPos => {
    if (key === centerKey) return "center";
    if (key === leftKey) return "left";
    return "right";
  };

  const setStatus = useCallback((msg: string, tone: StatusTone = "idle") => {
    setStatusMessage(msg);
    setStatusTone(tone);
  }, []);

  const clearOverlay = useCallback(() => {
    const c = overlayRef.current;
    if (c && c.width && c.height) {
      c.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    }
  }, []);

  const resetDetector = useCallback(() => {
    historyRef.current = [];
    previousSizeRef.current = "";
    clearOverlay();
    setShowResults(false);
    setPreviewSrc(null);
    setResults([]);
  }, [clearOverlay]);

  const stopCamera = useCallback(() => {
    versionRef.current += 1;
    pendingRef.current = false;
    setIsCameraPending(false);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
    }
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsCameraActive(false);
    resetDetector();
  }, [resetDetector]);

  useEffect(() => {
    const targets = document.querySelectorAll<HTMLElement>("[data-aos]");
    if (!targets.length) return;

    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    if (reduced || !("IntersectionObserver" in window)) {
      targets.forEach((t) => t.classList.add("aos-in"));
      return;
    }

    document.documentElement.classList.add("aos-ready");
    const observer = new IntersectionObserver(
      (entries, obs) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("aos-in");
            obs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: "0px 0px -32px 0px" }
    );

    targets.forEach((t) => observer.observe(t));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const container = stackRef.current;
    if (!container) return;

    gsap.registerPlugin(ScrollTrigger);
    const panels = Array.from(
      container.querySelectorAll<HTMLElement>(".stack-panel")
    );
    if (!panels.length) return;

    const mm = gsap.matchMedia();

    mm.add(
      "(min-width: 981px) and (prefers-reduced-motion: no-preference)",
      () => {
        panels.forEach((panel, index) => {
          const id = panel.id as SectionId;
          ScrollTrigger.create({
            trigger: panel,
            start: "top center",
            end: "bottom center",
            onEnter: () => setActiveSection(id),
            onEnterBack: () => setActiveSection(id),
          });

          if (index < panels.length - 1) {
            ScrollTrigger.create({
              trigger: panel,
              start: "top top",
              end: () => `+=${Math.max(panel.offsetHeight, window.innerHeight)}`,
              pin: true,
              pinSpacing: false,
              anticipatePin: 1,
              invalidateOnRefresh: true,
            });

            const nextPanel = panels[index + 1];
            const inner = panel.querySelector<HTMLElement>(".stack-panel-inner");
            if (nextPanel && inner) {
              gsap.fromTo(
                inner,
                { scale: 1, opacity: 1, y: 0 },
                {
                  scale: 0.93,
                  opacity: 0.42,
                  y: -28,
                  ease: "none",
                  scrollTrigger: {
                    trigger: nextPanel,
                    start: "top bottom",
                    end: "top top",
                    scrub: true,
                    invalidateOnRefresh: true,
                  },
                }
              );
            }
          }
        });
      }
    );

    mm.add(
      "(max-width: 980px), (prefers-reduced-motion: reduce)",
      () => {
        panels.forEach((panel) => {
          const id = panel.id as SectionId;
          ScrollTrigger.create({
            trigger: panel,
            start: "top center",
            end: "bottom center",
            onEnter: () => setActiveSection(id),
            onEnterBack: () => setActiveSection(id),
          });
        });
      }
    );

    return () => {
      mm.revert();
    };
  }, []);

  useEffect(() => {
    const handlePageHide = () => stopCamera();
    window.addEventListener("pagehide", handlePageHide);
    return () => {
      window.removeEventListener("pagehide", handlePageHide);
      stopCamera();
    };
  }, [stopCamera]);

  const stabilize = useCallback((current: DetectionItem[]): DetectionItem[] => {
    historyRef.current.push(current);
    if (historyRef.current.length > 3) historyRef.current.shift();
    if (historyRef.current.length === 1) return current;

    return current.flatMap((obj) => {
      const votes: Record<string, number> = {};
      let hits = 0;
      for (const pastFrame of historyRef.current) {
        let bestMatch: DetectionItem | null = null;
        let bestIoU = 0.25;
        for (const prev of pastFrame) {
          if (prev.jenis !== obj.jenis) continue;
          const score = overlap(obj.xyxy, prev.xyxy);
          if (score >= bestIoU) {
            bestIoU = score;
            bestMatch = prev;
          }
        }
        if (bestMatch) {
          hits += 1;
          if (bestMatch.kematangan_tampil) {
            votes[bestMatch.kematangan_tampil] =
              (votes[bestMatch.kematangan_tampil] || 0) + 1;
          }
        }
      }
      const strong = (obj.skor_yolo || 0) >= 0.28 || (obj.pendamping || 0) >= 0.4;
      if (hits < 2 && !strong) return [];
      let bestStage = obj.kematangan_tampil;
      let bestCount = 0;
      for (const [stage, count] of Object.entries(votes)) {
        if (count > bestCount) {
          bestCount = count;
          bestStage = stage;
        }
      }
      return [{ ...obj, kematangan_tampil: bestStage }];
    });
  }, []);

  const drawOverlay = useCallback(
    (w: number, h: number, rows: DetectionItem[]) => {
      const c = overlayRef.current;
      if (!c) return;
      if (c.width !== w || c.height !== h) {
        c.width = w;
        c.height = h;
      }
      const ctx = c.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);
      const font = Math.max(14, Math.round(w / 45));
      ctx.font = `700 ${font}px "Plus Jakarta Sans", system-ui, sans-serif`;
      ctx.lineWidth = Math.max(2, font / 5);
      for (const o of rows) {
        const [x, y, x2, y2] = o.xyxy;
        const meta = getRipenessMeta(o.kematangan_tampil);
        const label = `${o.jenis} · ${o.kematangan_tampil || "kematangan belum pasti"}`;
        ctx.strokeStyle = meta.strokeColor;
        ctx.fillStyle = meta.strokeColor;
        ctx.strokeRect(x, y, x2 - x, y2 - y);
        const tw = ctx.measureText(label).width + 12;
        const left = Math.max(0, Math.min(x, w - tw));
        const top = Math.max(0, y - font - 8);
        ctx.fillRect(left, top, tw, font + 8);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, left + 6, top + font + 1);
      }
    },
    []
  );

  const predict = useCallback(
    async (
      file: Blob,
      token: number,
      snapSize: { w: number; h: number } | null = null
    ) => {
      const data = new FormData();
      const filename =
        "name" in file &&
        typeof (file as File).name === "string" &&
        (file as File).name
          ? (file as File).name
          : "kamera.jpg";
      data.append("foto", file, filename);
      data.append("mode", snapSize ? "kamera" : "unggah");

      const res = await fetch("/api/prediksi", { method: "POST", body: data });
      if (token !== versionRef.current) return;
      if (!res.ok) {
        const b = (await res.json().catch(() => ({}))) as PredictionResponse;
        throw new Error(b.error || "Pemeriksaan gagal.");
      }

      const r = (await res.json()) as PredictionResponse;
      if (token !== versionRef.current) return;
      const objek = Array.isArray(r.objek) ? r.objek : [];

      if (snapSize) {
        const size = `${snapSize.w}x${snapSize.h}`;
        if (size !== previousSizeRef.current) historyRef.current = [];
        const rows = stabilize(objek);
        previousSizeRef.current = size;
        drawOverlay(snapSize.w, snapSize.h, rows);
        setResults(rows);
        setShowResults(rows.length > 0);
        setStatus(
          rows.length
            ? `${rows.length} buah terkonfirmasi di kamera.`
            : r.pesan || "Belum ada buah yang terkonfirmasi."
        );
      } else {
        if (r.gambar) {
          setPreviewSrc(`data:image/jpeg;base64,${r.gambar}`);
        }
        setResults(objek);
        setShowResults(true);
        setStatus(r.pesan || "Pemeriksaan selesai.");
      }
    },
    [drawOverlay, setStatus, stabilize]
  );

  const switchMode = useCallback(
    (mode: InputMode) => {
      if (activeMode === mode) return;
      setActiveMode(mode);
      if (mode === "upload") {
        if (streamRef.current || pendingRef.current) {
          stopCamera();
          setStatus("Kamera dihentikan. Silakan unggah foto buah.");
        }
      } else if (previewSrc) {
        resetDetector();
        setStatus("Mode kamera aktif. Tekan Mulai kamera untuk memindai.");
      }
    },
    [activeMode, previewSrc, resetDetector, setStatus, stopCamera]
  );

  const processUploadFile = useCallback(
    async (f: File) => {
      setActiveMode("upload");
      stopCamera();
      const token = versionRef.current;
      setStatus("Memeriksa foto...", "loading");
      try {
        await predict(f, token);
      } catch (err) {
        if (token === versionRef.current) {
          setStatus(
            err instanceof Error ? err.message : "Pemeriksaan gagal.",
            "error"
          );
        }
      }
    },
    [predict, setStatus, stopCamera]
  );

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    await processUploadFile(f);
    e.target.value = "";
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDropActive(false);
    const f = e.dataTransfer?.files?.[0];
    if (!f) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(f.type)) {
      setStatus(
        "Format file tidak didukung. Gunakan JPG, PNG, atau WEBP.",
        "error"
      );
      return;
    }
    await processUploadFile(f);
  };

  const handleCameraToggle = async () => {
    setActiveMode("camera");
    if (streamRef.current || pendingRef.current) {
      stopCamera();
      setStatus("Kamera dihentikan.");
      return;
    }
    stopCamera();
    const token = versionRef.current;
    pendingRef.current = true;
    setIsCameraPending(true);

    try {
      setStatus("Izinkan akses kamera di browser.", "loading");
      const media = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, facingMode: "environment" },
        audio: false,
      });
      if (token !== versionRef.current) {
        media.getTracks().forEach((t) => t.stop());
        return;
      }

      streamRef.current = media;
      setIsCameraActive(true);
      const v = videoRef.current;
      if (v) {
        v.srcObject = media;
        await v.play();
      }
      if (token !== versionRef.current) return;

      media.getVideoTracks().forEach((t) =>
        t.addEventListener("ended", () => {
          if (token === versionRef.current) {
            stopCamera();
            setStatus("Kamera terputus.", "error");
          }
        })
      );

      pendingRef.current = false;
      setIsCameraPending(false);
      setStatus("Memeriksa gambar kamera...", "loading");

      const snapshot = document.createElement("canvas");
      while (streamRef.current && token === versionRef.current) {
        const video = videoRef.current;
        if (video && video.readyState >= 2 && video.videoWidth) {
          snapshot.width = video.videoWidth;
          snapshot.height = video.videoHeight;
          snapshot.getContext("2d")?.drawImage(video, 0, 0);
          const blob = await new Promise<Blob | null>((resolve) =>
            snapshot.toBlob(resolve, "image/jpeg", 0.8)
          );
          if (blob && token === versionRef.current) {
            await predict(blob, token, {
              w: snapshot.width,
              h: snapshot.height,
            });
          }
        }
        await pause(350);
      }
    } catch (err) {
      if (token === versionRef.current) {
        stopCamera();
        const msg = err instanceof Error ? err.message : "Akses ditolak.";
        setStatus(`Kamera berhenti. ${msg}`, "error");
      }
    } finally {
      if (token === versionRef.current) {
        pendingRef.current = false;
        setIsCameraPending(false);
      }
    }
  };

  const handleTabKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>,
    current: InputMode
  ) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const next: InputMode = current === "upload" ? "camera" : "upload";
      switchMode(next);
      (next === "upload" ? tabUploadRef : tabCameraRef).current?.focus();
    }
  };

  const hasVisual = isCameraActive || Boolean(previewSrc);
  const totalCount = results.length;
  const confirmedCount = results.filter(
    (o) => getRipenessMeta(o.kematangan_tampil).key !== "uncertain"
  ).length;
  const uncertainCount = totalCount - confirmedCount;

  const cameraBtnLabel = isCameraPending
    ? "Batalkan kamera"
    : isCameraActive
      ? "Hentikan kamera"
      : "Mulai kamera";

  return (
    <>
      <a href="#detektor" className="skip-link">
        Langsung ke Detektor Buah
      </a>

      <nav className="page-rail" aria-label="Pindah laman bagian">
        {PAGE_SECTIONS.map((sec) => (
          <a
            key={sec.id}
            href={`#${sec.id}`}
            className="page-rail-dot"
            aria-label={`Ke bagian ${sec.label}`}
            title={sec.label}
            aria-current={activeSection === sec.id ? "location" : undefined}
          >
            {sec.num}
          </a>
        ))}
      </nav>

      <div className="page-sheet">
        <header className="site-header">
          <nav className="wrap nav-bar" aria-label="Navigasi utama">
            <ul className="nav-links">
              <li>
                <a
                  className="nav-link"
                  href="#sorotan"
                  aria-current={
                    activeSection === "sorotan" ? "location" : undefined
                  }
                >
                  Sorotan
                </a>
              </li>
              <li>
                <a
                  className="nav-link"
                  href="#komoditas"
                  aria-current={
                    activeSection === "komoditas" ? "location" : undefined
                  }
                >
                  3 Buah
                </a>
              </li>
              <li>
                <a
                  className="nav-link"
                  href="#detektor"
                  aria-current={
                    activeSection === "detektor" ? "location" : undefined
                  }
                >
                  Detektor
                </a>
              </li>
            </ul>

            <a href="#beranda" className="brand-center">
              <svg
                className="brand-mark"
                viewBox="0 0 40 28"
                fill="currentColor"
                aria-hidden="true"
              >
                <ellipse cx="20" cy="11" rx="3.2" ry="9" />
                <ellipse
                  cx="13"
                  cy="14"
                  rx="3"
                  ry="8.5"
                  transform="rotate(-34 13 14)"
                />
                <ellipse
                  cx="27"
                  cy="14"
                  rx="3"
                  ry="8.5"
                  transform="rotate(34 27 14)"
                />
                <ellipse
                  cx="8"
                  cy="19"
                  rx="2.6"
                  ry="7.2"
                  transform="rotate(-68 8 19)"
                />
                <ellipse
                  cx="32"
                  cy="19"
                  rx="2.6"
                  ry="7.2"
                  transform="rotate(68 32 19)"
                />
              </svg>
              <span className="brand-wordmark">Periksa Buah</span>
            </a>

            <div className="nav-right">
              <a href="#detektor" className="nav-cta">
                Mulai Periksa
              </a>
            </div>
          </nav>
        </header>

        <main ref={stackRef} className="stack-container">
          <section
            id="beranda"
            className="wheel-hero stack-panel stack-panel--1"
          >
            <h1 className="sr-only">
              Periksa Buah: Deteksi Kematangan Mangga, Pisang, dan Tomat
            </h1>

            <div className="wheel-stage stack-panel-inner enter-1">
              <svg
                className="wheel-arc-svg"
                viewBox="0 0 860 510"
                aria-hidden="true"
              >
                <defs>
                  <path id="fruitArc" d="M 75,510 A 355,355 0 0,1 785,510" />
                </defs>
                <text className="wheel-arc-text">
                  <textPath
                    href="#fruitArc"
                    startOffset="50%"
                    textAnchor="middle"
                  >
                    SEGAR ALAMI · MANGGA · PISANG · TOMAT ·
                  </textPath>
                </text>
              </svg>

              {WHEEL_ORDER.map((key) => {
                const info = FRUIT_DATA[key];
                return (
                  <button
                    key={key}
                    type="button"
                    className="wheel-fruit-btn"
                    data-fruit={key}
                    data-pos={getWheelPos(key)}
                    aria-label={`Pilih ${info.name} di roda buah`}
                    onClick={() => setWheelIndex(WHEEL_ORDER.indexOf(key))}
                  >
                    <img
                      src={info.image}
                      width={info.width}
                      height={info.height}
                      fetchPriority="high"
                      alt={info.alt}
                    />
                  </button>
                );
              })}

              <div className="burgundy-dome enter-2">
                <div className="dome-inner-ring" aria-hidden="true" />
                <div className="dome-content">
                  <p id="dome-name" className="dome-fruit-name">
                    {activeFruit.name}
                  </p>
                  <p id="dome-desc" className="dome-fruit-desc">
                    {activeFruit.dome}
                  </p>
                  <div className="dome-actions">
                    <button
                      id="wheel-prev"
                      type="button"
                      className="wheel-nav-btn"
                      aria-label="Buah sebelumnya"
                      onClick={() =>
                        setWheelIndex(
                          (prev) =>
                            (prev - 1 + WHEEL_ORDER.length) % WHEEL_ORDER.length
                        )
                      }
                    >
                      &#8592;
                    </button>
                    <a href="#detektor" className="dome-cta">
                      Periksa Buah
                    </a>
                    <button
                      id="wheel-next"
                      type="button"
                      className="wheel-nav-btn"
                      aria-label="Buah berikutnya"
                      onClick={() =>
                        setWheelIndex((prev) => (prev + 1) % WHEEL_ORDER.length)
                      }
                    >
                      &#8594;
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </section>

          <section
            id="sorotan"
            className="spotlight-section stack-panel stack-panel--2"
          >
            <div className="wrap stack-panel-inner">
              <div className="spotlight-grid" data-aos="fade-up">
                <div className="side-caption side-caption--left">
                  Sortasi
                  <br />
                  Visual
                </div>
                <div>
                  <h2 id="spot-title" className="spotlight-title">
                    {activeFruit.titleLines[0]}
                    <br />
                    {activeFruit.titleLines[1]}
                  </h2>
                </div>
                <div className="side-caption side-caption--right">
                  Panen Segar
                  <br />
                  Terukur
                </div>
              </div>

              <p
                id="spot-copy"
                className="spotlight-copy"
                data-aos="fade-up"
                style={{ "--aos-delay": "80ms" } as React.CSSProperties}
              >
                {activeFruit.copy}
              </p>

              <div
                className="spotlight-pills"
                role="group"
                aria-label="Pilih buah untuk melihat detail"
                data-aos="fade-up"
                style={{ "--aos-delay": "140ms" } as React.CSSProperties}
              >
                {(["mangga", "pisang", "tomat"] as FruitKey[]).map((key) => (
                  <button
                    key={key}
                    type="button"
                    className="fruit-pill-btn"
                    data-select={key}
                    aria-pressed={centerKey === key}
                    onClick={() => setWheelIndex(WHEEL_ORDER.indexOf(key))}
                  >
                    {FRUIT_DATA[key].name}
                  </button>
                ))}
              </div>

              <div
                className="spotlight-meta"
                data-aos="fade-up"
                style={{ "--aos-delay": "200ms" } as React.CSSProperties}
              >
                <div>
                  <p className="meta-kicker">Ciri Kematangan</p>
                  <p id="spot-cues" className="meta-text">
                    {activeFruit.cues}
                  </p>
                </div>
                <div>
                  <p className="meta-kicker">Saran Simpan</p>
                  <p id="spot-storage" className="meta-text">
                    {activeFruit.storage}
                  </p>
                </div>
              </div>
            </div>
          </section>

          <section
            id="komoditas"
            className="trio-section stack-panel stack-panel--3"
            aria-label="Tiga buah yang didukung"
          >
            <div className="wrap stack-panel-inner">
              <div className="trio-grid">
                {(
                  [
                    { key: "mangga" as FruitKey, variant: "mango", delay: "0ms" },
                    { key: "pisang" as FruitKey, variant: "banana", delay: "100ms" },
                    { key: "tomat" as FruitKey, variant: "tomato", delay: "200ms" },
                  ] as const
                ).map((card) => {
                  const info = FRUIT_DATA[card.key];
                  return (
                    <article
                      key={card.key}
                      className={`color-card color-card--${card.variant}`}
                      data-aos="zoom-in"
                      style={{ "--aos-delay": card.delay } as React.CSSProperties}
                    >
                      <div className="color-card-media">
                        <img
                          src={info.image}
                          width={info.width}
                          height={info.height}
                          loading="lazy"
                          alt={info.alt}
                        />
                      </div>
                      <div className="color-card-foot">
                        <div>
                          <h3 className="color-card-title">{info.name}</h3>
                          <p className="color-card-sub">
                            Mentah · Setengah Matang · Matang
                          </p>
                        </div>
                        <a href="#detektor" className="color-card-link">
                          Periksa
                        </a>
                      </div>
                    </article>
                  );
                })}
              </div>
            </div>
          </section>

          <section
            id="detektor"
            className="detector-section stack-panel stack-panel--4"
            aria-label="Alat deteksi kematangan buah"
          >
            <div className="wrap stack-panel-inner">
              <div className="detector-head" data-aos="fade-up">
                <div>
                  <h2 className="section-h2">Periksa Buah Sekarang</h2>
                  <p className="section-desc">
                    Unggah foto dari perangkat atau nyalakan kamera langsung
                    untuk melihat status kematangan dan saran penyimpanan.
                  </p>
                </div>

                <div className="system-readout" aria-live="polite">
                  <span
                    id="sys-dot"
                    className={`status-dot${isCameraActive ? " is-live" : ""}`}
                    aria-hidden="true"
                  />
                  <span id="sys-badge-text">
                    {isCameraActive ? "Kamera aktif · Memindai" : "Siap sortasi"}
                  </span>
                </div>
              </div>

              <div className="workbench">
                <div
                  className="stage-column"
                  data-aos="fade-right"
                  style={{ "--aos-delay": "80ms" } as React.CSSProperties}
                >
                  <div className="card-surface controls-box">
                    <div className="controls-head">
                      <div>
                        <h3 className="panel-title">Sumber Gambar</h3>
                        <p className="panel-sub">
                          Pilih unggah foto atau pindai langsung dengan kamera.
                        </p>
                      </div>

                      <div
                        role="tablist"
                        aria-label="Mode input gambar"
                        className="mode-tabs"
                      >
                        <button
                          ref={tabUploadRef}
                          id="tab-upload"
                          type="button"
                          role="tab"
                          aria-selected={activeMode === "upload"}
                          aria-controls="panel-upload"
                          className="mode-tab"
                          onClick={() => switchMode("upload")}
                          onKeyDown={(e) => handleTabKeyDown(e, "upload")}
                        >
                          <svg
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            aria-hidden="true"
                          >
                            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                            <polyline points="17 8 12 3 7 8" />
                            <line x1="12" y1="3" x2="12" y2="15" />
                          </svg>
                          Unggah Foto
                        </button>
                        <button
                          ref={tabCameraRef}
                          id="tab-camera"
                          type="button"
                          role="tab"
                          aria-selected={activeMode === "camera"}
                          aria-controls="panel-camera"
                          className="mode-tab"
                          onClick={() => switchMode("camera")}
                          onKeyDown={(e) => handleTabKeyDown(e, "camera")}
                        >
                          <svg
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            aria-hidden="true"
                          >
                            <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                            <circle cx="12" cy="13" r="4" />
                          </svg>
                          Kamera Langsung
                        </button>
                      </div>
                    </div>

                    <div
                      id="panel-upload"
                      role="tabpanel"
                      aria-labelledby="tab-upload"
                      className="input-panel"
                      hidden={activeMode !== "upload"}
                    >
                      <div
                        id="dropzone"
                        className={`dropzone${isDropActive ? " drop-active" : ""}`}
                        onDragEnter={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          setIsDropActive(true);
                        }}
                        onDragOver={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          setIsDropActive(true);
                        }}
                        onDragLeave={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          setIsDropActive(false);
                        }}
                        onDrop={handleDrop}
                      >
                        <div className="dropzone-info">
                          <div className="dropzone-badge" aria-hidden="true">
                            <svg
                              width="21"
                              height="21"
                              viewBox="0 0 24 24"
                              fill="none"
                              stroke="currentColor"
                              strokeWidth="1.9"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            >
                              <rect x="3" y="3" width="18" height="18" rx="2" />
                              <circle cx="8.5" cy="8.5" r="1.5" />
                              <polyline points="21 15 16 10 5 21" />
                            </svg>
                          </div>
                          <div>
                            <p className="dropzone-title">
                              Seret dan lepas foto buah di sini
                            </p>
                            <p className="dropzone-sub">
                              Format JPG, PNG, atau WEBP dengan pencahayaan jelas.
                            </p>
                          </div>
                        </div>

                        <label className="btn-primary file-trigger" htmlFor="file">
                          <span>Pilih File Foto</span>
                          <input
                            id="file"
                            type="file"
                            accept="image/jpeg,image/png,image/webp"
                            className="sr-only"
                            onChange={handleFileChange}
                          />
                        </label>
                      </div>
                    </div>

                    <div
                      id="panel-camera"
                      role="tabpanel"
                      aria-labelledby="tab-camera"
                      className="input-panel"
                      hidden={activeMode !== "camera"}
                    >
                      <div className="camera-panel">
                        <div className="camera-info">
                          <h4 className="camera-title">
                            Pemindaian Kamera Langsung
                          </h4>
                          <p className="camera-desc">
                            Arahkan kamera ke mangga, pisang, atau tomat dengan
                            posisi stabil agar kotak deteksi akurat.
                          </p>
                        </div>
                        <button
                          id="cam"
                          type="button"
                          className={`btn-primary${
                            isCameraActive || isCameraPending ? " is-stop" : ""
                          }`}
                          onClick={handleCameraToggle}
                        >
                          {cameraBtnLabel}
                        </button>
                      </div>
                    </div>

                    <div
                      id="status-bar"
                      className={`status-bar${
                        statusTone === "loading"
                          ? " is-loading"
                          : statusTone === "error"
                            ? " is-error"
                            : ""
                      }`}
                    >
                      <svg
                        id="status-icon"
                        className="status-icon"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <circle cx="12" cy="12" r="10" />
                        <line x1="12" y1="16" x2="12" y2="12" />
                        <line x1="12" y1="8" x2="12.01" y2="8" />
                      </svg>
                      <p
                        id="status"
                        role="status"
                        aria-live="polite"
                        className="status-text"
                      >
                        {statusMessage}
                      </p>
                    </div>
                  </div>

                  <div className="card-surface viewport-card">
                    <div className="viewport-frame">
                      <div
                        id="visual-placeholder"
                        className="viewport-placeholder"
                        hidden={hasVisual}
                      >
                        <div className="viewport-reticle" aria-hidden="true">
                          <svg
                            width="24"
                            height="24"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="1.8"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                          >
                            <path d="M3 7V5a2 2 0 0 1 2-2h2" />
                            <path d="M17 3h2a2 2 0 0 1 2 2v2" />
                            <path d="M21 17v2a2 2 0 0 1-2 2h-2" />
                            <path d="M7 21H5a2 2 0 0 1-2-2v-2" />
                            <circle cx="12" cy="12" r="3" />
                          </svg>
                        </div>
                        <p className="viewport-placeholder-title">
                          Pratinjau Visual Siap
                        </p>
                        <p className="viewport-placeholder-desc">
                          Hasil deteksi foto atau kamera langsung dengan kotak
                          pembatas dan label kematangan akan muncul di sini.
                        </p>
                      </div>

                      <div id="stage" className="stage" hidden={!isCameraActive}>
                        <video
                          ref={videoRef}
                          id="video"
                          width={640}
                          height={480}
                          autoPlay
                          playsInline
                          muted
                        />
                        <canvas ref={overlayRef} id="overlay" />
                      </div>

                      {previewSrc && (
                        <img
                          id="pic"
                          src={previewSrc}
                          width={880}
                          height={520}
                          alt="Hasil pemeriksaan foto buah dengan kotak deteksi"
                        />
                      )}
                    </div>

                    <div
                      className="viewport-legend"
                      aria-label="Legenda warna tingkat kematangan"
                    >
                      <span className="legend-heading">Kode Kematangan</span>
                      <div className="legend-list">
                        <span className="legend-chip">
                          <span
                            className="legend-swatch swatch-unripe"
                            aria-hidden="true"
                          />
                          Mentah
                        </span>
                        <span className="legend-chip">
                          <span
                            className="legend-swatch swatch-half"
                            aria-hidden="true"
                          />
                          Setengah Matang
                        </span>
                        <span className="legend-chip">
                          <span
                            className="legend-swatch swatch-ripe"
                            aria-hidden="true"
                          />
                          Matang
                        </span>
                        <span className="legend-chip">
                          <span
                            className="legend-swatch swatch-uncertain"
                            aria-hidden="true"
                          />
                          Belum Pasti
                        </span>
                      </div>
                    </div>
                  </div>
                </div>

                <div
                  className="card-surface ledger-card"
                  data-aos="fade-left"
                  style={{ "--aos-delay": "140ms" } as React.CSSProperties}
                >
                  <div className="ledger-top">
                    <h3 className="panel-title">Hasil Inspeksi</h3>

                    <div
                      className="ledger-metrics"
                      aria-label="Ringkasan jumlah buah"
                    >
                      <div className="metric-cell">
                        <p className="metric-label">Terdeteksi</p>
                        <p id="stat-total" className="metric-value">
                          {totalCount}
                        </p>
                      </div>
                      <div className="metric-cell">
                        <p className="metric-label">Terkonfirmasi</p>
                        <p id="stat-confirmed" className="metric-value">
                          {confirmedCount}
                        </p>
                      </div>
                      <div className="metric-cell">
                        <p className="metric-label">Belum Pasti</p>
                        <p id="stat-uncertain" className="metric-value">
                          {uncertainCount}
                        </p>
                      </div>
                    </div>
                  </div>

                  <div className="ledger-body">
                    <div
                      id="empty-result"
                      className="empty-state"
                      hidden={showResults}
                    >
                      <p className="empty-title">Belum ada buah diperiksa</p>
                      <p className="empty-desc">
                        Jenis buah, skor keyakinan, dan saran penyimpanan akan
                        tampil otomatis setelah kamu mengunggah foto atau
                        menyalakan kamera.
                      </p>
                      <ol className="empty-steps">
                        <li>
                          Pilih tab Unggah Foto atau Kamera Langsung di panel
                          kiri.
                        </li>
                        <li>
                          Pastikan buah terlihat jelas dengan pencahayaan merata.
                        </li>
                      </ol>
                    </div>

                    <div id="result" hidden={!showResults}>
                      <ul id="list" className="result-list">
                        {results.map((o, i) => {
                          const meta = getRipenessMeta(o.kematangan_tampil);
                          const advice = getStorageAdvice(o.jenis, meta.key);
                          const fruitKey = (o.jenis || "").toLowerCase();
                          const thumbSrc = FRUIT_THUMBS[fruitKey];
                          const mobilenetPct = toPercent(o.skor_mobilenet);
                          const jenisPct = toPercent(o.skor_jenis);
                          const fallbackPct = toPercent(
                            o.skor_yolo ?? o.pendamping
                          );

                          return (
                            <li
                              key={`${o.jenis}-${i}-${o.xyxy.join("-")}`}
                              className="result-card"
                            >
                              <div className="result-top">
                                <div className="result-ident">
                                  <span className="result-index">
                                    {String(i + 1).padStart(2, "0")}
                                  </span>
                                  {thumbSrc && (
                                    <img
                                      className="result-thumb"
                                      src={thumbSrc}
                                      alt=""
                                      width={28}
                                      height={28}
                                    />
                                  )}
                                  <span className="result-name">
                                    {o.jenis || "Buah"}
                                  </span>
                                </div>
                                <span
                                  className={`ripeness-tag ${meta.tagClass}`}
                                >
                                  <span
                                    className={`ripeness-dot ${meta.dotClass}`}
                                    aria-hidden="true"
                                  />
                                  <span>{meta.label}</span>
                                </span>
                              </div>

                              {mobilenetPct !== null && (
                                <ConfidenceRow
                                  label="Keyakinan Kematangan (MobileNet)"
                                  pct={mobilenetPct}
                                  barClass={meta.barClass}
                                />
                              )}
                              {jenisPct !== null && (
                                <ConfidenceRow
                                  label="Keyakinan Jenis Buah"
                                  pct={jenisPct}
                                  barClass="bar-species"
                                />
                              )}
                              {mobilenetPct === null && jenisPct === null && (
                                <ConfidenceRow
                                  label="Keyakinan Deteksi"
                                  pct={fallbackPct}
                                  barClass={meta.barClass}
                                />
                              )}

                              <div className="advice-box">
                                <span className="advice-label">
                                  Saran penyimpanan:{" "}
                                </span>
                                <span>{advice}</span>
                              </div>
                            </li>
                          );
                        })}
                      </ul>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </section>
        </main>

        <footer className="site-footer">
          <div className="wrap">
            <p className="footer-monument" data-aos="fade-up">
              PERIKSA BUAH
              <em>Mangga, Pisang &amp; Tomat</em>
            </p>

            <div className="footer-bottom">
              <p style={{ margin: 0 }}>
                Inspeksi visual tingkat kematangan buah: Mentah, Setengah
                Matang, Matang, Belum Pasti.
              </p>
              <ul className="footer-nav" aria-label="Tautan bawah">
                <li>
                  <a href="#beranda">Beranda</a>
                </li>
                <li>
                  <a href="#sorotan">Sorotan</a>
                </li>
                <li>
                  <a href="#komoditas">3 Buah</a>
                </li>
                <li>
                  <a href="#detektor">Detektor</a>
                </li>
              </ul>
            </div>
          </div>
        </footer>
      </div>
    </>
  );
}

function ConfidenceRow({
  label,
  pct,
  barClass,
}: {
  label: string;
  pct: number | null;
  barClass: string;
}) {
  return (
    <div className="conf-row">
      <div className="conf-head">
        <span className="conf-label">{label}</span>
        <span className="conf-val">{pct !== null ? `${pct}%` : "-"}</span>
      </div>
      <div className="conf-track">
        <div
          className={`conf-fill ${barClass}`}
          style={{ width: `${pct !== null ? pct : 0}%` }}
        />
      </div>
    </div>
  );
}
