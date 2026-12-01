import { YOLO, annotate } from "@ultralytics/yolo";

const CONFIG = Object.freeze({
  defaultModelPath: "models/parking_yolo.onnx",
  defaultConfidence: 0.35,
  // Kelas yang dihitung sebagai mobil terparkir. Kelas lain (mis. "empty") diabaikan.
  vehiclePattern: /car|truck|bus|van|vehicle|occupied|mobil/i,
  annotation: { lineWidth: 3, font: "600 14px Inter, sans-serif", labels: true, keypoints: false },
});

const $ = (selector) => document.querySelector(selector);
const el = {
  video: $("#webcam"), image: $("#image-preview"), canvas: $("#overlay"), stage: $("#preview-stage"),
  emptyState: $("#empty-state"), statusIndicator: $("#status-indicator"), statusText: $("#status-text"),
  modelBadge: $("#model-badge"), deviceBadge: $("#device-badge"),
  liveTag: $("#live-tag"), liveTagText: $("#live-tag-text"), hint: $("#preview-hint-text"),
  modelPath: $("#model-path"), modelFile: $("#model-file"), modelFileName: $("#model-file-name"),
  loadModel: $("#load-model"), startCamera: $("#start-camera"), stopCamera: $("#stop-camera"),
  cameraSelect: $("#camera-select"), chooseImage: $("#choose-image"), imageFile: $("#image-file"),
  clearPreview: $("#clear-preview"), fullscreen: $("#fullscreen-btn"),
  threshold: $("#threshold"), thresholdValue: $("#threshold-value"), capacity: $("#capacity"),
  mDetections: $("#metric-detections"), sTotal: $("#stat-total"), sFilled: $("#stat-filled"), sFree: $("#stat-free"), sPercent: $("#stat-percent"), stageBadge: $("#stage-badge"), resultStatus: $("#result-status"), mInference: $("#metric-inference"), mFps: $("#metric-fps"),
  occFill: $("#occupancy-fill"),
  badge: $("#detection-badge"), list: $("#detection-list"),
};

const state = { model: null, stream: null, running: false, session: 0, frame: 0, imageUrl: null, source: null, lastFrameAt: 0, fps: 0, loading: false };

/* ---------- UI helpers ---------- */

function setStatus(message, type = "idle") {
  el.statusText.textContent = message;
  el.statusIndicator.className = "status-indicator";
  if (type === "ready" || type === "running") el.statusIndicator.classList.add("is-ready");
  if (type === "loading") el.statusIndicator.classList.add("is-loading");
  if (type === "error") el.statusIndicator.classList.add("is-error");
}

function setLive(label, live = false) {
  el.liveTagText.textContent = label;
  el.liveTag.classList.toggle("is-live", live);
}

function showSource(type) {
  state.source = type;
  el.video.classList.toggle("is-visible", type === "camera");
  el.image.classList.toggle("is-visible", type === "image");
  el.canvas.classList.toggle("is-visible", type !== null);
  el.emptyState.hidden = type !== null;
  if (type === null) {
    el.canvas.width = 0;
    el.canvas.height = 0;
    el.stage.style.aspectRatio = "4 / 3";
  }
}

function setStageAspect(w, h) {
  if (w > 0 && h > 0) el.stage.style.aspectRatio = `${w} / ${h}`;
}

function getCapacity() {
  const n = Math.floor(Number(el.capacity.value));
  return Number.isFinite(n) && n > 0 ? n : 0;
}

function colorFor(box) {
  if (typeof box.color === "string" && box.color) return box.color;
  const hue = (((box.cls ?? 0) * 67) + 150) % 360;
  return `hsl(${hue} 62% 42%)`;
}

function isVehicle(box) {
  return !box.name || CONFIG.vehiclePattern.test(box.name);
}

const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

// Angka berubah halus dari nilai lama ke nilai baru.
function setNum(node, value, suffix = "") {
  if (value === null || !Number.isFinite(value)) { node.textContent = "-"; node._v = null; return; }
  const from = Number.isFinite(node._v) ? node._v : value;
  node._v = value;
  if (reduceMotion || from === value) { node.textContent = value + suffix; return; }
  const start = performance.now();
  cancelAnimationFrame(node._raf);
  const tick = (now) => {
    const t = Math.min((now - start) / 350, 1);
    node.textContent = Math.round(from + (value - from) * (1 - (1 - t) ** 3)) + suffix;
    if (t < 1) node._raf = requestAnimationFrame(tick);
  };
  node._raf = requestAnimationFrame(tick);
}

function renderTotals() {
  const capacity = getCapacity();
  setNum(el.sTotal, capacity || null);
}

function renderOccupancy(vehicles) {
  const capacity = getCapacity();
  const ratio = capacity ? Math.min(vehicles / capacity, 1) : 0;
  const free = capacity ? Math.max(capacity - vehicles, 0) : null;
  setNum(el.sFilled, vehicles);
  setNum(el.sFree, free);
  setNum(el.sPercent, capacity ? Math.round(ratio * 100) : null, "%");
  el.occFill.style.width = `${(ratio * 100).toFixed(0)}%`;
  el.occFill.classList.toggle("is-warn", ratio >= 0.8 && ratio < 1);
  el.occFill.classList.toggle("is-full", ratio >= 1);

  const level = !capacity ? "" : ratio >= 1 ? "full" : ratio >= 0.8 ? "warn" : "ok";
  el.resultStatus.className = `result-status ${level}`;
  el.resultStatus.textContent = !capacity ? "Atur kapasitas" : level === "full" ? "Parkir penuh" : level === "warn" ? "Hampir penuh" : "Slot tersedia";
  el.stageBadge.hidden = !capacity;
  el.stageBadge.textContent = capacity ? `Terisi ${vehicles} · Kosong ${free}` : "";
}

function emptyMessage(text) {
  const div = document.createElement("div");
  div.className = "list-empty";
  div.textContent = text;
  return div;
}

function clearDetections(message = "Hasil deteksi akan muncul di sini.") {
  el.mDetections.textContent = "-";
  el.mInference.textContent = "-";
  el.mFps.textContent = "-";
  el.sFilled.textContent = el.sFree.textContent = el.sPercent.textContent = "-";
  el.sFilled._v = el.sFree._v = el.sPercent._v = null;
  el.stageBadge.hidden = true;
  el.resultStatus.className = "result-status";
  el.resultStatus.textContent = "Menunggu";
  el.occFill.style.width = "0";
  el.occFill.classList.remove("is-warn", "is-full");
  el.badge.textContent = "0";
  el.list.replaceChildren(emptyMessage(message));
  state.fps = 0;
  state.lastFrameAt = 0;
}

function updateDetections(results, frameTime = null) {
  const boxes = Array.isArray(results?.boxes) ? results.boxes : [];
  const vehicles = boxes.filter(isVehicle).length;

  el.mDetections.textContent = String(vehicles);
  el.badge.textContent = String(boxes.length);
  renderOccupancy(vehicles);

  const inference = results?.speed?.inference;
  el.mInference.textContent = Number.isFinite(inference) ? inference.toFixed(1) : "-";

  if (frameTime !== null) {
    if (state.lastFrameAt > 0 && frameTime > state.lastFrameAt) {
      const instant = 1000 / (frameTime - state.lastFrameAt);
      state.fps = state.fps ? state.fps * 0.8 + instant * 0.2 : instant; // rata-rata halus
      el.mFps.textContent = state.fps.toFixed(1);
    }
    state.lastFrameAt = frameTime;
  }

  if (!boxes.length) {
    el.list.replaceChildren(emptyMessage("Tidak ada objek di atas batas keyakinan saat ini."));
    return;
  }

  const rows = [...boxes].sort((a, b) => (b.conf ?? 0) - (a.conf ?? 0)).map((box) => {
    const row = document.createElement("div");
    row.className = "detection-item";
    row.setAttribute("role", "listitem");

    const swatch = document.createElement("span");
    swatch.className = "detection-swatch";
    swatch.style.setProperty("--swatch", colorFor(box));

    const info = document.createElement("div");
    info.className = "detection-info";
    const name = document.createElement("span");
    name.className = "detection-name";
    name.textContent = box.name || `Kelas ${box.cls ?? "?"}`;
    const meta = document.createElement("span");
    meta.className = "detection-meta";
    meta.textContent = `kelas ${box.cls ?? "-"}${box.id !== undefined ? ` · id ${box.id}` : ""}`;
    info.append(name, meta);

    const score = document.createElement("span");
    score.className = "detection-score";
    score.textContent = Number.isFinite(box.conf) ? `${(box.conf * 100).toFixed(1)}%` : "-";

    row.append(swatch, info, score);
    return row;
  });
  el.list.replaceChildren(...rows);
}

/* ---------- Model ---------- */

async function loadModel() {
  if (state.loading) return;
  state.loading = true;
  el.loadModel.disabled = true;
  el.loadModel.classList.add("is-loading");
  el.loadModel.textContent = "Memuat model...";
  el.modelBadge.textContent = "Memuat model";
  setStatus("Memuat model dan menyiapkan mesin deteksi...", "loading");

  try {
    const file = el.modelFile.files?.[0];
    const typed = el.modelPath.value.trim() || CONFIG.defaultModelPath;
    const source = file || new URL(typed.replace(/^\.\//, ""), document.baseURI).href;

    // device "auto": pakai WebGPU bila ada, kalau tidak jatuh ke WASM/CPU.
    const model = await YOLO.load(source, { device: "auto" });
    state.model = model;

    el.modelBadge.textContent = "Model siap";
    el.deviceBadge.textContent = `Perangkat: ${String(model.device || "auto")}`;
    el.startCamera.disabled = !!state.stream;
    el.chooseImage.disabled = false;
    el.loadModel.textContent = "Muat ulang model";
    el.hint.textContent = "Model siap. Nyalakan kamera atau unggah foto.";
    setStatus("Model siap. Nyalakan kamera atau uji dengan foto.", "ready");
  } catch (error) {
    console.error("Gagal memuat model:", error);
    el.modelBadge.textContent = "Model gagal dimuat";
    el.loadModel.textContent = "Coba muat lagi";
    setStatus(`Model gagal dimuat. Periksa lokasi dan format file .onnx. ${error?.message || ""}`.trim(), "error");
  } finally {
    state.loading = false;
    el.loadModel.disabled = false;
    el.loadModel.classList.remove("is-loading");
  }
}

/* ---------- Kamera ---------- */

function cameraErrorMessage(error) {
  switch (error?.name) {
    case "NotAllowedError": return "Izin kamera ditolak. Izinkan akses kamera di browser, atau unggah foto.";
    case "NotFoundError": return "Kamera tidak ditemukan di perangkat ini. Coba unggah foto.";
    case "NotReadableError": return "Kamera sedang dipakai aplikasi lain. Tutup aplikasi itu lalu coba lagi.";
    case "OverconstrainedError": return "Kamera yang dipilih tidak tersedia. Pilih kamera lain.";
    case "SecurityError": return "Kamera diblokir. Buka halaman lewat HTTPS atau localhost.";
    default: return `Kamera tidak bisa dinyalakan: ${error?.message || "kesalahan tidak diketahui"}`;
  }
}

// Membersihkan seluruh sumber daya kamera: loop frame, track, dan elemen video.
function stopCamera({ keepPreview = false } = {}) {
  state.running = false;
  state.session += 1; // membatalkan loop atau permintaan kamera yang masih berjalan
  if (state.frame) cancelAnimationFrame(state.frame);
  state.frame = 0;

  if (state.stream) {
    for (const track of state.stream.getTracks()) {
      track.onended = null;
      track.stop();
    }
    state.stream = null;
  }
  el.video.pause();
  el.video.srcObject = null;
  el.stopCamera.disabled = true;
  el.startCamera.disabled = !state.model;

  if (!keepPreview && state.source === "camera") {
    showSource(null);
    setLive("Siaga");
  }
}

async function startCamera() {
  if (!state.model) return setStatus("Muat model dulu sebelum menyalakan kamera.", "error");
  if (!navigator.mediaDevices?.getUserMedia) {
    return setStatus("Kamera tidak tersedia. Buka lewat HTTPS atau localhost, atau unggah foto.", "error");
  }

  stopCamera({ keepPreview: true });
  releaseImage();
  const session = state.session;

  try {
    setStatus("Meminta izin kamera...", "loading");
    el.startCamera.disabled = true;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: el.cameraSelect.value }, width: { ideal: 1280 }, height: { ideal: 720 } },
    });

    // Pengguna sempat menghentikan atau mengganti sumber selagi menunggu izin.
    if (session !== state.session) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }

    state.stream = stream;
    stream.getVideoTracks()[0]?.addEventListener("ended", () => {
      if (state.stream !== stream) return;
      stopCamera();
      setStatus("Kamera terputus. Sambungkan lagi lalu tekan Mulai kamera.", "error");
    });

    el.video.srcObject = stream;
    await el.video.play();
    if (session !== state.session) return;

    setStageAspect(el.video.videoWidth, el.video.videoHeight);
    showSource("camera");
    state.running = true;
    el.stopCamera.disabled = false;
    el.hint.textContent = "Frame diproses di browser ini, tidak dikirim ke server.";
    setLive("Langsung", true);
    setStatus("Kamera aktif. Mendeteksi mobil...", "running");
    clearDetections("Menunggu hasil deteksi pertama...");
    cameraLoop(session);
  } catch (error) {
    console.error("Kamera gagal dinyalakan:", error);
    stopCamera({ keepPreview: true });
    setLive("Kamera error");
    setStatus(cameraErrorMessage(error), "error");
  }
}

async function cameraLoop(session) {
  if (!state.running || session !== state.session || !state.model) return;

  try {
    if (el.video.readyState >= 2) {
      const results = await state.model.predict(el.video, { conf: Number(el.threshold.value) });
      if (!state.running || session !== state.session) return; // dihentikan saat inferensi
      await annotate(el.canvas, el.video, results, CONFIG.annotation);
      updateDetections(results, performance.now());
    }
  } catch (error) {
    console.error("Inferensi frame gagal:", error);
    stopCamera();
    setStatus(`Deteksi berhenti: ${error?.message || "kesalahan tidak diketahui"}`, "error");
    return;
  }

  if (state.running && session === state.session) state.frame = requestAnimationFrame(() => cameraLoop(session));
}

/* ---------- Foto ---------- */

function releaseImage() {
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageUrl = null;
}

function analyzeImage(file) {
  if (!file || !state.model) return;
  if (!file.type.startsWith("image/")) return setStatus("File harus berupa gambar (JPG, PNG, atau WebP).", "error");

  stopCamera({ keepPreview: true });
  releaseImage();
  const url = URL.createObjectURL(file);
  state.imageUrl = url;
  const session = ++state.session;

  clearDetections("Menganalisis foto...");
  setStatus("Memuat foto...", "loading");
  setLive("Uji foto");
  el.hint.textContent = `Foto lokal: ${file.name}`;

  const image = new Image();
  image.decoding = "async";
  image.onload = async () => {
    if (session !== state.session) return;
    try {
      el.image.src = url;
      setStageAspect(image.naturalWidth, image.naturalHeight);
      showSource("image");
      const results = await state.model.predict(image, { conf: Number(el.threshold.value) });
      if (session !== state.session) return;
      await annotate(el.canvas, image, results, CONFIG.annotation);
      updateDetections(results);
      setStatus("Analisis foto selesai.", "ready");
    } catch (error) {
      console.error("Analisis foto gagal:", error);
      setStatus(`Analisis foto gagal: ${error?.message || "kesalahan tidak diketahui"}`, "error");
      clearDetections("Analisis foto gagal.");
    }
  };
  image.onerror = () => setStatus("Foto tidak bisa dibaca browser. Coba file lain.", "error");
  image.src = url;
}

function clearPreview() {
  stopCamera({ keepPreview: true });
  releaseImage();
  el.image.removeAttribute("src");
  showSource(null);
  setLive("Siaga");
  el.hint.textContent = state.model ? "Model siap. Nyalakan kamera atau unggah foto." : "Gambar diproses di browser ini saja.";
  clearDetections();
renderTotals();
  setStatus(state.model ? "Model siap. Menunggu masukan." : "Model belum dimuat. Muat model untuk mulai.", state.model ? "ready" : "idle");
}

async function toggleFullscreen() {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await el.stage.requestFullscreen();
  } catch (error) {
    setStatus("Layar penuh tidak didukung di browser ini.", "error");
  }
}

/* ---------- Event ---------- */

el.loadModel.addEventListener("click", loadModel);
el.startCamera.addEventListener("click", startCamera);
el.stopCamera.addEventListener("click", () => {
  stopCamera();
  setStatus("Kamera dihentikan. Model tetap siap.", "ready");
  el.hint.textContent = "Kamera mati. Model siap untuk masukan berikutnya.";
});
el.clearPreview.addEventListener("click", clearPreview);
el.chooseImage.addEventListener("click", () => el.imageFile.click());
el.imageFile.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) analyzeImage(file);
  e.target.value = "";
});
el.modelFile.addEventListener("change", (e) => {
  el.modelFileName.textContent = e.target.files?.[0]?.name || "Pilih file .onnx";
});
el.threshold.addEventListener("input", () => {
  el.thresholdValue.value = el.thresholdValue.textContent = Number(el.threshold.value).toFixed(2);
});
el.capacity.addEventListener("input", () => {
  renderTotals();
  if (el.mDetections.textContent !== "-") renderOccupancy(Number(el.mDetections.textContent) || 0);
});
el.cameraSelect.addEventListener("change", () => { if (state.running) startCamera(); });
el.fullscreen.addEventListener("click", toggleFullscreen);

// Matikan kamera saat tab disembunyikan atau halaman ditutup agar lampu kamera tidak menyala terus.
document.addEventListener("visibilitychange", () => {
  if (document.hidden && state.running) {
    stopCamera();
    setStatus("Kamera dihentikan karena tab disembunyikan. Tekan Mulai kamera untuk lanjut.", "ready");
  }
});
window.addEventListener("pagehide", () => { stopCamera(); releaseImage(); });

/* ---------- Awal ---------- */

el.threshold.value = String(CONFIG.defaultConfidence);
el.thresholdValue.value = el.thresholdValue.textContent = CONFIG.defaultConfidence.toFixed(2);
clearDetections();
renderTotals();
