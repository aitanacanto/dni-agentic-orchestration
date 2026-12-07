/* ================================================================
   Validación documental del DNI — Frontend (Vanilla JS)
   TFG · Aitana Cantó
   ================================================================ */

(function () {
  "use strict";

  // --- Librería de iconos SVG inline (estilo Lucide/Feather) ---
  const ICONS = {
    camera: `<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>`,
    search: `<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>`,
    scan: `<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 7 4 4 7 4"/><polyline points="17 4 20 4 20 7"/><polyline points="20 17 20 20 17 20"/><polyline points="7 20 4 20 4 17"/><line x1="5" y1="12" x2="19" y2="12"/></svg>`,
    download: `<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>`,
    refresh: `<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><polyline points="1 20 1 14 7 14"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>`,
    alertTriangle: `<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
    checkCircle: `<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`,
    xCircle: `<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>`,
    check: `<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`,
    x: `<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`,
    circle: `<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8" viewBox="0 0 24 24" fill="currentColor" stroke="none"><circle cx="12" cy="12" r="10"/></svg>`,
    dash: `<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><line x1="5" y1="12" x2="19" y2="12"/></svg>`,
  };

  const OCR_LABELS = {
    paddleocr: "PaddleOCR PP-OCRv5",
    doctr:     "docTR",
    tesseract: "Tesseract",
  };

  // Configuraciones del experimento (web/traced_graph.py, SYSTEM_MODES). Lo que
  // cambia en el grafo de cada una: el texto del rombo y las etiquetas de sus
  // flechas condicionales, por "origen>destino".
  const SISTEMAS = {
    A: {
      nombre: "A, sistema base",
      descripcion: "Sin herramientas: lee las dos caras, valida y decide en línea recta. "
        + "Todos los documentos recorren los mismos nodos.",
      flechas: {},
    },
    B: {
      nombre: "B, herramientas siempre",
      descripcion: "Mide la calidad de cada cara y, tras la primera decisión, la política "
        + "relee siempre nombre, apellidos y sexo, una sola vez: recupera los que faltan y "
        + "descarta lo releído si ya estaban. Si recupera algo, vuelve a validar y decidir.",
      decisor: "Política B", regla: "releer siempre, una vez",
      flechas: { "policy>reread": "1.ª vez", "policy>document_version": "ya releído",
                 "reread>refresh_fields": "recupera algo",
                 "reread>document_version": "no recupera nada" },
    },
    C: {
      nombre: "C, regla fija",
      descripcion: "Como B, pero la política solo relee los campos cuya comprobación quedó "
        + "sin evaluar porque no se leyeron, y no relee si el anverso no llega al umbral "
        + "de calidad.",
      decisor: "Política C", regla: "releer solo lo que falta",
      flechas: { "policy>reread": "falta un campo", "policy>document_version": "nada que releer",
                 "reread>refresh_fields": "recupera algo",
                 "reread>document_version": "no recupera nada" },
    },
    D: {
      nombre: "D, agente con reglas",
      descripcion: "Tras la primera decisión, un planificador de reglas mira el veredicto "
        + "provisional y se pone un objetivo: completar las comprobaciones centrales que "
        + "faltan si sale revisión manual, o comprobar las redundancias si sale válido. "
        + "Para cumplirlo elige, una a una, qué relectura usar (nombre, sexo, validez o NIF "
        + "principal), con un máximo de 4 acciones. El veredicto lo sigue decidiendo el "
        + "modelo de decisión.",
      decisor: "Planificador D", regla: "reglas",
      flechas: { "planificar>actuar": "elige una", "planificar>document_version": "terminar",
                 "actuar>refresh_fields": "incorpora algo",
                 "actuar>observar": "nada que incorporar" },
    },
    E: {
      nombre: "E, agente con modelo de lenguaje",
      descripcion: "El mismo bucle que D, pero la relectura la elige un modelo de lenguaje "
        + "local, que solo ve códigos y estados; si su respuesta no vale, decide el "
        + "planificador de reglas. El veredicto lo sigue decidiendo el modelo de decisión.",
      decisor: "Planificador E", regla: "modelo de lenguaje",
      flechas: { "planificar>actuar": "elige una", "planificar>document_version": "terminar",
                 "actuar>refresh_fields": "incorpora algo",
                 "actuar>observar": "nada que incorporar" },
    },
  };

  // Mismos títulos que NODE_TITLES en web/traced_graph.py.
  const NODE_TITLES = {
    quality: "Medir la calidad", read_front: "Leer el anverso", read_back: "Leer el reverso",
    merge: "Combinar campos", parse_mrz: "Interpretar la MRZ", validate: "Validar",
    build_evidence: "Reunir la evidencia", decide: "Decidir", contract: "Generar el contrato",
    policy: "Política", reread: "Releer campos", refresh_fields: "Actualizar campos",
    document_version: "Detectar la versión", assemble: "Montar el informe",
    observar: "Observar el estado", planificar: "Elegir la acción", actuar: "Usar la herramienta",
    releer_nombre: "Releer nombre y apellidos", releer_sexo: "Releer el sexo",
    releer_validez: "Releer la validez", releer_nif: "Releer el NIF principal",
  };

  // --- DOM refs ---
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => document.querySelectorAll(sel);

  const screenUpload     = $("#screen-upload");
  const screenProcessing = $("#screen-processing");
  const screenResult     = $("#screen-result");
  const screenError      = $("#screen-error");

  const zoneAnverso    = $("#zone-anverso");
  const zoneReverso    = $("#zone-reverso");
  const inputAnverso   = $("#input-anverso");
  const inputReverso   = $("#input-reverso");
  const previewAnverso = $("#preview-anverso");
  const previewReverso = $("#preview-reverso");
  const btnVerificar   = $("#btn-verificar");
  const uploadError    = $("#upload-error");
  const uploadStatus   = $("#upload-status");

  const progressFill = $("#progress-fill");
  const progressPct  = $("#progress-pct");
  const progressText = $("#progress-text");
  const eventsLog    = $("#events-log");

  const verdictCard       = $("#verdict-card");
  const verdictIcon       = $("#verdict-icon");
  const verdictText       = $("#verdict-text");
  const confidenceValue   = $("#confidence-value");
  const ringFill          = $("#ring-fill");
  const verificationsGrid = $("#verifications-grid");
  const dataContent       = $("#data-content");
  const btnDownload       = $("#btn-download");
  const btnReset          = $("#btn-reset");
  const btnRetry          = $("#btn-retry");
  const errorMessage      = $("#error-message");
  const errorDetails      = $("#error-details");
  const errorTrace        = $("#error-trace");

  // Lightbox
  const lightbox        = $("#lightbox");
  const lightboxImg     = $("#lightbox-img");
  const lightboxCaption = $("#lightbox-caption");
  const lightboxClose   = $("#lightbox-close");

  // -------------------------------------------------------------------------
  // Modo claro / oscuro (se guarda en el navegador; sin preferencia guardada
  // se sigue la del sistema)
  // -------------------------------------------------------------------------

  const btnTheme      = $("#btn-theme");
  const btnThemeLabel = $("#btn-theme-label");
  const darkQuery     = window.matchMedia("(prefers-color-scheme: dark)");

  function isDark() {
    const theme = document.documentElement.dataset.theme;
    return theme ? theme === "dark" : darkQuery.matches;
  }

  function updateThemeLabel() {
    btnThemeLabel.textContent = isDark() ? "Modo claro" : "Modo oscuro";
  }

  btnTheme.addEventListener("click", () => {
    const next = isDark() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("dva-modo", next === "dark" ? "oscuro" : "claro"); } catch (_) {}
    updateThemeLabel();
  });
  darkQuery.addEventListener("change", updateThemeLabel);
  updateThemeLabel();

  // -------------------------------------------------------------------------
  // Configuraciones disponibles: E necesita el modelo local (web/server.py,
  // /api/sistemas). Sale desactivada en el HTML y solo se activa si el servidor
  // confirma que el modelo responde.
  // -------------------------------------------------------------------------

  async function loadSistemas() {
    try {
      const resp = await fetch("/api/sistemas");
      if (!resp.ok) return;
      const e = (await resp.json()).E || {};
      const input = document.querySelector('input[name="sistema"][value="E"]');
      if (!input) return;
      input.disabled = !e.disponible;
      $("#config-note-e").classList.toggle("hidden", !!e.disponible);
      $("#config-option-e").title = e.disponible ? "" : (e.motivo || "");
    } catch (_) {
      // Sin respuesta, E sigue desactivada.
    }
  }
  loadSistemas();

  // --- State ---
  let files               = { anverso: null, reverso: null };
  let currentTaskId       = null;
  let pollTimer           = null;
  let annotationPollTimer = null;
  let nEventsTotal        = 12;
  let currentInforme      = null;
  let currentOcrStats     = null;

  // -------------------------------------------------------------------------
  // Lightbox
  // -------------------------------------------------------------------------

  function openLightbox(imgSrc, caption) {
    lightboxImg.src = imgSrc;
    lightboxCaption.textContent = caption || "";
    lightbox.hidden = false;
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    lightbox.hidden = true;
    lightboxImg.src = "";
    document.body.style.overflow = "";
  }

  lightboxClose.addEventListener("click", closeLightbox);
  lightbox.addEventListener("click", (e) => {
    if (e.target === lightbox) closeLightbox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !lightbox.hidden) closeLightbox();
  });

  // --- Screen switching ---
  function showScreen(name) {
    [screenUpload, screenProcessing, screenResult, screenError].forEach(
      (s) => s.classList.remove("active")
    );
    switch (name) {
      case "upload":     screenUpload.classList.add("active");     break;
      case "processing": screenProcessing.classList.add("active"); break;
      case "result":     screenResult.classList.add("active");     break;
      case "error":      screenError.classList.add("active");      break;
    }
  }

  // --- Upload ---
  function setupDropZone(zone, input, side) {
    zone.addEventListener("click", () => input.click());
    zone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        input.click();
      }
    });
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("drag-over");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("drag-over");
      const file = e.dataTransfer.files[0];
      if (file) handleFile(file, side);
    });
    input.addEventListener("change", () => {
      if (input.files[0]) handleFile(input.files[0], side);
      input.value = "";   // para que volver a elegir la misma foto también cuente
    });

    // "Ajustar recorte" vive dentro de la zona: que no abra el selector de archivos.
    const adjust = zone.querySelector(".drop-adjust");
    adjust.addEventListener("click", (e) => { e.stopPropagation(); reopenCropper(side); });
    adjust.addEventListener("keydown", (e) => e.stopPropagation());
  }

  async function handleFile(file, side) {
    if (!file.type.startsWith("image/")) {
      showUploadError("Solo se admiten archivos de imagen (JPG, PNG, etc.)");
      return;
    }
    hideUploadError();
    uploadStatus.textContent = "Buscando el DNI en la foto…";
    let info;
    try {
      info = await detectCorners(file);
    } catch (e) {
      showUploadError(e.message);
      updateVerifyButton();
      return;
    }
    originals[side] = { file, info };
    lastCorners[side] = null;
    if (looksCropped(info)) setSideFile(side, file, file.name);
    else openCropper(side, file, info.detectada ? info.esquinas : DEFAULT_CORNERS, info.detectada);
  }

  function setSideFile(side, file, label) {
    files[side] = file;
    $(`#filename-${side}`).textContent = label;
    const preview = side === "anverso" ? previewAnverso : previewReverso;
    if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(file);
    preview.classList.remove("hidden");
    (side === "anverso" ? zoneAnverso : zoneReverso).classList.add("has-file");
    updateVerifyButton();
  }

  // -------------------------------------------------------------------------
  // Recorte de la tarjeta (web/card_crop.py). Con el móvil la foto lleva fondo
  // alrededor: el servidor busca las cuatro esquinas, se corrigen arrastrándolas
  // y el servidor endereza ese trozo. Una foto que ya es la tarjeta pasa tal cual.
  // -------------------------------------------------------------------------

  const cropModal   = $("#crop-modal");
  const cropStage   = $("#crop-stage");
  const cropImg     = $("#crop-img");
  const cropHint    = $("#crop-hint");
  const cropHandles = [...$$(".crop-handle")];
  const cropButtons = [...$$(".crop-actions .btn")];
  const DEFAULT_CORNERS = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
  const originals   = { anverso: null, reverso: null };   // la foto tal cual y su detección
  const lastCorners = { anverso: null, reverso: null };   // el último recorte aplicado
  let crop = null;   // { side, file, corners }

  async function detectCorners(file) {
    const body = new FormData();
    body.append("imagen", file);
    const resp = await fetch("/api/tarjeta/esquinas", { method: "POST", body });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || "No se ha podido abrir la imagen");
    }
    return resp.json();
  }

  function looksCropped(info) {
    // Ya es la tarjeta si tiene la proporción de un DNI (85,6 × 54 mm, unos 1,59).
    // Las fotos del móvil salen a 4:3 o 16:9 (1,33 y 1,78) y abren el recorte.
    const aspect = Math.max(info.ancho, info.alto) / Math.min(info.ancho, info.alto);
    return info.ancho > info.alto && aspect >= 1.45 && aspect <= 1.72;
  }

  function openCropper(side, file, corners, found) {
    crop = { side, file, corners: corners.map((c) => c.slice()) };
    $("#crop-title").textContent = `Recorta el ${side}`;
    cropHint.textContent = found
      ? "He encontrado el DNI. Si alguna esquina no cae en su sitio, arrástrala."
      : "No he encontrado el DNI. Arrastra las cuatro esquinas hasta las de la tarjeta.";
    if (cropImg.src.startsWith("blob:")) URL.revokeObjectURL(cropImg.src);
    cropImg.src = URL.createObjectURL(file);
    cropButtons.forEach((b) => { b.disabled = false; });
    cropModal.hidden = false;
    document.body.style.overflow = "hidden";
    renderCrop();
  }

  function reopenCropper(side) {
    const original = originals[side];
    if (!original) return;
    const { file, info } = original;
    const corners = lastCorners[side] || (info.detectada ? info.esquinas : DEFAULT_CORNERS);
    openCropper(side, file, corners, info.detectada);
  }

  function closeCropper() {
    cropModal.hidden = true;
    document.body.style.overflow = "";
    crop = null;
    updateVerifyButton();
  }

  function renderCrop() {
    const c = crop.corners;
    cropHandles.forEach((h, i) => {
      h.style.left = `${c[i][0] * 100}%`;
      h.style.top  = `${c[i][1] * 100}%`;
    });
    const pts = c.map(([x, y]) => `${x},${y}`).join(" ");
    $("#crop-poly").setAttribute("points", pts);
    $("#crop-shade").setAttribute("d", `M0 0H1V1H0Z M${c.map(([x, y]) => `${x} ${y}`).join(" L")}Z`);
    // El lado de arriba del recorte, marcado para que se vea cómo saldrá girado.
    const top = $("#crop-top");
    top.setAttribute("x1", c[0][0]); top.setAttribute("y1", c[0][1]);
    top.setAttribute("x2", c[1][0]); top.setAttribute("y2", c[1][1]);
    const label = $("#crop-top-label");
    label.style.left = `${(c[0][0] + c[1][0]) * 50}%`;
    label.style.top  = `${(c[0][1] + c[1][1]) * 50}%`;
  }

  const clamp01 = (v) => Math.min(1, Math.max(0, v));

  cropHandles.forEach((h, i) => {
    h.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      h.setPointerCapture(e.pointerId);
      h.classList.add("is-dragging");
    });
    h.addEventListener("pointermove", (e) => {
      if (!crop || !h.hasPointerCapture(e.pointerId)) return;
      const r = cropStage.getBoundingClientRect();
      crop.corners[i] = [clamp01((e.clientX - r.left) / r.width),
                         clamp01((e.clientY - r.top) / r.height)];
      renderCrop();
    });
    const drop = () => h.classList.remove("is-dragging");
    h.addEventListener("pointerup", drop);
    h.addEventListener("pointercancel", drop);
    // Con el teclado: las flechas mueven la esquina un 1 %.
    h.addEventListener("keydown", (e) => {
      const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!step || !crop) return;
      e.preventDefault();
      const [x, y] = crop.corners[i];
      crop.corners[i] = [clamp01(x + step[0] / 100), clamp01(y + step[1] / 100)];
      renderCrop();
    });
  });

  $("#crop-rotate").addEventListener("click", () => {
    const c = crop.corners;
    crop.corners = [c[3], c[0], c[1], c[2]];   // el lado izquierdo pasa a ser el de arriba
    renderCrop();
  });

  $("#crop-whole").addEventListener("click", () => {
    setSideFile(crop.side, crop.file, crop.file.name);
    lastCorners[crop.side] = null;
    closeCropper();
  });

  $("#crop-apply").addEventListener("click", async () => {
    const { side, file, corners } = crop;
    cropButtons.forEach((b) => { b.disabled = true; });
    cropHint.textContent = "Enderezando la tarjeta…";
    try {
      const body = new FormData();
      body.append("imagen", file);
      body.append("esquinas", JSON.stringify(corners));
      const resp = await fetch("/api/tarjeta/recorte", { method: "POST", body });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || "No se ha podido recortar la imagen");
      }
      const name = file.name.replace(/\.[^.]+$/, "") + "_recorte.jpg";
      const cropped = new File([await resp.blob()], name, { type: "image/jpeg" });
      lastCorners[side] = corners.map((c) => c.slice());
      setSideFile(side, cropped, `${file.name} (recortada)`);
      closeCropper();
    } catch (e) {
      cropHint.textContent = e.message;
      cropButtons.forEach((b) => { b.disabled = false; });
    }
  });

  $("#crop-close").addEventListener("click", closeCropper);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !cropModal.hidden) closeCropper();
  });

  function updateVerifyButton() {
    const ready = !!(files.anverso && files.reverso);
    btnVerificar.disabled = !ready;
    btnVerificar.classList.toggle("ready", ready);

    // Dice qué falta antes de poder validar.
    uploadStatus.classList.toggle("is-ready", ready);
    uploadStatus.textContent = ready ? "Las dos caras están listas"
      : files.anverso ? "Falta subir el reverso"
      : files.reverso ? "Falta subir el anverso"
      : "Sube las dos caras para poder validar";
  }

  function showUploadError(msg) {
    uploadError.textContent = msg;
    uploadError.classList.remove("hidden");
  }

  function hideUploadError() { uploadError.classList.add("hidden"); }

  setupDropZone(zoneAnverso, inputAnverso, "anverso");
  setupDropZone(zoneReverso, inputReverso, "reverso");

  // --- Verify button ---
  btnVerificar.addEventListener("click", startVerification);

  async function startVerification() {
    if (!files.anverso || !files.reverso) return;

    const ocrEl    = document.querySelector("#select-ocr");
    const ocrValue = ocrEl ? ocrEl.value : "paddleocr";
    const metaOcr  = document.getElementById("meta-ocr");
    if (metaOcr) metaOcr.textContent = OCR_LABELS[ocrValue] || ocrValue;

    const sistema = document.querySelector('input[name="sistema"]:checked').value;
    $("#meta-sistema").textContent = SISTEMAS[sistema].nombre;

    showScreen("processing");
    resetProgress();
    renderGraph(sistema);

    const formData = new FormData();
    formData.append("anverso", files.anverso);
    formData.append("reverso", files.reverso);
    formData.append("sistema", sistema);
    if (ocrEl) formData.append("ocr_engine", ocrValue);

    try {
      const resp = await fetch("/api/verificar", { method: "POST", body: formData });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || "Error del servidor");
      }
      const { task_id } = await resp.json();
      currentTaskId = task_id;
      startPolling();
    } catch (e) {
      showError(e.message || "No se pudo iniciar la verificacion");
    }
  }

  // -------------------------------------------------------------------------
  // Polling del pipeline (basado en eventos estructurados)
  // -------------------------------------------------------------------------

  function startPolling() {
    if (pollTimer) clearInterval(pollTimer);
    startPlayback();
    pollTimer = setInterval(pollProgress, 250);
  }

  async function pollProgress() {
    if (!currentTaskId) return;
    try {
      const resp = await fetch(`/api/progreso/${currentTaskId}`);
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.n_events_total) nEventsTotal = data.n_events_total;
      feedPlayback(data);
      if (data.status === "done") {
        stopPolling();
        play.finished = true;   // loadResult llega cuando se haya enseñado todo
      } else if (data.status === "error") {
        stopPolling();
        resetPlayback();
        showError(data.error || "Error en la verificacion");
      }
    } catch (e) {
      // Silencioso — reintentar en el siguiente tick
    }
  }

  function stopPolling() {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  }

  async function loadResult() {
    try {
      const resp = await fetch(`/api/resultado/${currentTaskId}`);
      const data = await resp.json();
      if (data.status === "done" && data.result) {
        currentInforme = data.result;
        renderResult(data.result);
      }
    } catch (e) {
      showError("No se pudo cargar el resultado");
    }
  }

  // --- Progress bar ---
  function updateProgressBar(pct) {
    if (progressFill) progressFill.style.width = `${Math.min(pct, 100)}%`;
  }

  function resetProgress() {
    if (progressFill) progressFill.style.width = "0%";
    if (progressPct)  progressPct.textContent  = "0 %";
    if (progressText) progressText.textContent = "Inicializando…";
    if (eventsLog)    eventsLog.innerHTML = "";
    resetPlayback();
    currentInforme = null;
  }

  // -------------------------------------------------------------------------
  // Grafo del sistema (pantalla procesando). Se dibuja con los nodos y las flechas
  // del grafo que ejecuta el servidor (/api/grafo), así que cada configuración
  // tiene el suyo. La columna principal es el recorrido normal; a la derecha van
  // las herramientas y la vuelta a validar.
  // -------------------------------------------------------------------------

  const SVG_NS = "http://www.w3.org/2000/svg";
  const SIDE_NODES = new Set(["reread", "actuar", "refresh_fields"]);
  const DECISION_NODES = new Set(["policy", "planificar"]);
  const G = {
    width: 680, mainX: 190, sideX: 515, mainW: 260, sideW: 250,
    nodeH: 30, sideH: 46, decisionW: 220, decisionH: 56, gap: 15, top: 34,
  };
  const topologyCache = {};
  let graph = null;  // { sis, topo, pos, nodeEls, edgeEls }

  async function loadTopology(sis) {
    if (!topologyCache[sis]) {
      const resp = await fetch(`/api/grafo/${sis}`);
      if (!resp.ok) throw new Error("No se pudo cargar el grafo");
      topologyCache[sis] = await resp.json();
    }
    return topologyCache[sis];
  }

  function svgEl(tag, attrs, parent) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
    if (parent) parent.appendChild(el);
    return el;
  }

  // Columna principal: desde el inicio, la flecha que no lleva a una herramienta.
  // Las herramientas se ponen a la altura del rombo que las elige, y la
  // actualización de campos, a la altura de validar, adonde vuelve.
  function layoutGraph(topo) {
    const next = {};
    topo.edges.forEach((e) => (next[e.source] = next[e.source] || []).push(e.target));
    const main = [];
    let node = (next.__start__ || [])[0];
    while (node && node !== "__end__" && !main.includes(node)) {
      main.push(node);
      node = (next[node] || []).find((t) => !SIDE_NODES.has(t) && !main.includes(t));
    }

    const pos = {};
    let y = G.top;
    // Sin herramientas (A) la columna va centrada.
    const mainX = topo.nodes.some(({ id }) => SIDE_NODES.has(id)) ? G.mainX : G.width / 2;
    main.forEach((n) => {
      const decision = DECISION_NODES.has(n);
      const w = decision ? G.decisionW : G.mainW;
      const h = decision ? G.decisionH : G.nodeH;
      pos[n] = { x: mainX, y, w, h, side: false, decision };
      y += h + G.gap;
    });
    topo.nodes.forEach(({ id }) => {
      if (pos[id]) return;
      const anchor = id === "refresh_fields" ? "validate"
        : main.find((m) => DECISION_NODES.has(m) && (next[m] || []).includes(id));
      const ref = pos[anchor] || pos[main[main.length - 1]];
      pos[id] = { x: G.sideX, y: ref.y + (ref.h - G.sideH) / 2, w: G.sideW, h: G.sideH,
                  side: true, decision: false };
    });
    const last = pos[main[main.length - 1]];
    return { pos, main, height: last.y + last.h + 46 };
  }

  // Trazado de una flecha según dónde están sus dos nodos. Devuelve el camino y
  // dónde va su etiqueta.
  function routeEdge(a, b) {
    const midY = (n) => n.y + n.h / 2;
    const left = (n) => n.x - n.w / 2;
    const right = (n) => n.x + n.w / 2;
    if (a.side === b.side) {
      if (b.y > a.y) {   // hacia abajo, en la misma columna
        return { d: `M ${a.x} ${a.y + a.h} V ${b.y - 3}`,
                 lx: a.x + 10, ly: (a.y + a.h + b.y) / 2 + 4, anchor: "start" };
      }
      return { d: `M ${a.x} ${a.y} V ${b.y + b.h + 3}`,   // hacia arriba (herramientas)
               lx: a.x + 10, ly: (a.y + b.y + b.h) / 2 + 4, anchor: "start" };
    }
    if (Math.abs(midY(a) - midY(b)) < 1) {   // a la misma altura
      const toRight = !a.side;
      const x1 = toRight ? right(a) : left(a);
      const x2 = toRight ? left(b) - 3 : right(b) + 3;
      return { d: `M ${x1} ${midY(a)} H ${x2}`,
               lx: (x1 + x2) / 2, ly: midY(a) - 8, anchor: "middle" };
    }
    // De una herramienta a la columna principal, más arriba o más abajo.
    const sx = left(a) + 26;
    const sy = b.y < a.y ? a.y : a.y + a.h;
    return { d: `M ${sx} ${sy} V ${midY(b)} H ${right(b) + 3}`,
             lx: sx + 8, ly: midY(b) + 4, anchor: "start" };
  }

  function drawGraph(sis, topo, host) {
    const { pos, main, height } = layoutGraph(topo);
    const cfg = SISTEMAS[sis];
    const svg = svgEl("svg", { viewBox: `0 0 ${G.width} ${height}`, width: G.width,
                               height, class: "g-svg", role: "img",
                               "aria-label": `Grafo de la configuración ${sis}` }, host);
    const defs = svgEl("defs", {}, svg);
    ["base", "walked", "current"].forEach((kind) => {
      const marker = svgEl("marker", { id: `g-head-${kind}`, viewBox: "0 0 8 8", refX: 6,
                                       refY: 4, markerWidth: 8, markerHeight: 8,
                                       markerUnits: "userSpaceOnUse",
                                       orient: "auto-start-reverse" }, defs);
      svgEl("path", { d: "M 0 0 L 8 4 L 0 8 Z", class: `g-head g-head-${kind}` }, marker);
    });

    const edgeLayer = svgEl("g", { class: "g-edges" }, svg);
    const nodeLayer = svgEl("g", { class: "g-nodes" }, svg);
    const edgeEls = {};
    const first = pos[main[0]];
    const last = pos[main[main.length - 1]];

    topo.edges.forEach((e) => {
      const key = `${e.source}>${e.target}`;
      let route;
      if (e.source === "__start__") {
        svgEl("circle", { cx: first.x, cy: first.y - 20, r: 5, class: "g-terminal" }, edgeLayer);
        route = { d: `M ${first.x} ${first.y - 15} V ${first.y - 3}` };
      } else if (e.target === "__end__") {
        svgEl("circle", { cx: last.x, cy: last.y + last.h + 24, r: 6,
                          class: "g-terminal g-terminal-end" }, edgeLayer);
        route = { d: `M ${last.x} ${last.y + last.h} V ${last.y + last.h + 15}` };
      } else {
        route = routeEdge(pos[e.source], pos[e.target]);
      }
      const path = svgEl("path", { d: route.d, class: "g-edge" + (e.conditional ? " is-conditional" : ""),
                                   "marker-end": "url(#g-head-base)" }, edgeLayer);
      const label = cfg.flechas[key];
      if (label && route.lx != null) {
        const text = svgEl("text", { x: route.lx, y: route.ly, class: "g-edge-label",
                                     "text-anchor": route.anchor }, edgeLayer);
        text.textContent = label;
      }
      edgeEls[key] = path;
    });

    const nodeEls = {};
    topo.nodes.forEach(({ id, title }) => {
      const p = pos[id];
      const g = svgEl("g", { class: "gn" + (p.side ? " is-side" : "") + (p.decision ? " is-decision" : ""),
                             "data-node": id }, nodeLayer);
      const tip = svgEl("title", {}, g);
      tip.textContent = id;
      if (p.decision) {
        const { x, y, w, h } = p;
        svgEl("polygon", { class: "gn-shape",
                           points: `${x},${y} ${x + w / 2},${y + h / 2} ${x},${y + h} ${x - w / 2},${y + h / 2}` }, g);
        const t = svgEl("text", { x, y: y + h / 2 - 3, class: "gn-title", "text-anchor": "middle" }, g);
        t.textContent = cfg.decisor || title;
        const s = svgEl("text", { x, y: y + h / 2 + 12, class: "gn-rule", "text-anchor": "middle" }, g);
        s.textContent = cfg.regla || "";
      } else {
        svgEl("rect", { class: "gn-shape", x: p.x - p.w / 2, y: p.y, width: p.w, height: p.h, rx: 9 }, g);
        // En las herramientas, el título sube para dejar sitio a lo que hicieron.
        const titleY = p.side ? p.y + 19 : p.y + p.h / 2 + 4.5;
        const t = svgEl("text", { x: p.x - p.w / 2 + 14, y: titleY, class: "gn-title" }, g);
        t.textContent = id === "actuar" ? "Usar una herramienta" : title;
        const code = svgEl("text", { x: p.x + p.w / 2 - 12, y: titleY - 0.5, class: "gn-code",
                                     "text-anchor": "end" }, g);
        code.textContent = id;
        if (p.side) svgEl("text", { x: p.x - p.w / 2 + 14, y: p.y + 36, class: "gn-note" }, g);
      }
      const badge = svgEl("g", { class: "gn-badge hidden" }, g);
      const bx = p.decision ? p.x - p.w / 2 + 22 : p.x + p.w / 2;
      svgEl("rect", { x: bx - 13, y: p.y - 9, width: 26, height: 17, rx: 8.5 }, badge);
      svgEl("text", { x: bx, y: p.y + 3.5, "text-anchor": "middle" }, badge);
      nodeEls[id] = g;
    });

    return { sis, topo, pos, nodeEls, edgeEls };
  }

  function renderGraph(sis) {
    $("#graph-title").textContent = `Grafo de la configuración ${sis}`;
    $("#graph-desc").textContent = SISTEMAS[sis].descripcion;
    const host = $("#graph-host");
    host.innerHTML = "";
    graph = null;
    loadTopology(sis)
      .then((topo) => {
        graph = drawGraph(sis, topo, host);
        updateGraph();
      })
      .catch(() => { host.textContent = "No se ha podido dibujar el grafo."; });
  }

  // Pinta en el grafo lo que lleva enseñado la reproducción (play).
  function updateGraph() {
    if (!graph) return;
    const visits = {};
    play.shown.forEach((ev) => { visits[ev.step] = (visits[ev.step] || 0) + 1; });
    const current = play.current ? play.current.step : play.queue.length ? null : play.serverCurrent;
    const lastShown = play.shown.length ? play.shown[play.shown.length - 1].step : "__start__";

    const walked = new Set(["__start__>" + (play.shown[0] || {}).step]);
    for (let i = 1; i < play.shown.length; i++) {
      walked.add(`${play.shown[i - 1].step}>${play.shown[i].step}`);
    }
    if (play.done) walked.add(`${lastShown}>__end__`);
    const currentEdge = current ? `${lastShown}>${current}` : null;

    for (const [key, path] of Object.entries(graph.edgeEls)) {
      const kind = key === currentEdge ? "current" : walked.has(key) ? "walked" : "base";
      path.classList.toggle("is-walked", kind === "walked");
      path.classList.toggle("is-current", kind === "current");
      path.setAttribute("marker-end", `url(#g-head-${kind})`);
    }

    for (const [id, g] of Object.entries(graph.nodeEls)) {
      const state = id === current ? "is-current"
        : visits[id] ? "is-done"
        : play.done ? "is-skipped" : "";
      g.classList.remove("is-current", "is-done", "is-skipped");
      if (state) g.classList.add(state);

      const n = visits[id] || 0;
      const badge = g.querySelector(".gn-badge");
      badge.classList.toggle("hidden", n < 2);
      badge.querySelector("text").textContent = `×${n}`;

      const lastEv = [...play.shown].reverse().find((ev) => ev.step === id);
      const shownEv = play.current && play.current.step === id ? play.current : lastEv;
      g.querySelector("title").textContent = shownEv ? `${id}: ${shownEv.summary || ""}` : id;
      const note = g.querySelector(".gn-note");
      if (note) note.textContent = shownEv ? sideNote(id, shownEv) : "";
    }
  }

  // Lo que se escribe debajo de una herramienta: cuál usó el agente y qué leyó.
  function sideNote(id, ev) {
    let text = ev.summary || "";
    if (id === "actuar") text = `${ev.title}: ${text}`;
    return text.length > 40 ? text.slice(0, 39) + "…" : text;
  }

  // -------------------------------------------------------------------------
  // Reproducción del recorrido. El servidor avisa de cada nodo, pero mientras
  // corre el OCR tarda en contestar y, después, los demás nodos duran
  // milisegundos: sin esto la página saltaría del reverso al final. Cada evento
  // se enseña en orden, con una pausa mínima; su duración real va en la tarjeta.
  // -------------------------------------------------------------------------

  const MIN_DWELL_MS = 420;
  const play = {
    timer: null, queue: [], shown: [], current: null, since: 0, received: 0,
    serverCurrent: null, phase: null, finished: false, done: false,
  };

  function resetPlayback() {
    if (play.timer) clearInterval(play.timer);
    Object.assign(play, { timer: null, queue: [], shown: [], current: null, since: 0,
                          received: 0, serverCurrent: null, phase: null,
                          finished: false, done: false });
  }

  function startPlayback() {
    resetPlayback();
    play.timer = setInterval(playbackTick, 70);
  }

  function feedPlayback(data) {
    play.serverCurrent = data.current_node;
    play.phase = data.phase;
    play.queue.push(...data.events.slice(play.received));
    play.received = data.events.length;
  }

  function playbackTick() {
    const now = performance.now();
    if (play.current && now - play.since >= MIN_DWELL_MS) {
      play.shown.push(play.current);
      eventsLog.prepend(buildEventCard(play.current));
      play.current = null;
    }
    if (!play.current && play.queue.length) {
      play.current = play.queue.shift();
      play.since = now;
    }
    if (!play.current && !play.queue.length && play.finished && !play.done) {
      play.done = true;
      clearInterval(play.timer);
      play.timer = null;
      // Un momento con el grafo terminado: se ve qué nodos se usaron.
      setTimeout(loadResult, 1500);
    }
    updateProgress();
    updateGraph();
  }

  function updateProgress() {
    const pct = play.done ? 100
      : Math.min(95, Math.round((play.shown.length / nEventsTotal) * 100));
    updateProgressBar(pct);
    if (progressPct) progressPct.textContent = `${pct} %`;
    if (!progressText) return;
    if (play.current) {
      progressText.textContent = play.current.title;
    } else if (play.phase === "cargando_modelo") {
      progressText.textContent = "Cargando el modelo de lectura (solo la primera vez)…";
    } else if (play.serverCurrent && !play.queue.length) {
      progressText.textContent = NODE_TITLES[play.serverCurrent] || play.serverCurrent;
    } else if (play.done) {
      progressText.textContent = "Recorrido terminado";
    }
  }

  // -------------------------------------------------------------------------
  // Tarjeta de cada paso (pantalla procesando), la más reciente arriba
  // -------------------------------------------------------------------------

  function buildEventCard(ev) {
    const card = document.createElement("div");
    card.className = "event-card";

    const header = document.createElement("div");
    header.className = "event-header";

    const stepBadge = document.createElement("span");
    stepBadge.className = "event-step";
    stepBadge.textContent = ev.step || "";

    const title = document.createElement("span");
    title.className = "event-title";
    title.textContent = ev.title || "";

    header.appendChild(stepBadge);
    header.appendChild(title);

    if (ev.duration_ms != null) {
      const dur = document.createElement("span");
      dur.className = "event-duration";
      dur.textContent = ev.duration_ms >= 1000
        ? `${(ev.duration_ms / 1000).toFixed(1)} s`
        : `${ev.duration_ms} ms`;
      header.appendChild(dur);
    }

    card.appendChild(header);

    if (ev.summary) {
      const summary = document.createElement("p");
      summary.className = "event-summary";
      summary.textContent = ev.summary;
      card.appendChild(summary);
    }

    return card;
  }

  // -------------------------------------------------------------------------
  // Result rendering
  // -------------------------------------------------------------------------

  function renderResult(informe) {
    showScreen("result");

    // Guardar ocr_stats para que setAnnotatedCardState pueda mostrarlos
    currentOcrStats = informe.ocr_stats || null;

    const veredicto      = informe.veredicto;
    const score          = informe.score_documental;
    const decisionMode   = informe.decision_mode || "weighted_score";
    const verificaciones = informe.verificaciones;
    const datos          = informe.datos;

    // El color de cada veredicto sale de la clase (styles.css, --verdict).
    const verdictConfig = {
      "VÁLIDO":          { icon: ICONS.checkCircle,   cls: "verdict-valido" },
      "INVÁLIDO":        { icon: ICONS.xCircle,       cls: "verdict-sospechoso" },
      "REVISIÓN MANUAL": { icon: ICONS.alertTriangle, cls: "verdict-revisar" },
    };
    const config = verdictConfig[veredicto];

    verdictCard.className       = `verdict-card ${config.cls}`;
    verdictIcon.innerHTML       = config.icon;
    verdictText.textContent     = veredicto;
    verdictText.classList.toggle("is-long", veredicto.length > 12);
    confidenceValue.textContent = `${score}%`;

    requestAnimationFrame(() => {
      const circumference = 2 * Math.PI * 52;
      ringFill.style.strokeDashoffset = circumference - (score / 100) * circumference;
    });

    const verdictModeEl = document.getElementById("verdict-mode");
    if (verdictModeEl) {
      verdictModeEl.textContent = decisionMode === "hard_rule_failure"
        ? "Decisión por regla determinante fallida"
        : "Decisión por score documental ponderado";
      verdictModeEl.classList.remove("hidden");
    }

    const verdictExpl = document.getElementById("verdict-explanation");
    if (verdictExpl) {
      // La plantilla de explicación (src/explanation) sustituye a la línea del
      // módulo de decisión cuando viene; es el mismo texto que genera
      // scripts/component_evaluation/generate_explanations.py.
      const explicacion = informe.explicacion_detallada || informe.explicacion;
      if (explicacion) {
        verdictExpl.textContent = explicacion;
        verdictExpl.style.whiteSpace = "pre-line";
        verdictExpl.classList.remove("hidden");
      } else {
        verdictExpl.textContent = "";
        verdictExpl.classList.add("hidden");
      }
    }

    const vsDecision = document.getElementById("vs-decision");
    const vsConf     = document.getElementById("vs-confidence");
    const vsReasons  = document.getElementById("vs-reasons-count");
    if (vsDecision) vsDecision.textContent = veredicto;
    if (vsConf)     vsConf.textContent     = `${score}/100`;
    if (vsReasons)  vsReasons.textContent  = informe.reasons ? String(informe.reasons.length) : "—";

    verificationsGrid.innerHTML = "";
    verificaciones.forEach((v) => {
      const isNull     = v.valido === null;
      const statusIcon = isNull ? ICONS.dash : (v.valido ? ICONS.check : ICONS.x);
      const item = document.createElement("div");
      item.className = `verification-item ${isNull ? "neutral" : (v.valido ? "pass" : "fail")}`;
      const duraTag = v.es_regla_dura
        ? `<span class="verification-hard-tag">Regla dura</span>`
        : "";
      item.innerHTML = `
        <div class="verification-header">
          <div class="verification-status ${isNull ? "neutral" : (v.valido ? "pass" : "fail")}">
            ${statusIcon}
          </div>
          <span class="verification-name">${v.nombre}</span>
          <span class="verification-weight">${v.peso} %${duraTag}</span>
        </div>
        <div class="verification-message">${v.mensaje}</div>
      `;
      verificationsGrid.appendChild(item);
    });

    renderReasons(informe.reasons);
    renderVersion(informe);
    renderAnatomy(informe);
    renderDataTable(datos);

    if (informe.annotated_status_url) {
      startAnnotationPolling(informe.annotated_status_url);
    }
  }

  // -------------------------------------------------------------------------
  // Anatomía de la verificación (MRZ + comparativa; imágenes ya en la sección
  // "Imágenes con detección OCR" gestionadas por startAnnotationPolling)
  // -------------------------------------------------------------------------

  function renderAnatomy(informe) {
    renderMrzAnatomy(informe);
    renderSourceCompare(informe);
  }

  function renderMrzAnatomy(informe) {
    const data      = informe.mrz_anatomy;
    const raw       = document.getElementById("mrz-raw");
    const checksWrap = document.getElementById("mrz-checks");
    const sourceP   = document.getElementById("mrz-source");
    const scoreChip = document.getElementById("mrz-score-chip");

    if (!data) {
      if (raw)        raw.textContent       = "MRZ no detectado";
      if (checksWrap) checksWrap.innerHTML  = "";
      if (sourceP)    sourceP.textContent   = "";
      if (scoreChip)  scoreChip.textContent = "—";
      return;
    }

    if (raw) raw.innerHTML = mrzRawHtml(data.raw_lines || [], data.valid_check_digits || {});

    if (scoreChip) {
      scoreChip.textContent = `score ${data.valid_score}/100`;
      scoreChip.className   = "anatomy-mrz-score " +
        (data.valid_score === 100 ? "is-ok"
         : data.valid_score >= 50 ? "is-mid"
         : "is-fail");
    }

    const labels = {
      document_number: "Nº documento",
      birth_date:      "F. nacimiento",
      expiry_date:     "F. caducidad",
      composite:       "Compuesto",
    };

    if (checksWrap) {
      checksWrap.innerHTML = "";
      const detail = data.check_digits_detail || {};
      for (const [k, ok] of Object.entries(data.valid_check_digits || {})) {
        const d = detail[k];
        const div = document.createElement("div");
        div.className = `mrz-check ${ok ? "is-ok" : "is-fail"}`;
        div.innerHTML = d ? `
          <span class="mrz-check-label">${labels[k] || k}</span>
          <span class="mrz-check-field">${d.field_value}</span>
          <span class="mrz-check-values">
            <span class="mrz-check-calc">calculado ${d.calculated}</span>,
            <span class="mrz-check-mrz">en la MRZ ${d.from_mrz}</span>
          </span>
          <span class="mrz-check-status">${ok ? "✓ coincide" : "✗ no coincide"}</span>
        ` : `
          <span class="mrz-check-label">${labels[k] || k}</span>
          <span class="mrz-check-status">${ok ? "✓ coincide" : "✗ no coincide"}</span>
        `;
        checksWrap.appendChild(div);
      }
    }

    const srcLabels = {
      ocr:           "Línea 1 leída directamente del OCR",
      reconstructed: "Línea 1 reconstruida a partir del NIF/soporte del anverso",
    };
    if (sourceP) {
      sourceP.textContent = srcLabels[data.line1_source] || `Origen: ${data.line1_source}`;
    }
  }

  // Posiciones de los dígitos de control en una MRZ TD1 (ICAO 9303):
  // [línea, columna] de cada uno. Se subrayan en la MRZ en bruto.
  const MRZ_CHECK_POS = {
    document_number: [0, 14],
    birth_date:      [1, 6],
    expiry_date:     [1, 14],
    composite:       [1, 29],
  };

  function mrzRawHtml(lines, checks) {
    if (lines.length !== 3 || lines.some((l) => l.length !== 30)) {
      return esc(lines.join("\n"));
    }
    const marks = {};
    for (const [k, [li, col]] of Object.entries(MRZ_CHECK_POS)) {
      if (k in checks) marks[`${li}:${col}`] = checks[k];
    }
    return lines.map((line, li) => [...line].map((ch, col) => {
      const key = `${li}:${col}`;
      if (!(key in marks)) return esc(ch);
      return `<span class="mrz-cd${marks[key] ? "" : " is-fail"}">${esc(ch)}</span>`;
    }).join("")).join("\n");
  }

  function renderSourceCompare(informe) {
    const tbl = document.getElementById("compare-table");
    if (!tbl) return;

    const anv = informe.datos.anverso || {};
    const rev = informe.datos.reverso || {};

    const rows = [
      ["NIF",           anv.numero_dni,       rev.numero_dni_mrz],
      ["Nº Soporte",    anv.numero_soporte,    rev.numero_soporte],
      ["Nombre",        anv.nombre,            rev.nombre_mrz],
      ["Apellido 1",    anv.apellido1,         (rev.apellidos_mrz || "").split(" ")[0] || ""],
      ["F. nacimiento", anv.fecha_nacimiento,  rev.fecha_nacimiento_mrz],
      ["F. caducidad",  anv.fecha_validez,     rev.fecha_caducidad_mrz],
      ["Sexo",          anv.sexo,              rev.sexo_mrz],
      ["Nacionalidad",  anv.nacionalidad,      rev.nacionalidad_mrz],
    ];

    let html = `
      <thead>
        <tr><th>Campo</th><th>Anverso (OCR)</th><th>Reverso (MRZ)</th><th>↔</th></tr>
      </thead><tbody>`;

    rows.forEach(([campo, a, b]) => {
      const aShown   = a || "—";
      const bShown   = b || "—";
      const equal    = a && b && a.toString().toUpperCase() === b.toString().toUpperCase();
      const mismatch = a && b && !equal;
      const icon     = equal ? "=" : mismatch ? "≠" : "·";
      const cls      = equal ? "is-match" : mismatch ? "is-mismatch" : "is-na";
      html += `<tr class="${cls}">
        <td>${campo}</td><td>${aShown}</td><td>${bShown}</td>
        <td class="cmp-icon">${icon}</td>
      </tr>`;
    });

    html += `</tbody>`;
    tbl.innerHTML = html;
  }

  // -------------------------------------------------------------------------
  // Polling de anotaciones + gestión de la sección "Imágenes con detección OCR"
  // -------------------------------------------------------------------------

  function startAnnotationPolling(statusUrl) {
    setAnnotatedCardState("anverso", "processing", null, null);
    setAnnotatedCardState("reverso", "processing", null, null);

    if (annotationPollTimer) clearInterval(annotationPollTimer);

    const poll = async () => {
      try {
        const r = await fetch(statusUrl);
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const data = await r.json();

        setAnnotatedCardState("anverso", data.anverso.status, data.anverso.url, data.anverso.error);
        setAnnotatedCardState("reverso", data.reverso.status, data.reverso.url, data.reverso.error);

        const terminal = ["ready", "failed", "not_applicable"];
        if (terminal.includes(data.anverso.status) && terminal.includes(data.reverso.status)) {
          clearInterval(annotationPollTimer);
          annotationPollTimer = null;
        }
      } catch (e) {
        console.warn("annotation status polling error:", e);
      }
    };

    poll();
    annotationPollTimer = setInterval(poll, 1000);
  }

  function setAnnotatedCardState(cara, status, url, error) {
    const card = document.getElementById(`annotated-${cara}-card`);
    if (!card) return;
    const statusEl = document.getElementById(`annotated-${cara}-status`);
    const statsEl  = document.getElementById(`annotated-${cara}-stats`);
    const img      = document.getElementById(`annotated-${cara}-img`);
    const spinner  = card.querySelector(".annotated-spinner");

    card.classList.remove("is-ready", "is-failed", "is-na");

    switch (status) {
      case "ready":
        card.classList.add("is-ready");
        if (statusEl) statusEl.textContent = "Lista";
        if (spinner)  spinner.style.display = "none";
        if (img) {
          img.hidden = false;
          if (url && img.getAttribute("src") !== url) img.src = url;
          // Clic para ampliar en lightbox
          img.style.cursor = "zoom-in";
          img.onclick = () => {
            const caption = cara === "anverso"
              ? "Anverso · detección OCR (bounding boxes con confianza)"
              : "Reverso · detección OCR (bounding boxes con confianza)";
            openLightbox(url, caption);
          };
        }
        // Stats: n_words + avg_confidence
        if (statsEl && currentOcrStats) {
          const stats = currentOcrStats[cara];
          if (stats) {
            const conf = String(stats.avg_confidence).replace(".", ",");
            statsEl.textContent = `${stats.n_words} palabras, confianza media ${conf}`;
          }
        }
        break;

      case "failed":
        card.classList.add("is-failed");
        if (statusEl) { statusEl.textContent = "Error"; statusEl.title = error || ""; }
        if (spinner)  spinner.style.display = "none";
        if (img) { img.hidden = true; img.onclick = null; img.style.cursor = ""; }
        break;

      case "not_applicable":
        card.classList.add("is-na");
        if (statusEl) statusEl.textContent = "No aplica";
        if (spinner)  spinner.style.display = "none";
        if (img) { img.hidden = true; img.onclick = null; img.style.cursor = ""; }
        break;

      default: // pending / processing
        if (statusEl) statusEl.textContent = "Procesando…";
        if (spinner)  spinner.style.display = "flex";
        if (img) { img.hidden = true; img.onclick = null; img.style.cursor = ""; }
        break;
    }
  }

  // -------------------------------------------------------------------------
  // Data table
  // -------------------------------------------------------------------------

  function renderDataTable(datos) {
    const tabs = $$(".data-tab");

    function showTab(tab) {
      tabs.forEach((t) => t.classList.toggle("active", t.dataset.tab === tab));
      const d = tab === "anverso" ? datos.anverso : datos.reverso;
      const labels = {
        anverso: {
          numero_dni:       "DNI/NIE",
          nombre:           "Nombre",
          apellido1:        "Apellido 1",
          apellido2:        "Apellido 2",
          fecha_nacimiento: "Nacimiento",
          fecha_emision:    "Emisión",
          fecha_validez:    "Validez",
          nacionalidad:     "Nacionalidad",
          numero_soporte:   "Nº Soporte",
        },
        reverso: {
          tipo_documento:       "Tipo documento (MRZ)",
          pais_emisor:          "País emisor (MRZ)",
          numero_soporte:       "Nº soporte (MRZ)",
          numero_dni_mrz:       "NIF (MRZ)",
          apellidos_mrz:        "Apellidos (MRZ)",
          nombre_mrz:           "Nombre (MRZ)",
          sexo_mrz:             "Sexo (MRZ)",
          nacionalidad_mrz:     "Nacionalidad (MRZ)",
          fecha_nacimiento_mrz: "F. nacimiento (MRZ)",
          fecha_caducidad_mrz:  "F. caducidad (MRZ)",
          score_mrz:            "Score MRZ",
          fuente_linea1:        "Origen línea 1",
        },
      };

      const labelMap = labels[tab];
      let rows = "";
      for (const [key, label] of Object.entries(labelMap)) {
        let value = d[key];
        if (value === null || value === undefined || value === "") value = "—";
        if (key.includes("fecha") && typeof value === "string" && value.includes("T")) {
          try { value = new Date(value).toLocaleDateString("es-ES"); } catch (_) {}
        }
        rows += `<tr><td>${label}</td><td>${value}</td></tr>`;
      }
      dataContent.innerHTML = `<table class="data-table">${rows}</table>`;
    }

    tabs.forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));
    showTab("anverso");
  }

  // --- Reasons ---
  function renderReasons(reasons) {
    const wrap = document.getElementById("reasons-list");
    if (!wrap) return;
    wrap.innerHTML = "";
    if (!reasons || reasons.length === 0) {
      wrap.innerHTML = `<p class="reasons-empty">Sin observaciones que reportar.</p>`;
      wrap.classList.remove("all-info");
      return;
    }
    const allInfo = reasons.every(r => r.severity === "info");
    wrap.classList.toggle("all-info", allInfo);
    reasons.forEach(r => {
      const item = document.createElement("div");
      item.className = `reason-item reason-${r.severity}`;
      item.innerHTML = `
        <div class="reason-header">
          <span class="reason-code">${r.code}</span>
          ${r.field ? `<span class="reason-field">${r.field}</span>` : ""}
          <span class="reason-severity sev-${r.severity}">${r.severity}</span>
        </div>
        <p class="reason-message">${r.message}</p>
      `;
      wrap.appendChild(item);
    });
  }

  // --- Generación del documento (informativa, no entra en el veredicto) ---
  const VERSION_DESC = {
    "2.0": "DNIe clásico (2006–2015). Chip de contactos en el anverso, foto a la derecha.",
    "3.0": "DNI 3.0 (2015–2021). Chip en el reverso, foto a la izquierda, sin bandera UE.",
    "4.0": "DNI 4.0 (desde agosto de 2021). Bandera UE y título bilingüe (Reglamento UE 2019/1157).",
  };
  const METHOD_LABEL = {
    "both": "texto + visual",
    "both+date": "texto + visual + fecha",
    "text": "solo texto",
    "text+date": "texto + fecha",
    "visual": "solo visual",
    "visual+date": "visual + fecha",
    "none": "sin señal concluyente",
  };

  function esc(v) {
    return String(v ?? "").replace(/[&<>"']/g, c => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  function renderVersion(informe) {
    const card = document.getElementById("version-card");
    if (!card) return;

    const version = informe.version_detectada || "unknown";
    const conf    = Number(informe.version_confidence || 0);
    const method  = informe.version_method || "none";
    const ev      = informe.version_evidence || {};
    const text    = ev.text   || {};
    const visual  = ev.visual || {};
    const date    = ev.date   || {};
    const known   = version !== "unknown";

    // Texto: anclas encontradas de cada generación.
    const a40 = text["anchors_4.0"] || [];
    const a20 = text["anchors_2.0"] || [];
    const a30 = text["anchors_3.0_debiles"] || [];
    const anchorLine = (label, list) => list.length
      ? `<div><span class="muted">${label}</span> <span class="mono">${list.map(esc).join(" · ")}</span></div>`
      : "";
    const textBody = (anchorLine("4.0:", a40) + anchorLine("2.0:", a20)
      + (!a40.length && !a20.length ? anchorLine("3.0:", a30) : ""))
      || `<span class="muted">Ninguna ancla reconocida</span>`;

    // Visual: ratio de azul UE contra el umbral.
    let visualBody;
    if (visual.error) {
      visualBody = `<span class="muted">${esc(visual.error)}</span>`;
    } else {
      const ratio = Number(visual.eu_flag_blue_ratio || 0);
      const thr   = Number(visual.threshold || 0);
      visualBody = `<span class="mono">${ratio.toFixed(2)}</span> `
        + `<span class="muted">(umbral ${thr.toFixed(2)})</span><br>`
        + (visual.vote === "4.0" ? "Bandera UE presente" : "Sin bandera UE");
    }

    // Fecha: solo el 4.0 imprime la emisión en el anverso.
    const dateBody = date.issue_date
      ? `Emisión <span class="mono">${esc(date.issue_date)}</span><br>`
        + `<span class="muted">compatible con</span> ${esc(date.compatible_con || "—")}`
      : `<span class="muted">Emisión no impresa en el anverso</span>`;

    const textVote   = text.vote || null;
    const visualVote = visual.vote || null;
    const agrees = (v) => known && (
      v === version || (v === "no-4.0" && (version === "2.0" || version === "3.0"))
    );
    const voteTag = (v) => v
      ? `<span class="version-signal-vote ${agrees(v) ? "is-agree" : ""}">${esc(v)}</span>`
      : `<span class="version-signal-vote">—</span>`;
    const dateTag = date.compatible_con
      ? `<span class="version-signal-vote ${date.compatible_con === version ? "is-agree" : ""}">${esc(date.compatible_con)}</span>`
      : `<span class="version-signal-vote">—</span>`;

    const incoherences = [ev.incoherencia, date.incoherencia].filter(Boolean);

    card.innerHTML = `
      <div class="version-head">
        <span class="version-label ${known ? "" : "is-unknown"}">${known ? `DNI ${esc(version)}` : "No determinada"}</span>
        <span class="version-chip ${known ? "is-accent" : ""}">confianza ${Math.round(conf * 100)}%</span>
        <span class="version-chip">${esc(METHOD_LABEL[method] || method)}</span>
        <span class="version-info-tag">Informativo</span>
      </div>
      ${known ? `<p class="version-desc">${VERSION_DESC[version] || ""}</p>` : ""}
      <div class="version-signals">
        <div class="version-signal">
          <div class="version-signal-name">Etiquetas ${voteTag(textVote)}</div>
          <div class="version-signal-body">${textBody}</div>
        </div>
        <div class="version-signal">
          <div class="version-signal-name">Bandera UE ${voteTag(visualVote)}</div>
          <div class="version-signal-body">${visualBody}</div>
        </div>
        <div class="version-signal">
          <div class="version-signal-name">Fecha ${dateTag}</div>
          <div class="version-signal-body">${dateBody}</div>
        </div>
      </div>
      ${incoherences.map(t => `<div class="version-incoherence">Incoherencia: ${esc(t)}</div>`).join("")}
      <p class="version-foot">No interviene en el veredicto ni en el score documental.</p>
    `;
  }

  // --- Download ---
  btnDownload.addEventListener("click", () => {
    if (!currentTaskId || !currentInforme) return;
    const blob = new Blob([JSON.stringify(currentInforme, null, 2)], { type: "application/json" });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement("a");
    a.href     = url;
    const date = new Date().toISOString().slice(0, 10);
    a.download = `informe_dni_${date}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  });

  // --- Reset ---
  function resetAll() {
    closeLightbox();
    stopPolling();
    resetPlayback();
    if (annotationPollTimer) { clearInterval(annotationPollTimer); annotationPollTimer = null; }

    currentTaskId   = null;
    currentInforme  = null;
    currentOcrStats = null;
    files = { anverso: null, reverso: null };
    originals.anverso = originals.reverso = null;
    lastCorners.anverso = lastCorners.reverso = null;

    previewAnverso.src = ""; previewAnverso.classList.add("hidden");
    previewReverso.src = ""; previewReverso.classList.add("hidden");
    zoneAnverso.classList.remove("has-file");
    zoneReverso.classList.remove("has-file");
    inputAnverso.value = "";
    inputReverso.value = "";
    $("#filename-anverso").textContent = "";
    $("#filename-reverso").textContent = "";
    updateVerifyButton();
    resetProgress();

    // Error
    errorMessage.textContent = "";
    errorTrace.textContent   = "";
    errorDetails.open        = false;
    errorDetails.classList.add("hidden");

    // Verdict summary
    const vsDecision  = document.getElementById("vs-decision");
    const vsConf      = document.getElementById("vs-confidence");
    const vsReasons   = document.getElementById("vs-reasons-count");
    const verdictExpl = document.getElementById("verdict-explanation");
    const metaOcr     = document.getElementById("meta-ocr");
    if (vsDecision)  vsDecision.textContent  = "—";
    if (vsConf)      vsConf.textContent      = "—";
    if (vsReasons)   vsReasons.textContent   = "—";
    if (verdictExpl) { verdictExpl.textContent = ""; verdictExpl.classList.add("hidden"); }
    if (metaOcr)     metaOcr.textContent     = "—";
    $("#meta-sistema").textContent = "—";
    const verdictModeEl2 = document.getElementById("verdict-mode");
    if (verdictModeEl2) { verdictModeEl2.textContent = ""; verdictModeEl2.classList.add("hidden"); }

    // Imágenes con detección OCR — devolver a estado inicial
    setAnnotatedCardState("anverso", "pending", null, null);
    setAnnotatedCardState("reverso", "pending", null, null);
    const aImg = document.getElementById("annotated-anverso-img");
    const rImg = document.getElementById("annotated-reverso-img");
    if (aImg) aImg.src = "";
    if (rImg) rImg.src = "";
    const aStats = document.getElementById("annotated-anverso-stats");
    const rStats = document.getElementById("annotated-reverso-stats");
    if (aStats) aStats.textContent = "—";
    if (rStats) rStats.textContent = "—";

    // Anatomía — MRZ y comparativa
    const mrzRaw    = document.getElementById("mrz-raw");
    const mrzChecks = document.getElementById("mrz-checks");
    const mrzSrc    = document.getElementById("mrz-source");
    const mrzScore  = document.getElementById("mrz-score-chip");
    if (mrzRaw)    mrzRaw.textContent   = "—";
    if (mrzChecks) mrzChecks.innerHTML  = "";
    if (mrzSrc)    mrzSrc.textContent   = "";
    if (mrzScore)  { mrzScore.textContent = "—"; mrzScore.className = "anatomy-mrz-score"; }

    const cmpTable = document.getElementById("compare-table");
    if (cmpTable) cmpTable.innerHTML = "";

    const versionCard = document.getElementById("version-card");
    if (versionCard) versionCard.innerHTML = "";
  }

  btnReset.addEventListener("click",  () => { resetAll(); showScreen("upload"); });
  btnRetry.addEventListener("click",  () => { resetAll(); showScreen("upload"); });

  // --- Error ---
  // El servidor manda "mensaje\n\ntraza" cuando falla el pipeline
  // (web/server.py); la traza va al desplegable de detalles técnicos.
  function showError(msg) {
    console.error(msg);
    const text  = String(msg || "");
    const split = text.indexOf("\n\n");
    const head  = split === -1 ? text : text.slice(0, split);
    const trace = split === -1 ? "" : text.slice(split + 2).trim();
    errorMessage.textContent = head;
    errorTrace.textContent   = trace;
    errorDetails.open        = false;
    errorDetails.classList.toggle("hidden", !trace);
    showScreen("error");
  }
})();
