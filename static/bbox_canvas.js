(function () {
  const panel = document.getElementById("provenance-canvas-panel");
  const dataNode = document.getElementById("provenance-data");
  if (!panel || !dataNode) return;

  let payload = null;
  try {
    payload = JSON.parse(dataNode.textContent || "{}");
  } catch {
    panel.hidden = true;
    return;
  }

  const viewport = document.getElementById("bbox-viewport");
  const stage = document.getElementById("bbox-stage");
  const img = document.getElementById("bbox-source-img");
  const overlay = document.getElementById("bbox-overlay");
  const zoomInBtn = document.getElementById("bbox-zoom-in");
  const zoomOutBtn = document.getElementById("bbox-zoom-out");
  const zoomResetBtn = document.getElementById("bbox-zoom-reset");
  const zoomReadout = document.getElementById("bbox-zoom-level");
  const toggleOcrBtn = document.getElementById("bbox-toggle-ocr");
  const statusNode = document.getElementById("bbox-status");

  if (!viewport || !stage || !img || !overlay) return;

  img.addEventListener("error", () => {
    panel.hidden = true;
  });

  const SVG_NS = "http://www.w3.org/2000/svg";
  const MIN_ZOOM = 50;
  const MAX_ZOOM = 300;
  const ZOOM_STEP = 25;
  let currentZoom = 100;
  let showAllOcr = false;
  let activeIndex = null;

  const medications = Array.isArray(payload.medications) ? payload.medications : [];
  const ocrLines = Array.isArray(payload.ocrLines) ? payload.ocrLines : [];

  function classifyMedication(med) {
    const flags = Array.isArray(med.dosing_flags) ? med.dosing_flags : [];
    if (med.lasa_risk || flags.length > 0 || med.consensus_status === "conflict") {
      return {
        cls: "bbox-state-danger",
        label: med.consensus_status === "conflict" ? "Engine disagreement" : "LASA or dosing flag",
      };
    }
    if (
      med.requires_review ||
      med.match_method === "fuzzy_ocr" ||
      (med.ocr_line_confidence != null && Number(med.ocr_line_confidence) < 0.8)
    ) {
      return { cls: "bbox-state-warning", label: "Needs review" };
    }
    return { cls: "bbox-state-verified", label: "High-confidence match" };
  }

  function createRect(bbox, className) {
    const [x1, y1, x2, y2] = bbox;
    const rect = document.createElementNS(SVG_NS, "rect");
    const rx = Math.max(0, Math.min(1000, Number(x1) * 1000));
    const ry = Math.max(0, Math.min(1000, Number(y1) * 1000));
    const rw = Math.max(4, Math.min(1000 - rx, (Number(x2) - Number(x1)) * 1000));
    const rh = Math.max(4, Math.min(1000 - ry, (Number(y2) - Number(y1)) * 1000));
    rect.setAttribute("x", rx.toFixed(1));
    rect.setAttribute("y", ry.toFixed(1));
    rect.setAttribute("width", rw.toFixed(1));
    rect.setAttribute("height", rh.toFixed(1));
    rect.setAttribute("rx", "4");
    rect.setAttribute("class", className);
    return rect;
  }

  const ocrLayer = document.createElementNS(SVG_NS, "g");
  ocrLayer.setAttribute("class", "bbox-ocr-layer");
  ocrLayer.setAttribute("hidden", "");
  ocrLines.forEach((line) => {
    if (!line || !Array.isArray(line.bbox) || line.bbox.length !== 4) return;
    const rect = createRect(line.bbox, "bbox-ocr-box");
    const title = document.createElementNS(SVG_NS, "title");
    title.textContent = line.text || "OCR line";
    rect.appendChild(title);
    ocrLayer.appendChild(rect);
  });

  const medLayer = document.createElementNS(SVG_NS, "g");
  medLayer.setAttribute("class", "bbox-med-layer");

  const boxesByMedIndex = new Map();
  medications.forEach((med, idx) => {
    const medIndex = med.index != null ? Number(med.index) : idx;
    const boxes = Array.isArray(med.source_bboxes) ? med.source_bboxes : [];
    const status = classifyMedication(med);
    const created = [];
    boxes.forEach((bbox) => {
      if (!Array.isArray(bbox) || bbox.length !== 4) return;
      const rect = createRect(bbox, `bbox-med-box ${status.cls}`);
      rect.setAttribute("role", "button");
      rect.setAttribute("tabindex", "0");
      rect.setAttribute("data-med-index", String(medIndex));
      rect.setAttribute("aria-label", `Medication ${medIndex + 1}: ${med.name || "Unknown"} (${status.label})`);
      const title = document.createElementNS(SVG_NS, "title");
      title.textContent = `${med.name || "Unknown"} — ${status.label}`;
      rect.appendChild(title);
      rect.addEventListener("click", () => activateFromCanvas(medIndex));
      rect.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          activateFromCanvas(medIndex);
        }
      });
      medLayer.appendChild(rect);
      created.push(rect);
    });
    boxesByMedIndex.set(medIndex, created);
  });

  overlay.replaceChildren(ocrLayer, medLayer);

  const rowByMedIndex = new Map();
  document.querySelectorAll("tr[data-med-index]").forEach((row) => {
    const medIndex = Number(row.dataset.medIndex);
    rowByMedIndex.set(medIndex, row);
    row.addEventListener("mouseenter", () => setActiveMedication(medIndex, { scrollCanvas: true }));
    row.addEventListener("focus", () => setActiveMedication(medIndex, { scrollCanvas: true }));
  });

  const cardByMedIndex = new Map();
  document.querySelectorAll("fieldset[data-medication-index]").forEach((card) => {
    const medIndex = Number(card.dataset.medicationIndex);
    cardByMedIndex.set(medIndex, card);
    card.addEventListener("mouseenter", () => setActiveMedication(medIndex, { scrollCanvas: true }));
    card.addEventListener("focusin", () => setActiveMedication(medIndex, { scrollCanvas: true }));
  });

  function scrollCanvasToBoxes(medIndex) {
    const rects = boxesByMedIndex.get(medIndex) || [];
    if (!rects.length) return;
    const first = rects[0];
    const x = Number(first.getAttribute("x") || 0) / 1000;
    const y = Number(first.getAttribute("y") || 0) / 1000;
    const w = Number(first.getAttribute("width") || 0) / 1000;
    const h = Number(first.getAttribute("height") || 0) / 1000;
    const targetX = (x + w / 2) * stage.clientWidth - viewport.clientWidth / 2;
    const targetY = (y + h / 2) * stage.clientHeight - viewport.clientHeight / 2;
    viewport.scrollTo({
      left: Math.max(0, targetX),
      top: Math.max(0, targetY),
      behavior: "auto",
    });
  }

  function setActiveMedication(medIndex, options) {
    const opts = options || {};
    if (activeIndex !== null && activeIndex !== medIndex) {
      (boxesByMedIndex.get(activeIndex) || []).forEach((el) => {
        el.classList.remove("is-active");
        el.removeAttribute("data-active");
      });
      const prevRow = rowByMedIndex.get(activeIndex);
      if (prevRow) {
        prevRow.classList.remove("is-active");
        prevRow.removeAttribute("data-active");
      }
      const prevCard = cardByMedIndex.get(activeIndex);
      if (prevCard) {
        prevCard.classList.remove("is-active");
        prevCard.removeAttribute("data-active");
      }
    }

    activeIndex = medIndex;
    (boxesByMedIndex.get(medIndex) || []).forEach((el) => {
      el.classList.add("is-active");
      el.setAttribute("data-active", "true");
    });
    const row = rowByMedIndex.get(medIndex);
    if (row) {
      row.classList.add("is-active");
      row.setAttribute("data-active", "true");
    }
    const card = cardByMedIndex.get(medIndex);
    if (card) {
      card.classList.add("is-active");
      card.setAttribute("data-active", "true");
    }

    if (opts.scrollCanvas) {
      scrollCanvasToBoxes(medIndex);
    }
    if (opts.scrollList) {
      const target = row || card;
      if (target && typeof target.scrollIntoView === "function") {
        target.scrollIntoView({ block: "nearest", behavior: "auto" });
      }
    }
    if (statusNode && medications[medIndex]) {
      statusNode.textContent = `Highlighted ${medications[medIndex].name || "medication"} on prescription scan.`;
    }
  }

  function activateFromCanvas(medIndex) {
    setActiveMedication(medIndex, { scrollList: true });
  }

  function applyZoom(nextZoom) {
    currentZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, nextZoom));
    stage.style.width = `${currentZoom}%`;
    if (zoomReadout) zoomReadout.textContent = `${currentZoom}%`;
    if (zoomInBtn) zoomInBtn.disabled = currentZoom >= MAX_ZOOM;
    if (zoomOutBtn) zoomOutBtn.disabled = currentZoom <= MIN_ZOOM;
  }

  if (zoomInBtn) zoomInBtn.addEventListener("click", () => applyZoom(currentZoom + ZOOM_STEP));
  if (zoomOutBtn) zoomOutBtn.addEventListener("click", () => applyZoom(currentZoom - ZOOM_STEP));
  if (zoomResetBtn) {
    zoomResetBtn.addEventListener("click", () => {
      applyZoom(100);
      viewport.scrollTo({ left: 0, top: 0, behavior: "auto" });
    });
  }

  if (toggleOcrBtn) {
    toggleOcrBtn.addEventListener("click", () => {
      showAllOcr = !showAllOcr;
      toggleOcrBtn.setAttribute("aria-pressed", showAllOcr ? "true" : "false");
      if (showAllOcr) {
        ocrLayer.removeAttribute("hidden");
      } else {
        ocrLayer.setAttribute("hidden", "");
      }
    });
  }

  let dragState = null;
  viewport.addEventListener("mousedown", (event) => {
    if (event.target && event.target.closest && event.target.closest(".bbox-med-box")) {
      return;
    }
    dragState = {
      startX: event.clientX,
      startY: event.clientY,
      scrollLeft: viewport.scrollLeft,
      scrollTop: viewport.scrollTop,
    };
    viewport.classList.add("is-dragging");
  });
  window.addEventListener("mousemove", (event) => {
    if (!dragState) return;
    viewport.scrollLeft = dragState.scrollLeft - (event.clientX - dragState.startX);
    viewport.scrollTop = dragState.scrollTop - (event.clientY - dragState.startY);
  });
  window.addEventListener("mouseup", () => {
    if (!dragState) return;
    dragState = null;
    viewport.classList.remove("is-dragging");
  });

  applyZoom(100);
})();
