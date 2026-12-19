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
  const pagePrevBtn = document.getElementById("bbox-page-prev");
  const pageNextBtn = document.getElementById("bbox-page-next");
  const pageReadout = document.getElementById("bbox-page-readout");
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
  let currentPage = 0;

  const analysisId = String(payload.analysisId || "");
  const medications = Array.isArray(payload.medications) ? payload.medications : [];
  const ocrLines = Array.isArray(payload.ocrLines) ? payload.ocrLines : [];
  const ocrLineByIndex = new Map();
  let inferredPageCount = Math.max(1, Number(payload.pageCount || 1));
  ocrLines.forEach((line) => {
    if (!line || line.line_index == null) return;
    const pIdx = Math.max(0, Number(line.page_index || 0));
    inferredPageCount = Math.max(inferredPageCount, pIdx + 1);
    ocrLineByIndex.set(Number(line.line_index), { ...line, page_index: pIdx });
  });
  const pageCount = inferredPageCount;

  const medBoxesWithPage = new Map();
  const primaryPageByMedIndex = new Map();
  medications.forEach((med, idx) => {
    const medIndex = med.index != null ? Number(med.index) : idx;
    const lineIndices = Array.isArray(med.source_line_indices) ? med.source_line_indices : [];
    const boxes = Array.isArray(med.source_bboxes) ? med.source_bboxes : [];
    const paired = [];
    if (lineIndices.length > 0) {
      let fallbackBoxPos = 0;
      lineIndices.forEach((lineIdx) => {
        const line = ocrLineByIndex.get(Number(lineIdx));
        const bbox = line && Array.isArray(line.bbox) && line.bbox.length === 4
          ? line.bbox
          : (fallbackBoxPos < boxes.length ? boxes[fallbackBoxPos++] : null);
        if (Array.isArray(bbox) && bbox.length === 4) {
          paired.push({ bbox, pageIndex: line ? line.page_index : 0 });
        }
      });
    }
    if (!paired.length) {
      boxes.forEach((bbox) => {
        if (Array.isArray(bbox) && bbox.length === 4) {
          paired.push({ bbox, pageIndex: 0 });
        }
      });
    }
    medBoxesWithPage.set(medIndex, paired);
    if (paired.length > 0) {
      primaryPageByMedIndex.set(medIndex, paired[0].pageIndex);
    }
  });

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
      ["fuzzy_ocr", "fuzzy_ground", "ambiguous_fuzzy"].includes(med.match_method) ||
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

  let ocrLayer = document.createElementNS(SVG_NS, "g");
  const boxesByMedIndex = new Map();

  function renderPageOverlay(pageIndex) {
    ocrLayer = document.createElementNS(SVG_NS, "g");
    ocrLayer.setAttribute("class", "bbox-ocr-layer");
    if (!showAllOcr) {
      ocrLayer.setAttribute("hidden", "");
    }
    ocrLines.forEach((line) => {
      if (!line || !Array.isArray(line.bbox) || line.bbox.length !== 4) return;
      if (Math.max(0, Number(line.page_index || 0)) !== pageIndex) return;
      const rect = createRect(line.bbox, "bbox-ocr-box");
      const title = document.createElementNS(SVG_NS, "title");
      title.textContent = line.text || "OCR line";
      rect.appendChild(title);
      ocrLayer.appendChild(rect);
    });

    const medLayer = document.createElementNS(SVG_NS, "g");
    medLayer.setAttribute("class", "bbox-med-layer");

    boxesByMedIndex.clear();
    medications.forEach((med, idx) => {
      const medIndex = med.index != null ? Number(med.index) : idx;
      const items = (medBoxesWithPage.get(medIndex) || []).filter((item) => item.pageIndex === pageIndex);
      const status = classifyMedication(med);
      const created = [];
      items.forEach(({ bbox }) => {
        const isActive = activeIndex === medIndex;
        const rect = createRect(bbox, `bbox-med-box ${status.cls}${isActive ? " is-active" : ""}`);
        rect.setAttribute("role", "button");
        rect.setAttribute("tabindex", "0");
        rect.setAttribute("data-med-index", String(medIndex));
        rect.setAttribute("aria-label", `Medication ${medIndex + 1}: ${med.name || "Unknown"} (${status.label})`);
        if (isActive) rect.setAttribute("data-active", "true");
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
  }

  function updatePageControls() {
    if (pageReadout) pageReadout.textContent = `Page ${currentPage + 1} of ${pageCount}`;
    if (pagePrevBtn) pagePrevBtn.disabled = currentPage <= 0;
    if (pageNextBtn) pageNextBtn.disabled = currentPage >= pageCount - 1;
  }

  function setPage(nextPage) {
    const clamped = Math.max(0, Math.min(pageCount - 1, Number(nextPage || 0)));
    if (clamped === currentPage) {
      updatePageControls();
      return;
    }
    currentPage = clamped;
    if (analysisId) {
      img.src = `/api/analyses/${encodeURIComponent(analysisId)}/source-image?page=${currentPage}`;
    }
    renderPageOverlay(currentPage);
    updatePageControls();
    if (statusNode) {
      statusNode.textContent = `Showing page ${currentPage + 1} of ${pageCount}.`;
    }
  }

  renderPageOverlay(0);
  updatePageControls();

  if (pagePrevBtn) pagePrevBtn.addEventListener("click", () => setPage(currentPage - 1));
  if (pageNextBtn) pageNextBtn.addEventListener("click", () => setPage(currentPage + 1));

  const rowByMedIndex = new Map();
  document.querySelectorAll("tr[data-med-index]").forEach((row) => {
    const medIndex = Number(row.dataset.medIndex);
    rowByMedIndex.set(medIndex, row);
    row.addEventListener("mouseenter", () => setActiveMedication(medIndex, { scrollCanvas: true }));
    row.addEventListener("focus", () => setActiveMedication(medIndex, { scrollCanvas: true }));
    row.addEventListener("click", () => setActiveMedication(medIndex, { scrollCanvas: true }));
  });

  const cardByMedIndex = new Map();
  document.querySelectorAll("fieldset[data-medication-index]").forEach((card) => {
    const medIndex = Number(card.dataset.medicationIndex);
    cardByMedIndex.set(medIndex, card);
    card.addEventListener("mouseenter", () => setActiveMedication(medIndex, { scrollCanvas: true }));
    card.addEventListener("focusin", () => setActiveMedication(medIndex, { scrollCanvas: true }));
    card.addEventListener("click", () => setActiveMedication(medIndex, { scrollCanvas: true }));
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
    if (pageCount > 1) {
      const targetPage = primaryPageByMedIndex.get(medIndex);
      if (targetPage != null && targetPage !== currentPage) {
        setPage(targetPage);
      }
    }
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

  document.addEventListener("simpliscribe:review-preview", (event) => {
    const detail = event && event.detail ? event.detail : {};
    const updated = Array.isArray(detail.medications) ? detail.medications : [];
    if (!updated.length) return;
    updated.forEach((nextMed, idx) => {
      if (!nextMed || typeof nextMed !== "object" || idx >= medications.length) return;
      medications[idx] = {
        ...medications[idx],
        name: nextMed.name || medications[idx].name,
        lasa_risk: Boolean(nextMed.lasa_risk),
        dosing_flags: Array.isArray(nextMed.dosing_flags) ? nextMed.dosing_flags : [],
        requires_review: Boolean(nextMed.requires_review),
      };
    });
    renderPageOverlay(currentPage);
  });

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
