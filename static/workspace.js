(function (global) {
  function safeList(values) {
    return Array.isArray(values) ? values.filter(Boolean) : [];
  }

  function setText(node, value, fallback) {
    if (!node) return;
    const next = value && String(value).trim() ? String(value).trim() : (fallback || "Not available");
    node.textContent = next;
  }

  function renderChips(container, values, emptyLabel) {
    if (!container) return;
    container.replaceChildren();
    const items = safeList(values);
    if (!items.length) {
      const chip = document.createElement("span");
      chip.className = "inline-flex items-center rounded-full bg-slate-200 dark:bg-slate-700 px-3 py-1 text-xs font-semibold text-slate-600 dark:text-slate-300";
      chip.textContent = emptyLabel;
      container.appendChild(chip);
      return;
    }
    items.forEach((value) => {
      const chip = document.createElement("span");
      chip.className = "inline-flex items-center rounded-full bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 px-3 py-1 text-xs font-semibold text-slate-700 dark:text-slate-200";
      chip.textContent = value;
      container.appendChild(chip);
    });
  }

  function formatPackAndManufacturer(med) {
    const parts = [med && med.pack_size, med && med.manufacturer].filter(Boolean);
    return parts.length ? parts.join(" • ") : "Not available";
  }

  function pipelineSummary(pipeline) {
    if (!pipeline || typeof pipeline !== "object") return "";
    const parts = [];
    if (pipeline.used_provider) parts.push("Review the result against the original prescription");
    if (pipeline.degraded) parts.push("Some details may need extra checking");
    if (pipeline.ocr_confidence != null && Number(pipeline.ocr_confidence) < 0.8) parts.push("The scan was difficult to read");
    const warnings = [...safeList(pipeline.warnings), ...safeList(pipeline.ocr_warnings)];
    if (warnings.length) parts.push(warnings.join(" "));
    return parts.join(". ");
  }

  function showBanner(node, message, kind) {
    if (!node) return;
    node.hidden = !message;
    node.textContent = message || "";
    node.className = kind === "error"
      ? "mt-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm font-semibold text-red-800"
      : "mt-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm font-semibold text-amber-900";
  }

  function errorMessage(payload, fallback) {
    if (!payload) return fallback;
    if (typeof payload.detail === "string") return payload.detail;
    if (payload.error) return payload.error;
    return fallback;
  }

  function initCandidateSelection(root) {
    const scope = root || document;
    scope.querySelectorAll("[data-candidate-apply]").forEach((button) => {
      if (button.dataset.candidateBound === "true") return;
      button.dataset.candidateBound = "true";
      button.addEventListener("click", () => {
        const medIndex = button.dataset.medIndex;
        const nextValue = button.dataset.value != null ? button.dataset.value : "";
        const fieldset = document.querySelector(`fieldset[data-medication-index="${medIndex}"]`);
        if (!fieldset) return;
        const panel = fieldset.querySelector(`[data-candidate-panel="${medIndex}"]`);
        if (panel) {
          panel.dataset.lastPicked = nextValue;
        }
        const input = fieldset.querySelector('input[data-field="name"]');
        if (input) {
          input.value = nextValue;
          input.classList.add("consensus-resolved-input");
          input.dispatchEvent(new Event("input", { bubbles: true }));
          input.dispatchEvent(new Event("change", { bubbles: true }));
        }
        fieldset
          .querySelectorAll("[data-candidate-apply]")
          .forEach((peer) => {
            const active = peer === button;
            peer.setAttribute("aria-pressed", active ? "true" : "false");
            peer.classList.toggle("is-selected", active);
          });
        const statusNode = fieldset.querySelector("[data-candidate-status]");
        if (statusNode) {
          statusNode.textContent = `Applied candidate: ${nextValue}. Verifying…`;
        }
      });
    });
  }

  function buildCandidateChip(medIndex, medNumber, cand, selectedValue) {
    const candName = String((cand && (cand.name || cand.stem)) || "").trim();
    if (!candName) return null;
    const comp = cand && cand.composition ? String(cand.composition).trim() : "";
    const hasScore = cand && cand.score != null && Number.isFinite(Number(cand.score));
    const scorePct = hasScore ? `${Math.round(Number(cand.score) * 100)}%` : "";
    const isSelected = Boolean(
      selectedValue && candName.toLowerCase() === String(selectedValue).trim().toLowerCase(),
    );

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = isSelected ? "candidate-chip is-selected" : "candidate-chip";
    btn.dataset.candidateApply = "true";
    btn.dataset.medIndex = String(medIndex);
    btn.dataset.value = candName;
    if (hasScore) btn.dataset.score = String(cand.score);
    btn.setAttribute("aria-pressed", isSelected ? "true" : "false");
    btn.setAttribute(
      "aria-label",
      `Use candidate ${candName}${comp ? ` (${comp})` : ""} for Medication ${medNumber}`,
    );

    const main = document.createElement("span");
    main.className = "candidate-chip-main";
    const nameSpan = document.createElement("span");
    nameSpan.className = "candidate-chip-name";
    nameSpan.textContent = candName;
    main.appendChild(nameSpan);
    if (scorePct) {
      const scoreSpan = document.createElement("span");
      scoreSpan.className = "candidate-chip-score";
      scoreSpan.textContent = scorePct;
      main.appendChild(scoreSpan);
    }
    btn.appendChild(main);

    if (comp) {
      const compSpan = document.createElement("span");
      compSpan.className = "candidate-chip-comp";
      compSpan.textContent = comp;
      btn.appendChild(compSpan);
    }
    return btn;
  }

  function initConsensusResolution(root) {
    const scope = root || document;
    scope.querySelectorAll("[data-consensus-apply]").forEach((button) => {
      if (button.dataset.consensusBound === "true") return;
      button.dataset.consensusBound = "true";
      button.addEventListener("click", () => {
        const medIndex = button.dataset.medIndex;
        const field = button.dataset.field;
        const nextValue = button.dataset.value != null ? button.dataset.value : "";
        const source = button.dataset.source || "ocr";
        const fieldset = document.querySelector(`fieldset[data-medication-index="${medIndex}"]`);
        if (!fieldset) return;
        const input = fieldset.querySelector(`input[data-field="${field}"]`);
        if (input) {
          input.value = nextValue;
          input.classList.add("consensus-resolved-input");
          input.dispatchEvent(new Event("input", { bubbles: true }));
          input.dispatchEvent(new Event("change", { bubbles: true }));
        }
        fieldset
          .querySelectorAll(`[data-consensus-apply][data-field="${field}"]`)
          .forEach((peer) => {
            const active = peer === button;
            peer.setAttribute("aria-pressed", active ? "true" : "false");
            peer.classList.toggle("is-selected", active);
          });
        const statusNode = fieldset.querySelector(".consensus-diff-status");
        if (statusNode) {
          const sourceLabel = source === "vlm" ? "Vision" : "OCR";
          statusNode.textContent = `Applied ${sourceLabel} reading for ${field}: ${nextValue}. Ready to save.`;
        }
      });
    });
  }

  function renderDuplicateSaltBanner(warnings) {
    const banner = document.getElementById("duplicate-salt-banner");
    const list = document.getElementById("duplicate-salt-list");
    if (!banner || !list) return;
    list.replaceChildren();
    const items = Array.isArray(warnings) ? warnings.filter(Boolean) : [];
    if (!items.length) {
      banner.hidden = true;
      return;
    }
    items.forEach((dup) => {
      const li = document.createElement("li");
      const saltSpan = document.createElement("span");
      saltSpan.className = "font-bold";
      saltSpan.textContent = dup.display_salt || "Shared active ingredient";
      li.appendChild(saltSpan);
      const meds = Array.isArray(dup.medications) ? dup.medications : [];
      const medsText = meds
        .map((item) => {
          const name = item && item.name ? item.name : "Unknown";
          const strength = item && item.strength && item.strength !== "N/A" ? ` (${item.strength})` : "";
          return `${name}${strength}`;
        })
        .join(", ");
      const cumText = dup.cumulative_strength_mg != null
        ? ` — combined single-dose total ${dup.cumulative_strength_mg} mg`
        : "";
      li.appendChild(document.createTextNode(` shared across: ${medsText}${cumText}.`));
      list.appendChild(li);
    });
    banner.hidden = false;
  }

  function buildSigSlotsNode(sig, ariaLabel) {
    const bar = document.createElement("div");
    bar.className = "sig-bar";
    if (ariaLabel) bar.setAttribute("aria-label", ariaLabel);
    [
      ["morning", "M", "Morning"],
      ["afternoon", "A", "Afternoon"],
      ["evening", "E", "Evening"],
      ["night", "N", "Night"],
    ].forEach(([key, code, title]) => {
      const val = sig && sig[key] != null ? sig[key] : 0;
      const slot = document.createElement("span");
      slot.className = `sig-slot ${Number(val) > 0 ? "sig-slot-active" : "sig-slot-inactive"}`;
      slot.title = title;
      slot.textContent = `${code}: ${val}`;
      bar.appendChild(slot);
    });
    return bar;
  }

  function buildUnitsNode(sig) {
    if (!sig || typeof sig !== "object") return null;
    if (sig.total_units != null) {
      const div = document.createElement("div");
      div.className = "sig-units";
      const unitWord = Number(sig.total_units) === 1 ? "unit" : "units";
      div.textContent = `${sig.total_units} ${unitWord} total`;
      return div;
    }
    if (sig.is_sos) {
      const div = document.createElement("div");
      div.className = "sig-units";
      div.textContent = "As needed (variable units)";
      return div;
    }
    return null;
  }

  function buildLasaCalloutNode(med) {
    if (!med || !med.lasa_risk) return null;
    const badge = document.createElement("div");
    badge.className = "mt-1.5 inline-block rounded-md border border-amber-300 bg-amber-100 px-2 py-0.5 text-[10px] font-bold text-amber-900";
    const neighbors = Array.isArray(med.lasa_neighbors) ? med.lasa_neighbors.slice(0, 2) : [];
    if (!neighbors.length) {
      badge.textContent = "LASA risk";
      return badge;
    }
    const details = neighbors
      .map((neighbor) => {
        const name = neighbor && neighbor.name ? neighbor.name : "";
        const comp = neighbor && neighbor.composition ? ` [${neighbor.composition}]` : "";
        return `${name}${comp}`;
      })
      .filter(Boolean)
      .join(", ");
    badge.textContent = details ? `LASA risk: verify vs ${details}` : "LASA risk";
    return badge;
  }

  function collectReviewMedications(container) {
    const scope = container || document.getElementById("review-medications");
    if (!scope) return [];
    return [...scope.querySelectorAll("[data-medication-index]")].map((group) => {
      const result = {};
      group.querySelectorAll("[data-field]").forEach((input) => {
        result[input.dataset.field] = input.value;
      });
      if (group.dataset.restoredVlmIndex != null && group.dataset.restoredVlmIndex !== "") {
        const parsed = Number.parseInt(group.dataset.restoredVlmIndex, 10);
        if (Number.isInteger(parsed)) {
          result.restored_vlm_index = parsed;
        }
      }
      return result;
    });
  }

  function buildMedicineTableRow(idx, med) {
    const tr = document.createElement("tr");
    tr.className = "med-sync-row hover:bg-slate-50/60 transition-colors";
    tr.dataset.medIndex = String(idx);
    tr.tabIndex = 0;

    const medTd = document.createElement("td");
    medTd.setAttribute("data-label", "Medicine");
    medTd.className = "px-4 py-3 align-top";

    const nameDiv = document.createElement("div");
    nameDiv.className = "font-bold text-slate-900 text-sm";
    nameDiv.setAttribute("data-live-name", "");
    nameDiv.textContent = med.name || "Unknown medication";
    medTd.appendChild(nameDiv);

    const typeDiv = document.createElement("div");
    typeDiv.className = "text-[10px] uppercase tracking-wide font-semibold text-slate-500 mt-0.5";
    typeDiv.setAttribute("data-live-type", "");
    typeDiv.textContent = med.type || "Medication";
    medTd.appendChild(typeDiv);

    const ocrHost = document.createElement("div");
    ocrHost.setAttribute("data-live-ocr-source", "");
    medTd.appendChild(ocrHost);

    const badgeHost = document.createElement("div");
    badgeHost.setAttribute("data-live-match-badge", "");
    medTd.appendChild(badgeHost);

    if (med.consensus_status === "vlm_only") {
      const consBadge = document.createElement("div");
      consBadge.className = "consensus-badge consensus-badge-single";
      consBadge.textContent = "Vision Only";
      medTd.appendChild(consBadge);
    }
    if (med.restored_from_suppressed_vlm) {
      const restoredNote = document.createElement("div");
      restoredNote.className = "mt-0.5 text-[10px] text-slate-600";
      restoredNote.textContent = "Restored from withheld Vision read";
      medTd.appendChild(restoredNote);
    }

    const lasaHost = document.createElement("div");
    lasaHost.setAttribute("data-live-lasa", "");
    medTd.appendChild(lasaHost);

    const needsReview = document.createElement("div");
    needsReview.setAttribute("data-live-needs-review", "");
    needsReview.className = "mt-1 text-[10px] font-bold uppercase tracking-wide text-amber-700";
    needsReview.hidden = !med.requires_review;
    needsReview.textContent = "Needs review";
    medTd.appendChild(needsReview);

    const flagsHost = document.createElement("div");
    flagsHost.setAttribute("data-live-flags", "");
    medTd.appendChild(flagsHost);

    tr.appendChild(medTd);

    const compTd = document.createElement("td");
    compTd.setAttribute("data-label", "What it contains");
    compTd.className = "px-4 py-3 align-top text-sm text-slate-600 max-w-[160px]";
    compTd.setAttribute("data-live-composition", "");
    compTd.textContent = med.composition || "—";
    tr.appendChild(compTd);

    const doseTd = document.createElement("td");
    doseTd.setAttribute("data-label", "Strength");
    doseTd.className = "px-4 py-3 align-top whitespace-nowrap";
    const doseSpan = document.createElement("span");
    doseSpan.className = "inline-flex items-center px-2.5 py-1 rounded-lg bg-slate-100 text-slate-700 text-xs font-bold";
    doseSpan.setAttribute("data-live-dosage", "");
    doseSpan.textContent = med.dosage || "N/A";
    doseTd.appendChild(doseSpan);
    tr.appendChild(doseTd);

    const freqTd = document.createElement("td");
    freqTd.setAttribute("data-label", "How often");
    freqTd.className = "px-4 py-3 align-top text-sm font-medium text-slate-800";
    const freqWrap = document.createElement("div");
    const freqText = document.createElement("div");
    freqText.setAttribute("data-live-frequency", "");
    freqText.textContent = med.frequency || "N/A";
    const sigHost = document.createElement("div");
    sigHost.setAttribute("data-live-sig", "");
    freqWrap.appendChild(freqText);
    freqWrap.appendChild(sigHost);
    freqTd.appendChild(freqWrap);
    tr.appendChild(freqTd);

    const durTd = document.createElement("td");
    durTd.setAttribute("data-label", "How long");
    durTd.className = "px-4 py-3 align-top text-sm font-medium text-slate-800 whitespace-nowrap";
    const durWrap = document.createElement("div");
    const durText = document.createElement("div");
    durText.setAttribute("data-live-duration", "");
    durText.textContent = med.duration || "N/A";
    const unitsHost = document.createElement("div");
    unitsHost.setAttribute("data-live-units", "");
    durWrap.appendChild(durText);
    durWrap.appendChild(unitsHost);
    durTd.appendChild(durWrap);
    tr.appendChild(durTd);

    const noteTd = document.createElement("td");
    noteTd.setAttribute("data-label", "Note");
    noteTd.className = "px-4 py-3 align-top text-xs text-slate-600 leading-relaxed max-w-[200px]";
    noteTd.setAttribute("data-live-insight", "");
    noteTd.textContent = med.insight || "—";
    tr.appendChild(noteTd);

    return tr;
  }

  function buildReviewMedicationFieldset(idx, item, restoredVlmIndex) {
    const medNumber = idx + 1;
    const fieldset = document.createElement("fieldset");
    fieldset.className = "rounded-xl border border-teal-200 bg-white p-3";
    fieldset.dataset.medicationIndex = String(idx);
    if (restoredVlmIndex != null && Number.isInteger(Number(restoredVlmIndex))) {
      fieldset.dataset.restoredVlmIndex = String(restoredVlmIndex);
    }

    const legend = document.createElement("legend");
    legend.className = "px-1 text-xs font-bold text-teal-800";
    legend.textContent = `Medication ${medNumber}`;
    fieldset.appendChild(legend);

    if (restoredVlmIndex != null) {
      const note = document.createElement("p");
      note.className = "restored-vlm-note";
      note.textContent = "Restored from withheld Vision-only read — verify before saving.";
      fieldset.appendChild(note);
    }

    const fieldValues = {
      name: item.name || "",
      type: item.type || "Medication",
      dosage: item.dosage || "N/A",
      frequency: item.frequency || "Refer to prescription",
      duration: item.duration || "N/A",
    };

    ["name", "type", "dosage", "frequency", "duration"].forEach((field) => {
      const label = document.createElement("label");
      label.className = "mt-2 block text-[10px] font-bold uppercase tracking-wide text-slate-500";
      label.textContent = field;

      const input = document.createElement("input");
      input.dataset.field = field;
      input.value = fieldValues[field];
      input.className = "mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5 text-xs normal-case tracking-normal text-slate-900";
      label.appendChild(input);
      fieldset.appendChild(label);

      if (field === "name") {
        const candPanel = document.createElement("div");
        candPanel.className = "candidate-suggestions-panel";
        candPanel.dataset.candidatePanel = String(idx);
        candPanel.dataset.medNumber = String(medNumber);
        candPanel.hidden = true;

        const title = document.createElement("p");
        title.className = "candidate-suggestions-title";
        title.setAttribute("data-candidate-title", "");
        title.hidden = true;
        title.textContent = "Ambiguous match — choose candidate";

        const meta = document.createElement("p");
        meta.className = "candidate-suggestions-meta";
        meta.setAttribute("data-candidate-meta", "");
        meta.hidden = true;

        const list = document.createElement("div");
        list.className = "candidate-chip-list";
        list.setAttribute("data-candidate-list", "");
        list.setAttribute("role", "group");
        list.setAttribute("aria-label", `Suggested medicine candidates for Medication ${medNumber}`);

        const status = document.createElement("p");
        status.className = "candidate-suggestions-status";
        status.setAttribute("data-candidate-status", "");
        status.setAttribute("role", "status");
        status.setAttribute("aria-live", "polite");

        candPanel.appendChild(title);
        candPanel.appendChild(meta);
        candPanel.appendChild(list);
        candPanel.appendChild(status);
        fieldset.appendChild(candPanel);
      }
    });

    const preview = document.createElement("div");
    preview.className = "live-review-preview";
    preview.dataset.livePreview = String(idx);
    preview.setAttribute("aria-live", "polite");
    fieldset.appendChild(preview);

    return fieldset;
  }

  function syncWithheldVlmPanel(remainingItems) {
    const panel = document.querySelector("[data-withheld-vlm-panel]");
    if (!panel) return;
    const items = Array.isArray(remainingItems) ? remainingItems.filter(Boolean) : [];
    const listEl = panel.querySelector("[data-withheld-vlm-list]");
    const summaryText = panel.querySelector("[data-withheld-vlm-summary-text]");
    if (!items.length) {
      panel.open = false;
      panel.hidden = true;
      if (listEl) listEl.replaceChildren();
      if (summaryText) summaryText.textContent = "Withheld Vision-only reads (0)";
      return;
    }
    panel.hidden = false;
    if (summaryText) summaryText.textContent = `Withheld Vision-only reads (${items.length})`;
    if (!listEl) return;
    listEl.replaceChildren();
    items.forEach((item, idx) => {
      const name = String(item.name || item.raw_extracted_name || "Unknown").trim() || "Unknown";
      const li = document.createElement("li");
      li.className = "withheld-vlm-item";
      li.dataset.withheldVlmItem = String(idx);

      const head = document.createElement("div");
      head.className = "withheld-vlm-item-head";
      const nameSpan = document.createElement("span");
      nameSpan.className = "withheld-vlm-name";
      nameSpan.textContent = name;
      const reasonBadge = document.createElement("span");
      reasonBadge.className = "withheld-vlm-reason-badge";
      reasonBadge.textContent = "Ungrounded · Not in lexicon";
      head.appendChild(nameSpan);
      head.appendChild(reasonBadge);
      li.appendChild(head);

      const metaParts = [];
      if (item.dosage && item.dosage !== "N/A") metaParts.push(String(item.dosage));
      if (item.frequency && item.frequency !== "Refer to prescription") metaParts.push(String(item.frequency));
      if (item.duration && item.duration !== "N/A") metaParts.push(String(item.duration));
      if (metaParts.length) {
        const metaP = document.createElement("p");
        metaP.className = "withheld-vlm-meta";
        metaP.textContent = metaParts.join(" · ");
        li.appendChild(metaP);
      }

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "withheld-vlm-add-btn";
      btn.dataset.withheldVlmAdd = "true";
      btn.dataset.vlmIndex = String(idx);
      btn.dataset.name = name;
      btn.dataset.type = String(item.type || "Medication");
      btn.dataset.dosage = String(item.dosage || "N/A");
      btn.dataset.frequency = String(item.frequency || "Refer to prescription");
      btn.dataset.duration = String(item.duration || "N/A");
      btn.setAttribute("aria-label", `Add withheld Vision-only read ${name} to review`);
      btn.textContent = "Add to review";
      li.appendChild(btn);

      listEl.appendChild(li);
    });
    initWithheldVlmRestore(panel);
  }

  let livePreviewRunner = null;

  function initWithheldVlmRestore(root) {
    const scope = root || document;
    scope.querySelectorAll("[data-withheld-vlm-add]").forEach((button) => {
      if (button.dataset.withheldBound === "true") return;
      button.dataset.withheldBound = "true";
      button.addEventListener("click", () => {
        if (button.disabled || button.dataset.added === "true") return;
        const container = document.getElementById("review-medications");
        if (!container) return;
        const vlmIdx = Number.parseInt(button.dataset.vlmIndex || "", 10);
        if (!Number.isInteger(vlmIdx) || vlmIdx < 0) return;

        const existingCount = container.querySelectorAll("[data-medication-index]").length;
        const item = {
          name: button.dataset.name || "",
          type: button.dataset.type || "Medication",
          dosage: button.dataset.dosage || "N/A",
          frequency: button.dataset.frequency || "Refer to prescription",
          duration: button.dataset.duration || "N/A",
        };
        const fieldset = buildReviewMedicationFieldset(existingCount, item, vlmIdx);
        container.appendChild(fieldset);

        if (typeof container._bindReviewInputs === "function") {
          container._bindReviewInputs(fieldset);
        }

        button.disabled = true;
        button.dataset.added = "true";
        button.setAttribute("aria-pressed", "true");
        button.classList.add("is-added");
        button.textContent = "Added";

        const statusNode = document.getElementById("withheld-vlm-status");
        if (statusNode) {
          statusNode.textContent = `Added ${item.name || "medication"} to review. Verify details and save corrections.`;
        }

        if (typeof livePreviewRunner === "function") {
          livePreviewRunner();
        }
      });
    });
  }

  function applyLiveReviewResult(payload) {
    if (!payload || typeof payload !== "object") return;
    if (Array.isArray(payload.duplicate_salt_warnings)) {
      renderDuplicateSaltBanner(payload.duplicate_salt_warnings);
    }
    const meds = Array.isArray(payload.medications) ? payload.medications : [];
    const tbody = document.querySelector("[data-med-table-body]");
    if (tbody && meds.length) {
      const emptyCell = tbody.querySelector('td[colspan="6"]');
      if (emptyCell && emptyCell.parentElement) {
        emptyCell.parentElement.remove();
      }
    }
    const countText = document.querySelector("[data-med-count-text]");
    if (countText) {
      countText.textContent = `${meds.length} medication${meds.length === 1 ? "" : "s"} identified`;
    }
    meds.forEach((med, idx) => {
      if (!med || typeof med !== "object") return;
      let row = document.querySelector(`tr[data-med-index="${idx}"]`);
      if (!row && tbody) {
        row = buildMedicineTableRow(idx, med);
        tbody.appendChild(row);
      }
      if (row) {
        const setNodeText = (selector, value, fallback) => {
          const el = row.querySelector(selector);
          if (el) el.textContent = value && String(value).trim() ? String(value) : fallback;
        };
        setNodeText("[data-live-name]", med.name, "Unknown medication");
        setNodeText("[data-live-type]", med.type, "Medication");
        setNodeText("[data-live-composition]", med.composition, "—");
        setNodeText("[data-live-dosage]", med.dosage, "N/A");
        setNodeText("[data-live-frequency]", med.frequency, "N/A");
        setNodeText("[data-live-duration]", med.duration, "N/A");
        setNodeText("[data-live-insight]", med.insight, "—");

        const needsReview = row.querySelector("[data-live-needs-review]");
        if (needsReview) needsReview.hidden = !med.requires_review;

        const ocrSourceHost = row.querySelector("[data-live-ocr-source]");
        if (ocrSourceHost) {
          ocrSourceHost.replaceChildren();
          const rawName = med.raw_extracted_name ? String(med.raw_extracted_name).trim() : "";
          const showOcrText =
            rawName &&
            ["fuzzy_ocr", "fuzzy_ground", "ambiguous_fuzzy"].includes(String(med.match_method || "")) &&
            rawName !== String(med.name || "").trim();
          if (showOcrText) {
            const note = document.createElement("div");
            note.className = "mt-1 text-[10px] text-slate-600";
            note.textContent = `OCR text: ${rawName}`;
            ocrSourceHost.appendChild(note);
          }
        }

        const matchBadgeHost = row.querySelector("[data-live-match-badge]");
        if (matchBadgeHost) {
          matchBadgeHost.replaceChildren();
          if (med.match_method === "ambiguous_fuzzy") {
            const pill = document.createElement("div");
            pill.className = "ambiguous-badge";
            pill.textContent = "Ambiguous match";
            matchBadgeHost.appendChild(pill);
            const cands = Array.isArray(med.candidate_suggestions) ? med.candidate_suggestions.slice(0, 3) : [];
            const labels = cands
              .map((c) => String((c && (c.name || c.stem)) || "").trim())
              .filter(Boolean);
            if (labels.length) {
              const hint = document.createElement("div");
              hint.className = "ambiguous-candidates-hint";
              hint.textContent = `Candidates: ${labels.join(", ")}`;
              matchBadgeHost.appendChild(hint);
            }
          }
        }

        const lasaHost = row.querySelector("[data-live-lasa]");
        if (lasaHost) {
          lasaHost.replaceChildren();
          const badge = buildLasaCalloutNode(med);
          if (badge) lasaHost.appendChild(badge);
        }

        const flagsHost = row.querySelector("[data-live-flags]");
        if (flagsHost) {
          flagsHost.replaceChildren();
          safeList(med.dosing_flags).forEach((flag) => {
            const flagEl = document.createElement("div");
            flagEl.className = "dosing-flag-badge";
            flagEl.textContent = flag;
            flagsHost.appendChild(flagEl);
          });
        }

        const sigHost = row.querySelector("[data-live-sig]");
        if (sigHost) {
          sigHost.replaceChildren();
          if (med.sig && typeof med.sig === "object") {
            sigHost.appendChild(buildSigSlotsNode(med.sig, "Daily dosing slots"));
            if (med.sig.timing_label) {
              const pillWrap = document.createElement("div");
              const pill = document.createElement("span");
              const pillCls = med.sig.is_sos || med.sig.is_stat
                ? "sig-pill-sos"
                : med.sig.is_bedtime && med.sig.meal_relation === "any"
                  ? "sig-pill-bedtime"
                  : "sig-pill-meal";
              pill.className = `sig-pill ${pillCls}`;
              pill.textContent = med.sig.timing_label;
              pillWrap.appendChild(pill);
              sigHost.appendChild(pillWrap);
            }
          }
        }

        const unitsHost = row.querySelector("[data-live-units]");
        if (unitsHost) {
          unitsHost.replaceChildren();
          const unitsEl = buildUnitsNode(med.sig);
          if (unitsEl) unitsHost.appendChild(unitsEl);
        }
      }

      const preview = document.querySelector(`[data-live-preview="${idx}"]`);
      if (preview) {
        preview.replaceChildren();
        if (med.sig && typeof med.sig === "object") {
          preview.appendChild(buildSigSlotsNode(med.sig, "Live dosing slots"));
          const unitsEl = buildUnitsNode(med.sig);
          if (unitsEl) preview.appendChild(unitsEl);
        }
        const lasaEl = buildLasaCalloutNode(med);
        if (lasaEl) preview.appendChild(lasaEl);
        safeList(med.dosing_flags).forEach((flag) => {
          const flagEl = document.createElement("div");
          flagEl.className = "dosing-flag-badge";
          flagEl.textContent = flag;
          preview.appendChild(flagEl);
        });
      }

      const candPanel = document.querySelector(`[data-candidate-panel="${idx}"]`);
      if (candPanel) {
        const titleEl = candPanel.querySelector("[data-candidate-title]");
        const metaEl = candPanel.querySelector("[data-candidate-meta]");
        const listEl = candPanel.querySelector("[data-candidate-list]");
        const statusEl = candPanel.querySelector("[data-candidate-status]");
        const medNumber = candPanel.dataset.medNumber || String(idx + 1);
        const suggestions = Array.isArray(med.candidate_suggestions)
          ? med.candidate_suggestions.filter((c) => c && (c.name || c.stem))
          : [];
        const isAmbiguous = med.match_method === "ambiguous_fuzzy" && suggestions.length > 0;
        const lastPicked = (candPanel.dataset.lastPicked || "").trim();
        const currentName = String(med.name || "").trim();

        if (isAmbiguous) {
          candPanel.hidden = false;
          candPanel.classList.remove("is-resolved");
          if (titleEl) titleEl.hidden = false;
          if (metaEl) {
            const rawName = med.raw_extracted_name ? String(med.raw_extracted_name).trim() : "";
            const showMeta = Boolean(rawName && rawName !== currentName);
            metaEl.hidden = !showMeta;
            metaEl.textContent = showMeta ? `OCR read: ${rawName}` : "";
          }
          if (listEl) {
            listEl.replaceChildren();
            suggestions.forEach((cand) => {
              const chip = buildCandidateChip(idx, medNumber, cand, lastPicked);
              if (chip) listEl.appendChild(chip);
            });
            initCandidateSelection(listEl);
          }
          if (statusEl && (!lastPicked || lastPicked.toLowerCase() !== currentName.toLowerCase())) {
            statusEl.textContent = "";
          }
        } else if (lastPicked && lastPicked.toLowerCase() === currentName.toLowerCase()) {
          candPanel.hidden = false;
          candPanel.classList.add("is-resolved");
          if (titleEl) titleEl.hidden = true;
          if (metaEl) {
            metaEl.hidden = true;
            metaEl.textContent = "";
          }
          if (listEl) listEl.replaceChildren();
          if (statusEl) {
            const methodNote = med.match_method === "exact"
              ? " — exact match verified"
              : med.match_method && med.match_method !== "unmatched"
                ? ` — ${med.match_method.replace(/_/g, " ")}`
                : "";
            statusEl.textContent = `Applied candidate: ${currentName}${methodNote}. Ready to save.`;
          }
        } else {
          candPanel.hidden = true;
          candPanel.classList.remove("is-resolved");
          delete candPanel.dataset.lastPicked;
          if (titleEl) titleEl.hidden = true;
          if (metaEl) {
            metaEl.hidden = true;
            metaEl.textContent = "";
          }
          if (listEl) listEl.replaceChildren();
          if (statusEl) statusEl.textContent = "";
        }
      }
    });

    document.dispatchEvent(new CustomEvent("simpliscribe:review-preview", { detail: payload }));
  }

  function initLiveReviewPreview(root) {
    const scope = root || document;
    const panel = scope.getElementById ? scope.getElementById("human-review-panel") : document.getElementById("human-review-panel");
    const container = document.getElementById("review-medications");
    if (!panel || !container || container.dataset.livePreviewBound === "true") return;
    const analysisId = panel.dataset.analysisId;
    const csrfToken = panel.dataset.csrfToken || "";
    if (!analysisId) return;

    container.dataset.livePreviewBound = "true";
    let debounceTimer = null;
    let activeController = null;

    async function runPreview() {
      if (activeController) activeController.abort();
      activeController = new AbortController();
      const medications = collectReviewMedications(container);
      try {
        const response = await fetch(`/api/analyses/${encodeURIComponent(analysisId)}/preview-review`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": csrfToken,
          },
          body: JSON.stringify({ medications }),
          signal: activeController.signal,
        });
        if (!response.ok) return;
        const payload = await response.json();
        applyLiveReviewResult(payload);
      } catch (err) {
        if (err && err.name === "AbortError") return;
      }
    }

    function schedulePreview() {
      window.clearTimeout(debounceTimer);
      debounceTimer = window.setTimeout(runPreview, 250);
    }

    function bindReviewInputs(scopeEl) {
      (scopeEl || container).querySelectorAll("input[data-field]").forEach((input) => {
        if (input.dataset.previewInputBound === "true") return;
        input.dataset.previewInputBound = "true";
        if (input.dataset.field === "name") {
          input.addEventListener("input", () => {
            const fieldset = input.closest("fieldset[data-medication-index]");
            if (!fieldset) return;
            const medIdx = fieldset.dataset.medicationIndex;
            const candPanel = fieldset.querySelector(`[data-candidate-panel="${medIdx}"]`);
            if (
              candPanel &&
              candPanel.dataset.lastPicked &&
              candPanel.dataset.lastPicked.trim().toLowerCase() !== input.value.trim().toLowerCase()
            ) {
              delete candPanel.dataset.lastPicked;
              candPanel.classList.remove("is-resolved");
              const statusEl = candPanel.querySelector("[data-candidate-status]");
              if (statusEl) statusEl.textContent = "";
            }
          });
        }
        input.addEventListener("input", schedulePreview);
        input.addEventListener("change", schedulePreview);
      });
    }

    container._bindReviewInputs = bindReviewInputs;
    livePreviewRunner = () => {
      window.clearTimeout(debounceTimer);
      return runPreview();
    };
    bindReviewInputs(container);
  }

  function syncHeaderHeight() {
    if (typeof document === "undefined" || !document.documentElement) return;
    const header = document.querySelector("header");
    if (!header) {
      document.documentElement.style.setProperty("--header-h", "4.25rem");
      return;
    }
    const height = header.getBoundingClientRect().height;
    if (Number.isFinite(height) && height > 0) {
      document.documentElement.style.setProperty("--header-h", `${Math.ceil(height)}px`);
    } else {
      document.documentElement.style.setProperty("--header-h", "4.25rem");
    }
  }

  function unlockPatientScheduleButton(printUrl) {
    const control = document.getElementById("patient-schedule-btn");
    if (!control) return null;
    const targetUrl = String(printUrl || control.dataset.printUrl || "").trim();
    if (!targetUrl) return control;

    const hint = document.getElementById("patient-schedule-hint");
    if (control.tagName === "A") {
      control.href = targetUrl;
      control.dataset.printUrl = targetUrl;
      control.classList.remove("opacity-60");
      control.removeAttribute("aria-disabled");
      control.removeAttribute("aria-describedby");
      control.removeAttribute("title");
      if (hint) hint.hidden = true;
      return control;
    }

    const link = document.createElement("a");
    link.id = "patient-schedule-btn";
    link.href = targetUrl;
    link.dataset.printUrl = targetUrl;
    link.className = "action-btn action-btn-primary";
    const icon = document.createElement("span");
    icon.className = "material-symbols-outlined text-base";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = "print";
    link.appendChild(icon);
    link.appendChild(document.createTextNode("Patient Schedule"));
    control.replaceWith(link);
    if (hint) hint.hidden = true;
    return link;
  }

  if (typeof document !== "undefined") {
    const initAll = () => {
      syncHeaderHeight();
      initConsensusResolution(document);
      initCandidateSelection(document);
      initLiveReviewPreview(document);
      initWithheldVlmRestore(document);
      if (typeof window !== "undefined") {
        window.addEventListener("resize", syncHeaderHeight, { passive: true });
      }
      if (typeof ResizeObserver === "function") {
        const header = document.querySelector("header");
        if (header) {
          const observer = new ResizeObserver(() => syncHeaderHeight());
          observer.observe(header);
        }
      }
    };
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", initAll);
    } else {
      initAll();
    }
  }

  global.SimpliScribeUI = {
    safeList,
    setText,
    renderChips,
    formatPackAndManufacturer,
    pipelineSummary,
    showBanner,
    errorMessage,
    collectReviewMedications,
    initConsensusResolution,
    initCandidateSelection,
    initWithheldVlmRestore,
    syncWithheldVlmPanel,
    applyLiveReviewResult,
    initLiveReviewPreview,
    syncHeaderHeight,
    unlockPatientScheduleButton,
  };
})(window);
