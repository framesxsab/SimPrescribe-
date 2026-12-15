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

  function applyLiveReviewResult(payload) {
    if (!payload || typeof payload !== "object") return;
    if (Array.isArray(payload.duplicate_salt_warnings)) {
      renderDuplicateSaltBanner(payload.duplicate_salt_warnings);
    }
    const meds = Array.isArray(payload.medications) ? payload.medications : [];
    meds.forEach((med, idx) => {
      if (!med || typeof med !== "object") return;
      const row = document.querySelector(`tr[data-med-index="${idx}"]`);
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
      const medications = [...container.querySelectorAll("[data-medication-index]")].map((group) => {
        const result = {};
        group.querySelectorAll("[data-field]").forEach((input) => {
          result[input.dataset.field] = input.value;
        });
        return result;
      });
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

    container.querySelectorAll("input[data-field]").forEach((input) => {
      input.addEventListener("input", schedulePreview);
      input.addEventListener("change", schedulePreview);
    });
  }

  if (typeof document !== "undefined") {
    const initAll = () => {
      initConsensusResolution(document);
      initLiveReviewPreview(document);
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
    initConsensusResolution,
    applyLiveReviewResult,
    initLiveReviewPreview,
  };
})(window);
