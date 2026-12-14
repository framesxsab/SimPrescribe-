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

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", () => initConsensusResolution(document));
    } else {
      initConsensusResolution(document);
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
  };
})(window);
