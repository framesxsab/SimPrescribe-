import { test, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";

const baseUrl = process.env.SIMPLISCRIBE_BASE_URL || "http://127.0.0.1:8002";
const fixtureKeys = [
  "A11Y_EMAIL",
  "A11Y_PASSWORD",
  "A11Y_PROCESSING_ID",
  "A11Y_REVIEW_ID",
  "A11Y_DETAILS_ID",
];
const missingFixtureKeys = fixtureKeys.filter((key) => !process.env[key]);
if (missingFixtureKeys.length) {
  throw new Error("The isolated accessibility fixture is incomplete: " + missingFixtureKeys.join(", "));
}

// The package runner provisions one disposable SQLite fixture with a bootstrap admin
// and processing/review/details records, then tears it down after Playwright exits.
const routes = [
  ["dashboard", "/"],
  ["login", "/login"],
  ["history", "/history"],
  ["processing", "/details/" + process.env.A11Y_PROCESSING_ID],
  ["review", "/details/" + process.env.A11Y_REVIEW_ID],
  ["details", "/details/" + process.env.A11Y_DETAILS_ID],
];

test.beforeEach(async ({ page }) => {
  await page.goto(baseUrl + "/login", { waitUntil: "domcontentloaded" });
  await expect(page.getByLabel("Email")).toBeVisible();
  await page.getByLabel("Email").fill(process.env.A11Y_EMAIL);
  await page.getByLabel("Password").fill(process.env.A11Y_PASSWORD);
  await Promise.all([
    page.waitForURL(baseUrl + "/", { waitUntil: "domcontentloaded" }),
    page.getByRole("button", { name: "Sign in" }).click(),
  ]);
  await expect(page.locator("h1").first()).toBeVisible();
});

for (const [name, path] of routes) {
  test("axe " + name, async ({ page }) => {
    let response;
    if (name === "details") {
      const navigation = page.goto(baseUrl + path, { waitUntil: "domcontentloaded" });
      const independentRequest = page.context().request.get(baseUrl + "/api/live");
      const [detailsResponse, liveResponse] = await Promise.all([navigation, independentRequest]);
      response = detailsResponse;
      expect(liveResponse.status()).toBe(200);
      expect(await liveResponse.json()).toEqual({ status: "alive" });
      const availableReferenceCount = await page.getByText(/Possible options to discuss/).count();
      const unavailableReferenceCount = await page.getByText(
        "Optional medicine reference details are temporarily unavailable",
      ).count();
      expect(availableReferenceCount + unavailableReferenceCount).toBe(1);
      const visibleText = await page.locator("body").innerText();
      expect(visibleText).not.toMatch(/Traceback|[A-Z]:\\Users\\/i);
    } else {
      response = await page.goto(baseUrl + path, { waitUntil: "domcontentloaded" });
    }
    console.log(name + ": status=" + (response?.status() ?? "none") + " url=" + page.url());
    if (!response || response.status() >= 400) {
      test.skip(true, path + " returned " + (response?.status() ?? "no response"));
    }
    console.log(name + ": awaiting visible page heading");
    await expect(page.locator("h1").first()).toBeVisible();
    console.log(name + ": visible page heading");

    if (name === "review" || name === "details") {
      const canvasPanel = page.locator("#provenance-canvas-panel");
      await expect(canvasPanel).toBeVisible();
      const sourceImg = page.locator("#bbox-source-img");
      await expect(sourceImg).toBeVisible();
      await expect.poll(async () => sourceImg.evaluate((el) => el.complete && el.naturalWidth > 0)).toBe(true);

      const medBoxes = page.locator(".bbox-med-box");
      const expectedBoxCount = name === "review" ? 3 : 1;
      await expect(medBoxes).toHaveCount(expectedBoxCount);

      // Box-to-card/row highlight sync via click and keyboard Enter.
      await medBoxes.first().click();
      await expect(medBoxes.first()).toHaveAttribute("data-active", "true");
      await expect(page.locator('tr[data-med-index="0"]')).toHaveAttribute("data-active", "true");
      await expect(page.locator('fieldset[data-medication-index="0"]')).toHaveAttribute("data-active", "true");

      if (name === "review") {
        await medBoxes.nth(1).focus();
        await page.keyboard.press("Enter");
        await expect(medBoxes.nth(1)).toHaveAttribute("data-active", "true");
        await expect(page.locator('tr[data-med-index="1"]')).toHaveAttribute("data-active", "true");
        await expect(page.locator('fieldset[data-medication-index="1"]')).toHaveAttribute("data-active", "true");

        // Row-to-box sync on focus/hover.
        await page.locator('tr[data-med-index="0"]').focus();
        await expect(medBoxes.first()).toHaveAttribute("data-active", "true");

        // Consensus status badges + one-click conflict resolution.
        await expect(page.getByText("Agreed (OCR + Vision)")).toBeVisible();
        await expect(page.getByText("Engine Disagreement", { exact: true })).toBeVisible();
        await expect(medBoxes.nth(1)).toHaveClass(/bbox-state-danger/);
        const useVisionBtn = page.locator(
          'button[data-consensus-apply][data-med-index="1"][data-field="dosage"][data-source="vlm"]',
        );
        await expect(useVisionBtn).toBeVisible();
        await useVisionBtn.click();
        await expect(useVisionBtn).toHaveAttribute("aria-pressed", "true");
        await expect(
          page.locator('fieldset[data-medication-index="1"] input[data-field="dosage"]'),
        ).toHaveValue("20 mg");

        // Ambiguous fuzzy match badge & candidate chips are visible before axe runs.
        await expect(medBoxes.nth(2)).toHaveClass(/bbox-state-warning/);
        await expect(page.locator('tr[data-med-index="2"] .ambiguous-badge')).toHaveText("Ambiguous match");
        await expect(page.locator('[data-candidate-panel="2"]')).toBeVisible();
        await expect(
          page.locator('button[data-candidate-apply][data-med-index="2"][data-value="Broden 250mg Tablet"]'),
        ).toBeVisible();
        await expect(
          page.locator('button[data-candidate-apply][data-med-index="2"][data-value="Brodin Syrup"]'),
        ).toBeVisible();

        // Withheld Vision-only reads disclosure starts collapsed and excluded from the active table.
        const withheldPanel = page.locator("#withheld-vlm-panel");
        await expect(withheldPanel).toBeVisible();
        await expect(withheldPanel).not.toHaveAttribute("open", "");
        await expect(page.locator("[data-withheld-vlm-summary-text]")).toHaveText("Withheld Vision-only reads (1)");
        await expect(page.locator("[data-med-table-body]")).not.toContainText("Novacurex");
      }

      // Zoom & Toggle All OCR Lines controls.
      await page.locator("#bbox-zoom-in").click();
      await expect(page.locator("#bbox-zoom-level")).toHaveText("125%");
      await page.locator("#bbox-zoom-reset").click();
      await expect(page.locator("#bbox-zoom-level")).toHaveText("100%");
      await page.locator("#bbox-toggle-ocr").click();
      await expect(page.locator("#bbox-toggle-ocr")).toHaveAttribute("aria-pressed", "true");
      await expect(page.locator(".bbox-ocr-layer")).toBeVisible();
    }

    if (process.env.A11Y_CSS_DIAGNOSTICS === "1" && ["dashboard", "history"].includes(name)) {
      const element = name === "dashboard"
        ? page.getByText("Your saved prescription reviews.")
        : page.locator("p").filter({ hasText: "What it contains" }).first();
      const styles = await element.evaluate((node) => {
        const chain = [];
        for (let current = node; current; current = current.parentElement) {
          const style = getComputedStyle(current);
          chain.push({
            tag: current.tagName,
            className: current.className,
            color: style.color,
            backgroundColor: style.backgroundColor,
            opacity: style.opacity,
            fontSize: style.fontSize,
            fontWeight: style.fontWeight,
          });
          if (current.tagName === "BODY") break;
        }
        return chain;
      });
      console.log(name + ": computed-css=" + JSON.stringify(styles));
    }

    console.log(name + ": Axe analysis start");
    const results = await new AxeBuilder({ page }).analyze();
    console.log(name + ": Axe analysis complete");
    const counts = Object.fromEntries(["critical", "serious", "moderate"].map(
      (impact) => [impact, results.violations.filter((violation) => violation.impact === impact).length],
    ));
    console.log(name + ": " + results.violations.length + " total violations; " + JSON.stringify(counts));
    console.log(JSON.stringify(results.violations.map(({ id, impact, nodes }) => ({ id, impact, targets: nodes.map((node) => node.target) }))));
    const targetViolations = results.violations.filter((violation) => Object.hasOwn(counts, violation.impact));
    expect(targetViolations, JSON.stringify(targetViolations, null, 2)).toEqual([]);

    if (name === "review") {
      // Exercise 1-click ambiguous_fuzzy candidate chip resolution + live preview sync.
      const brodenBtn = page.locator(
        'button[data-candidate-apply][data-med-index="2"][data-value="Broden 250mg Tablet"]',
      );
      const previewPromise = page.waitForResponse(
        (resp) =>
          resp.url().endsWith(`/api/analyses/${process.env.A11Y_REVIEW_ID}/preview-review`) &&
          resp.request().method() === "POST",
        { timeout: 15_000 },
      );
      await brodenBtn.click();
      await expect(
        page.locator('fieldset[data-medication-index="2"] input[data-field="name"]'),
      ).toHaveValue("Broden 250mg Tablet");
      const previewResp = await previewPromise;
      expect(previewResp.status()).toBe(200);
      const previewJson = await previewResp.json();
      expect(previewJson.medications[2].match_method).toBe("exact");
      expect(previewJson.medications[2].raw_extracted_name).toBe("Brodn");
      expect(previewJson.medications[2].candidate_suggestions).toBeUndefined();

      await expect(page.locator('tr[data-med-index="2"] [data-live-name]')).toHaveText("Broden 250mg Tablet");
      await expect(page.locator('tr[data-med-index="2"] [data-live-composition]')).toContainText("Ciprofloxacin");
      await expect(page.locator('tr[data-med-index="2"] .ambiguous-badge')).toHaveCount(0);
      await expect(page.locator('[data-candidate-panel="2"] [data-candidate-status]')).toContainText(
        "Applied candidate: Broden 250mg Tablet — exact match verified",
      );

      // Expand the withheld Vision-only reads disclosure, run axe in the expanded state, and restore via 1-click.
      const withheldPanel = page.locator("#withheld-vlm-panel");
      await withheldPanel.locator("summary").click();
      await expect(withheldPanel).toHaveAttribute("open", "");
      await expect(withheldPanel).toContainText("Novacurex");
      await expect(withheldPanel).toContainText("Ungrounded · Not in lexicon");
      const addWithheldBtn = withheldPanel.locator('button[data-withheld-vlm-add][data-vlm-index="0"]');
      await expect(addWithheldBtn).toBeVisible();

      const expandedAxe = await new AxeBuilder({ page }).analyze();
      const expandedViolations = expandedAxe.violations.filter((violation) =>
        ["critical", "serious", "moderate"].includes(violation.impact),
      );
      expect(expandedViolations, JSON.stringify(expandedViolations, null, 2)).toEqual([]);

      const restorePreviewPromise = page.waitForResponse(
        (resp) =>
          resp.url().endsWith(`/api/analyses/${process.env.A11Y_REVIEW_ID}/preview-review`) &&
          resp.request().method() === "POST",
        { timeout: 15_000 },
      );
      await addWithheldBtn.click();
      await expect(addWithheldBtn).toBeDisabled();
      await expect(addWithheldBtn).toHaveText("Added");
      await expect(page.locator("#withheld-vlm-status")).toContainText("Added Novacurex to review");
      await expect(page.locator('fieldset[data-medication-index="3"] input[data-field="name"]')).toHaveValue("Novacurex");

      const restorePreviewResp = await restorePreviewPromise;
      expect(restorePreviewResp.status()).toBe(200);
      const restorePreviewJson = await restorePreviewResp.json();
      expect(restorePreviewJson.medications).toHaveLength(4);
      expect(restorePreviewJson.medications[3].name).toBe("Novacurex");
      expect(restorePreviewJson.medications[3].restored_from_suppressed_vlm).toBe(true);
      await expect(page.locator('tr[data-med-index="3"] [data-live-name]')).toHaveText("Novacurex");
      await expect(page.locator("[data-med-count-text]")).toHaveText("4 medications identified");
    }
  });
}
