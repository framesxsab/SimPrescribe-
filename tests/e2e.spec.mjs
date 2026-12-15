import { test, expect } from "@playwright/test";

const baseUrl = process.env.SIMPLISCRIBE_BASE_URL || "http://127.0.0.1:8003";
const email = process.env.E2E_EMAIL;
const password = process.env.E2E_PASSWORD;
const scanPngPath = process.env.E2E_SCAN_PNG;

if (!email || !password || !scanPngPath) {
  throw new Error("The isolated E2E fixture environment is incomplete.");
}

test("full upload-to-confirm RapidOCR workflow in Chromium", async ({ page }) => {
  test.setTimeout(120_000);

  // 1. Sign in as bootstrap admin on /login.
  await page.goto(baseUrl + "/login", { waitUntil: "domcontentloaded" });
  await expect(page.getByLabel("Email")).toBeVisible();
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill(password);
  await Promise.all([
    page.waitForURL(baseUrl + "/", { waitUntil: "domcontentloaded" }),
    page.getByRole("button", { name: "Sign in" }).click(),
  ]);
  await expect(page.locator("h1").first()).toBeVisible();

  // 2. Upload real synthetic prescription PNG via dashboard form.
  const fileInput = page.locator("#prescription_image");
  await fileInput.setInputFiles(scanPngPath);
  const consentBox = page.locator("#processing-consent");
  await consentBox.check();
  const analyzeBtn = page.locator("#analyze-btn");
  await expect(analyzeBtn).toBeEnabled();

  await Promise.all([
    page.waitForURL(/\/details\/[0-9a-f-]+$/i, { timeout: 30_000 }),
    analyzeBtn.click(),
  ]);

  const detailsUrl = new URL(page.url());
  const analysisId = detailsUrl.pathname.split("/").pop();
  expect(analysisId).toBeTruthy();

  // 3. Wait for real RapidOCR + structuring on /details/{id} to transition to review_required.
  await expect(page.locator("#provenance-canvas-panel")).toBeVisible({ timeout: 90_000 });
  await expect(page.locator("#review-medications")).toBeVisible();

  const statusResp = await page.context().request.get(`${baseUrl}/api/analyses/${analysisId}/status`);
  expect(statusResp.status()).toBe(200);
  const statusJson = await statusResp.json();
  expect(statusJson.prescription_state).toBe("review_required");

  // 4. Verify Provenance Canvas renders real bounding boxes and box->card/row sync works.
  const sourceImg = page.locator("#bbox-source-img");
  await expect(sourceImg).toBeVisible();
  await expect.poll(async () => sourceImg.evaluate((el) => el.complete && el.naturalWidth > 0)).toBe(true);

  const medBoxes = page.locator(".bbox-med-box");
  await expect.poll(async () => medBoxes.count()).toBeGreaterThan(0);

  await medBoxes.first().click();
  await expect(medBoxes.first()).toHaveAttribute("data-active", "true");
  await expect(page.locator('tr[data-med-index="0"]')).toHaveAttribute("data-active", "true");
  await expect(page.locator('fieldset[data-medication-index="0"]')).toHaveAttribute("data-active", "true");

  // 5. Edit medication frequency to trigger live re-evaluation, then confirm.
  const freqInput = page.locator('fieldset[data-medication-index="0"] input[data-field="frequency"]');
  await expect(freqInput).toBeVisible();

  const previewPromise = page.waitForResponse(
    (resp) =>
      resp.url().endsWith(`/api/analyses/${analysisId}/preview-review`) &&
      resp.request().method() === "POST",
    { timeout: 15_000 },
  );
  await freqInput.fill("1-1-1 x 5d");
  const previewResp = await previewPromise;
  expect(previewResp.status()).toBe(200);
  const previewJson = await previewResp.json();
  expect(previewJson.medications[0].sig.total_units).toBe(15);

  await expect(page.locator('tr[data-med-index="0"] [data-live-units]')).toContainText("15 units total");
  await expect(page.locator('[data-live-preview="0"]')).toContainText("15 units total");

  const confirmBtn = page.locator('button[data-review-status="confirmed"]');
  await Promise.all([
    page.waitForResponse(
      (resp) =>
        resp.url().endsWith(`/api/analyses/${analysisId}/review`) &&
        resp.request().method() === "PATCH",
      { timeout: 15_000 },
    ),
    confirmBtn.click(),
  ]);
  await expect(page.locator("#review-message")).toContainText("Review saved: confirmed.");

  const postConfirmStatus = await page.context().request.get(`${baseUrl}/api/analyses/${analysisId}/status`);
  expect(postConfirmStatus.status()).toBe(200);
  expect((await postConfirmStatus.json()).prescription_state).toBe("confirmed");

  // 6. Verify PDF report endpoint returns 200 application/pdf with valid PDF bytes.
  const pdfResp = await page.context().request.get(`${baseUrl}/api/analyses/${analysisId}/report.pdf`);
  expect(pdfResp.status()).toBe(200);
  expect(pdfResp.headers()["content-type"]).toContain("application/pdf");
  const pdfBytes = await pdfResp.body();
  expect(pdfBytes.length).toBeGreaterThan(1000);
  expect(pdfBytes.subarray(0, 5).toString("ascii")).toBe("%PDF-");
});
