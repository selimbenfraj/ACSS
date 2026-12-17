import { expect, test } from "@playwright/test";

const monitoringKey = "chapter42-e2e-synthetic-monitoring-key";
const syntheticTicket = "Synthetic test ticket: request access to a fictional demo account.";

test("loads the application and navigates between the main pages", async ({ page }) => {
  const initialMonitoring = Promise.all(["summary", "models", "predictions"].map((name) =>
    page.waitForResponse((response) => response.url().includes(`/api/v1/monitoring/${name}`)),
  ));
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Good to see you" })).toBeVisible();
  await initialMonitoring;
  await expect(page.getByText("Monitoring summary unavailable")).toBeVisible();
  await page.getByRole("link", { name: "Classify ticket" }).click();
  await expect(page.getByRole("heading", { name: "Classify a ticket" })).toBeVisible();
  await page.getByRole("link", { name: "System health" }).click();
  await expect(page.getByRole("heading", { name: "System health" })).toBeVisible();
});

test("classifies a synthetic ticket through the running FastAPI backend", async ({ page }) => {
  await page.goto("/classification");
  await page.getByLabel("Ticket text").fill(syntheticTicket);
  await page.getByRole("button", { name: "Classify ticket" }).click();

  await expect(page.getByText("CLASSIFICATION COMPLETE")).toBeVisible();
  await expect(page.getByText("Incident", { exact: true })).toBeVisible();
  await expect(page.getByText("50.0%")).toBeVisible();
  await expect(page.getByText(/Development-only dummy: this prediction and confidence value are fictitious/)).toBeVisible();
  await expect(page.getByText("acss-synthetic-dummy · 0.0.0-dummy")).toBeVisible();
});

test("presents a safe classification API error", async ({ page }) => {
  await page.route("**/api/v1/ai/classify", (route) => route.fulfill({
    status: 503,
    contentType: "application/json",
    body: JSON.stringify({ detail: "Classifier is unavailable" }),
  }));
  await page.goto("/classification");
  await page.getByLabel("Ticket text").fill(syntheticTicket);
  await page.getByRole("button", { name: "Classify ticket" }).click();
  await expect(page.getByRole("alert")).toContainText("Classification is currently unavailable");
  await expect(page.getByText("Classifier is unavailable", { exact: true })).toHaveCount(0);
});

test("reports an unavailable backend without crashing the system page", async ({ page }) => {
  await page.route("**/health/live", (route) => route.abort("failed"));
  await page.route("**/ready", (route) => route.abort("failed"));
  const unavailableRequests = Promise.all(["/health/live", "/ready"].map((path) =>
    page.waitForEvent("requestfailed", (request) => request.url().includes(path)),
  ));
  const monitoringHealth = page.waitForResponse((response) => response.url().includes("/api/v1/monitoring/health"));
  await page.goto("/system");
  await Promise.all([unavailableRequests, monitoringHealth]);
  await expect(page.getByRole("heading", { name: "System health" })).toBeVisible();
  await expect(page.getByText("unavailable", { exact: true }).first()).toBeVisible();
});

test("explains missing monitoring credentials using the real protected endpoint", async ({ page }) => {
  await page.goto("/monitoring");
  await expect(page.getByText("Monitoring access required")).toBeVisible();
  await expect(page.getByText(/HTTP 401\/403/)).toBeVisible();
  await expect(page.getByText("Latency aggregates are unavailable.")).toBeVisible();
  await expect(page.getByText("Error aggregates are unavailable.")).toBeVisible();
  await expect(page.getByText("Model monitoring is unavailable.")).toBeVisible();
  await expect(page.getByText("Request aggregates are unavailable.")).toBeVisible();
});

test("keeps the monitoring key in memory and renders an empty authenticated dashboard", async ({ page }) => {
  const seenHeaders: string[] = [];
  await page.route("**/api/v1/monitoring/**", async (route) => {
    seenHeaders.push(route.request().headers()["x-acss-monitoring-key"] ?? "");
    const pathname = new URL(route.request().url()).pathname;
    const body = pathname.endsWith("/summary")
      ? {
          counter_scope: "process_local", started_at: "2026-01-01T00:00:00Z", uptime_seconds: 0,
          total_requests: 0, successful_requests: 0, failed_requests: 0, error_rate: 0,
          requests_by_status: {}, errors_by_type: {}, errors_by_endpoint: {}, average_latency_ms: null,
          p50_latency_ms: null, p95_latency_ms: null, p99_latency_ms: null, latency_window_seconds: 900,
          latency_observations: 0, model_load_status: "not_loaded", model_loads_total: 0,
          model_load_failures: 0, model_load_duration_ms: null, active_model: null,
          storage_available: true, storage_status: "available", persistence_dropped_events: 0,
          storage_errors: 0, pending_persistence_events: 0, models: [],
        }
      : pathname.endsWith("/models")
        ? { items: [], active_model_name: null, active_model_version: null }
        : { items: [], timeline: [] };
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });

  await page.goto("/settings");
  await page.getByLabel("Monitoring API key").fill(monitoringKey);
  await page.getByRole("button", { name: "Apply for session" }).click();
  await page.getByRole("link", { name: "Overview" }).click();
  await expect(page.getByText("No prediction activity yet")).toBeVisible();
  await expect(page.getByText("No class aggregates yet")).toBeVisible();
  expect(seenHeaders.length).toBeGreaterThan(0);
  expect(seenHeaders.every((value) => value === monitoringKey)).toBe(true);
  expect(await page.evaluate(() => localStorage.length + sessionStorage.length)).toBe(0);
});

test("handles a monitoring 403 response as an authorization error", async ({ page }) => {
  await page.route("**/api/v1/monitoring/models**", (route) => route.fulfill({
    status: 403,
    contentType: "application/json",
    body: JSON.stringify({ detail: "Forbidden" }),
  }));
  await page.goto("/settings");
  await page.getByLabel("Monitoring API key").fill(monitoringKey);
  await page.getByRole("button", { name: "Apply for session" }).click();
  await page.getByRole("link", { name: "Monitoring" }).click();
  await expect(page.getByText("Monitoring access required")).toBeVisible();
  await expect(page.getByText("Forbidden", { exact: true })).toHaveCount(0);
});

test("shows live and ready status from the running development backend", async ({ page }) => {
  await page.goto("/settings");
  await page.getByLabel("Monitoring API key").fill(monitoringKey);
  await page.getByRole("button", { name: "Apply for session" }).click();
  await page.getByRole("link", { name: "System health" }).click();
  await expect(page.getByText("live", { exact: true })).toBeVisible();
  await expect(page.getByText("ready", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("available", { exact: true })).toBeVisible();
  await expect(page.getByText("Readiness is not production approval.")).toBeVisible();
});
