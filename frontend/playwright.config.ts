import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./tests/e2e",
  fullyParallel: false,
  forbidOnly: Boolean(process.env.CI),
  retries: 0,
  workers: 1,
  reporter: "list",
  timeout: 30_000,
  expect: { timeout: 7_000 },
  use: {
    ...devices["Desktop Chrome"],
    ...(process.platform === "win32" ? { channel: "chrome" as const } : {}),
    baseURL: process.env.ACSS_E2E_BASE_URL ?? "http://127.0.0.1:5178",
    trace: "retain-on-failure",
  },
});
