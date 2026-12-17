import { randomUUID } from "node:crypto";
import { error as consoleError } from "node:console";
import { existsSync } from "node:fs";
import { get } from "node:http";
import { setTimeout as delay } from "node:timers/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import process from "node:process";
import { spawn } from "node:child_process";
import { once } from "node:events";
import net from "node:net";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const frontendDir = path.resolve(scriptDir, "../..");
const repositoryRoot = path.resolve(frontendDir, "..");
const venvPython = path.join(repositoryRoot, ".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
const python = existsSync(venvPython) ? venvPython : (process.platform === "win32" ? "python" : "python3");
const monitoringKey = "chapter42-e2e-synthetic-monitoring-key";
const children = [];

async function freePort() {
  const server = net.createServer();
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const { port } = server.address();
  await new Promise((resolve, reject) => server.close((error) => error ? reject(error) : resolve()));
  return port;
}

function start(command, args, cwd, env) {
  const child = spawn(command, args, { cwd, env, stdio: "inherit", windowsHide: true });
  children.push(child);
  return child;
}

async function waitFor(url, child, name) {
  const deadline = Date.now() + 60_000;
  let lastError = "no response";
  while (Date.now() < deadline) {
    if (child.exitCode !== null) throw new Error(`${name} exited with code ${child.exitCode}`);
    const result = await new Promise((resolve) => {
      const request = get(url, (response) => {
        response.resume();
        resolve({ status: response.statusCode ?? 0 });
      });
      request.setTimeout(1_000, () => request.destroy(new Error("connection timed out")));
      request.on("error", (error) => resolve({ error: error.message }));
    });
    if (result.status >= 200 && result.status < 400) return;
    lastError = result.status ? `HTTP ${result.status}` : result.error;
    await delay(250);
  }
  throw new Error(`${name} did not become ready (${lastError})`);
}

async function stop(child) {
  if (!child || child.exitCode !== null) return;
  child.kill("SIGINT");
  const exited = await Promise.race([once(child, "exit").then(() => true), delay(4_000).then(() => false)]);
  if (!exited && child.exitCode === null) child.kill("SIGTERM");
}

const backendPort = await freePort();
const frontendPort = await freePort();
const backendOrigin = `http://127.0.0.1:${backendPort}`;
const frontendOrigin = `http://127.0.0.1:${frontendPort}`;
const monitoringDb = path.join(tmpdir(), `acss-chapter42-${randomUUID()}.sqlite3`);
let playwrightExitCode = 1;

try {
  const backend = start(python, [
    "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", String(backendPort),
    "--timeout-keep-alive", "1", "--timeout-graceful-shutdown", "2",
  ], repositoryRoot, {
    ...process.env,
    ACSS_ENVIRONMENT: "development",
    ACSS_CLASSIFIER_MODE: "development",
    ACSS_MONITORING_API_KEY: monitoringKey,
    ACSS_MONITORING_DB: monitoringDb,
    ACSS_CORS_ALLOWED_ORIGINS: frontendOrigin,
  });
  await waitFor(`${backendOrigin}/health/live`, backend, "FastAPI backend");

  const frontend = start(process.execPath, [
    path.join(frontendDir, "node_modules", "vite", "bin", "vite.js"),
    "--host", "127.0.0.1", "--port", String(frontendPort), "--strictPort",
  ], frontendDir, { ...process.env, VITE_API_BASE_URL: backendOrigin });
  await waitFor(frontendOrigin, frontend, "Vite frontend");

  const playwright = start(process.execPath, [
    path.join(frontendDir, "node_modules", "playwright", "cli.js"),
    "test", "--config", "playwright.config.ts", ...process.argv.slice(2),
  ], frontendDir, {
    ...process.env,
    ACSS_E2E_BASE_URL: frontendOrigin,
  });
  const [code] = await once(playwright, "exit");
  playwrightExitCode = typeof code === "number" ? code : 1;
} catch (error) {
  consoleError(error instanceof Error ? error.message : "E2E setup failed");
} finally {
  await Promise.all(children.slice(0, 2).reverse().map(stop));
}

process.exitCode = playwrightExitCode;
