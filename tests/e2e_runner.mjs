import { spawn, spawnSync } from "node:child_process";
import { createServer } from "node:net";
import { closeSync, existsSync, mkdirSync, mkdtempSync, openSync, readFileSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { randomBytes, randomUUID } from "node:crypto";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const tempRoot = join(root, "tmp");
mkdirSync(tempRoot, { recursive: true });
const tempDir = mkdtempSync(join(tempRoot, "e2e-checkpoint-"));
const dbPath = join(tempDir, "e2e.sqlite");
const storageDir = join(tempDir, "prescriptions");
const uploadsDir = join(tempDir, "uploads");
const scanPath = join(tempDir, "e2e_rx_scan.png");
const logPath = join(tempDir, "uvicorn.log");
const sessionSecret = randomBytes(32).toString("hex");
const python = process.env.SIMPLISCRIBE_PYTHON || (
  process.platform === "win32"
    ? (existsSync(join(root, ".venv-windows-rc", "Scripts", "python.exe"))
        ? join(root, ".venv-windows-rc", "Scripts", "python.exe")
        : existsSync(join(root, ".venv", "Scripts", "python.exe"))
          ? join(root, ".venv", "Scripts", "python.exe")
          : "python")
    : existsSync(join(root, ".venv", "bin", "python"))
      ? join(root, ".venv", "bin", "python")
      : "python3"
);
const databasePath = dbPath.replace(/\\/g, "/");
const databaseUrl = "sqlite:///" + databasePath;
const port = await freePort();
const baseUrl = "http://127.0.0.1:" + port;
const email = "e2e-" + randomUUID() + "@example.test";
const password = randomBytes(24).toString("hex");

const env = {
  ...process.env,
  APP_ENV: "development",
  AUTH_REQUIRED: "true",
  SESSION_SECRET: sessionSecret,
  DATABASE_URL: databaseUrl,
  PRESCRIPTION_STORAGE_DIR: storageDir,
  INFERENCE_PROVIDER: "fallback",
  CONSENSUS_MODE: "ocr_only",
  PYTHONPATH: [root, process.env.PYTHONPATH || ""].filter(Boolean).join(process.platform === "win32" ? ";" : ":"),
  ADMIN_EMAIL: email,
  ADMIN_PASSWORD: password,
  E2E_EMAIL: email,
  E2E_PASSWORD: password,
  E2E_SCAN_PNG: scanPath,
  SIMPLISCRIBE_BASE_URL: baseUrl,
};

let server = null;
let logDescriptor = null;
let exitCode = 1;

try {
  mkdirSync(storageDir, { recursive: true });
  mkdirSync(uploadsDir, { recursive: true });

  const migrated = spawnSync(python, ["-m", "alembic", "upgrade", "head"], {
    cwd: root,
    env,
    encoding: "utf8",
  });
  if (migrated.error || migrated.status !== 0) {
    throw new Error("Could not migrate E2E database: " + (migrated.stderr || migrated.error || migrated.status));
  }

  const genScript = [
    "from pathlib import Path",
    "from PIL import Image",
    "from scripts.generate_eval_scans import SCAN_TEMPLATES, render_scan_image",
    "arr = render_scan_image(SCAN_TEMPLATES[0], seed=42, index=0)",
    `Image.fromarray(arr).save(Path(${JSON.stringify(scanPath)}), format='PNG')`,
  ].join("; ");
  const generated = spawnSync(python, ["-c", genScript], {
    cwd: root,
    env,
    encoding: "utf8",
  });
  if (generated.error || generated.status !== 0 || !existsSync(scanPath)) {
    throw new Error("Could not generate synthetic E2E PNG: " + (generated.stderr || generated.error || generated.status));
  }

  logDescriptor = openSync(logPath, "w");
  server = spawn(python, [
    "-m",
    "uvicorn",
    "app:app",
    "--host",
    "127.0.0.1",
    "--port",
    String(port),
    "--no-access-log",
  ], {
    cwd: root,
    env,
    stdio: ["ignore", logDescriptor, logDescriptor],
  });

  await waitForHealth(server, baseUrl, logPath);
  console.log("E2E fixture ready: isolated SQLite DB, bootstrap admin, real RapidOCR app.");

  const cliPath = join(root, "node_modules", "playwright", "cli.js");
  if (!existsSync(cliPath)) {
    throw new Error("Playwright is missing; install the repository lockfile dependencies first.");
  }
  const run = spawnSync(process.execPath, [
    cliPath,
    "test",
    "tests/e2e.spec.mjs",
    ...process.argv.slice(2),
  ], {
    cwd: root,
    env,
    stdio: "inherit",
  });
  if (run.error) throw run.error;
  exitCode = run.status ?? 1;
} catch (error) {
  console.error(error instanceof Error ? error.stack : String(error));
  exitCode = 1;
} finally {
  if (exitCode !== 0 && existsSync(logPath)) {
    console.error("E2E server log:\n" + readFileSync(logPath, "utf8"));
  }
  if (server && server.exitCode === null) {
    server.kill();
    await Promise.race([
      new Promise((resolveExit) => server.once("exit", resolveExit)),
      delay(3000),
    ]);
    if (server.exitCode === null && process.platform === "win32") {
      spawnSync("taskkill.exe", ["/PID", String(server.pid), "/T", "/F"], { stdio: "ignore" });
    }
  }
  if (logDescriptor !== null) closeSync(logDescriptor);
  for (let attempt = 0; attempt < 16; attempt += 1) {
    try {
      rmSync(tempDir, { recursive: true, force: true });
      break;
    } catch (error) {
      if (attempt === 15) {
        console.error("Could not remove temporary E2E fixture: " + String(error));
        exitCode = 1;
      }
      await delay(250);
    }
  }
  console.log("E2E fixture cleanup complete.");
}
process.exitCode = exitCode;

async function freePort() {
  const serverSocket = createServer();
  await new Promise((resolveListen, reject) => {
    serverSocket.once("error", reject);
    serverSocket.listen(0, "127.0.0.1", resolveListen);
  });
  const address = serverSocket.address();
  const available = address.port;
  await new Promise((resolveClose) => serverSocket.close(resolveClose));
  return available;
}

async function waitForHealth(child, url, serverLog) {
  for (let attempt = 0; attempt < 240; attempt += 1) {
    if (child.exitCode !== null) break;
    try {
      const response = await fetch(url + "/api/health", { signal: AbortSignal.timeout(1000) });
      if (response.ok) return;
    } catch {
      // The app is still starting.
    }
    await delay(250);
  }
  const log = existsSync(serverLog) ? readFileSync(serverLog, "utf8") : "";
  throw new Error("E2E app did not become ready within 60 seconds. Server log:\n" + log);
}

function delay(milliseconds) {
  return new Promise((resolveDelay) => setTimeout(resolveDelay, milliseconds));
}
