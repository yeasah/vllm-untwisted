// The UI is built into the Python package, so the manager serves it from its own process
// and port (`api/app.py`, `ui_routes`); in development Vite serves it with hot reload and
// passes `/api` -- the event stream included -- through to a running manager.
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const manager = process.env.UNTWISTED_URL ?? "http://127.0.0.1:8080";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: fileURLToPath(new URL("../vllm_untwisted/ui", import.meta.url)),
    emptyOutDir: true,
  },
  server: {
    proxy: { "/api": { target: manager, changeOrigin: true } },
  },
});
