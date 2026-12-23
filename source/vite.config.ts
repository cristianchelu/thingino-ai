import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// everything is static; the page lives under /thingino-ai/ on github.io
export default defineConfig({ base: "/thingino-ai/", plugins: [react()], worker: { format: "es" }, server: { host: "127.0.0.1", port: 5191, strictPort: true }, build: { modulePreload: { polyfill: false } } });
