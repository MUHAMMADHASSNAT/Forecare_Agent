import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" lets the same build work at a domain root and under /repo-name/ on GitHub Pages.
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { proxy: { "/api": "http://localhost:8000" } },
});
