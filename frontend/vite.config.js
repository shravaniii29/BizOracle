import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API runs on its own port (uvicorn, 8000). The proxy keeps the browser on one origin,
// so CORS is not involved. For a deployed build, set VITE_API_BASE to the backend URL.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8000", changeOrigin: false },
    },
  },
  preview: {
    port: 4173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8000", changeOrigin: false },
    },
  },
});
