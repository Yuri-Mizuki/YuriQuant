import fs from "node:fs";
import path from "node:path";
import { defineConfig, Plugin } from "vite";
import react from "@vitejs/plugin-react";

/** 开发态直接把 /data/* 映射到 ../reports/site/data/ */
function mountReportData(): Plugin {
  const dataDir = path.resolve(__dirname, "../reports/site/data");
  return {
    name: "mount-report-data",
    configureServer(server) {
      server.middlewares.use("/data", (req, res, next) => {
        const rel = decodeURIComponent((req.url || "/").split("?")[0]).replace(/^\/+/, "");
        const target = path.resolve(dataDir, rel);
        if (!target.startsWith(dataDir) || !fs.existsSync(target) || !fs.statSync(target).isFile()) {
          return next();
        }
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        fs.createReadStream(target).pipe(res);
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), mountReportData()],
  build: {
    outDir: "dist",
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
  },
});
