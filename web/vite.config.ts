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
  define: {
    // 构建时间戳：写进侧栏底部，用来判断「浏览器里跑的是不是最新产物」。
    // 本地控制台最容易踩的坑是旧 tab 里驻留的旧 JS，没有这个标记无法自证。
    // 用本地时区，别用 toISOString（会显示 UTC，比北京时间少 8 小时）。
    __BUILD_TIME__: JSON.stringify(
      (() => {
        const d = new Date();
        const p = (n: number) => String(n).padStart(2, "0");
        return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
      })(),
    ),
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
  },
});
