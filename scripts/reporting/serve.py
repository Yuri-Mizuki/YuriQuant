"""YuriQuant 统一前端控制台本地预览服务（零常驻后端、按需即开即关）。

提供两件事：
1. 静态托管构建产物 ``web/dist/`` 与数据目录 ``reports/site/data/``；
2. 点击任意因子时，若 ``reports/site/data/factors/<slug>.json`` 尚未预生成，
   则从 ``reports/factor_board/cache/`` 实时构造并返回（~15ms），免去全量预导出。

用法::

    python -m scripts.reporting.serve              # 默认 http://127.0.0.1:8765
    python -m scripts.reporting.serve --refresh    # 先刷新 JSON 数据再启动
    python -m scripts.reporting.serve --open       # 启动后自动打开浏览器
"""
from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import urllib.parse
import webbrowser
from pathlib import Path

from scripts.reporting.export_site_data import (
    DEFAULT_OUT,
    build_single_factor_detail,
    export_all,
)

ROOT = Path(__file__).resolve().parents[2]
WEB_DIST = ROOT / "web" / "dist"


def _make_handler(dist_dir: Path, data_dir: Path):
    class SiteHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(dist_dir), **kwargs)

        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            rel = urllib.parse.unquote(parsed.path)

            # 1) /data/... 路由到 reports/site/data/（缺失单因子 JSON 时实时构造）
            if rel.startswith("/data/"):
                sub = rel[len("/data/"):].lstrip("/")
                target = (data_dir / sub).resolve()
                if not str(target).startswith(str(data_dir.resolve())):
                    self.send_error(403)
                    return
                if target.is_file():
                    payload = target.read_bytes()
                    self._send_json_bytes(payload)
                    return
                if sub.startswith("factors/") and sub.endswith(".json"):
                    slug = sub[len("factors/"):-len(".json")]
                    if "/" not in slug and "\\" not in slug:
                        detail = build_single_factor_detail(slug)
                        if detail is not None:
                            payload = json.dumps(detail, ensure_ascii=False).encode("utf-8")
                            self._send_json_bytes(payload)
                            return
                self.send_error(404)
                return

            # 2) SPA 前端路由回退到 index.html
            fs_path = (dist_dir / rel.lstrip("/")).resolve()
            if rel != "/" and not fs_path.exists():
                self.path = "/index.html"
            super().do_GET()

        def _send_json_bytes(self, payload: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(payload)

    return SiteHandler


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="启动 YuriQuant 静态前端控制台")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--refresh", action="store_true", help="启动前刷新 JSON 数据")
    ap.add_argument("--open", dest="open_browser", action="store_true",
                    help="启动后自动在浏览器打开")
    args = ap.parse_args(argv)

    if args.refresh or not (DEFAULT_OUT / "overview.json").exists():
        info = export_all(DEFAULT_OUT)
        print(f"已导出数据：{info['n_cards']} 策略 / {info['n_factors']} 因子 ({info['elapsed_s']}s)")

    if not (WEB_DIST / "index.html").exists():
        raise SystemExit(f"前端尚未构建：{WEB_DIST / 'index.html'} 不存在，请先运行 cd web && npm run build")

    handler = _make_handler(WEB_DIST, DEFAULT_OUT)
    socketserver.TCPServer.allow_reuse_address = True
    url = f"http://{args.host}:{args.port}"
    with socketserver.TCPServer((args.host, args.port), handler) as httpd:
        print(f"YuriQuant 控制台已就绪：{url}（Ctrl+C 退出）")
        if args.open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n已停止。")


if __name__ == "__main__":
    main()
