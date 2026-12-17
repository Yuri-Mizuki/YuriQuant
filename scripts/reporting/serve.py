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
import os
import socket
import socketserver
import sys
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

        def end_headers(self) -> None:
            # HTML 必须每次回源校验。SimpleHTTPRequestHandler 对 .html 只发
            # Last-Modified、不发 Cache-Control，Chrome 会走启发式缓存（约 10%
            # 的「距上次修改时长」），于是前端重建后仍加载旧 index.html 与旧
            # bundle，表现为「改了没生效 / 还是原来的页面」。
            # 带 hash 的 assets 不需要处理，文件名变即天然失效。
            if self.path == "/" or self.path.endswith(".html"):
                sent = b"".join(getattr(self, "_headers_buffer", []))
                if b"Cache-Control" not in sent:
                    self.send_header("Cache-Control", "no-store, must-revalidate")
            super().end_headers()

    return SiteHandler


def _port_in_use(host: str, port: int) -> bool:
    """端口上是否已有服务在监听（Windows 的 SO_REUSEADDR 允许重复绑定，
    光靠 bind 失败判断不出来，必须主动连一次）。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.4)
    try:
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


def main(argv: list[str] | None = None) -> None:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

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

    url = f"http://{args.host}:{args.port}"
    # 必须挡在 TCPServer 之前：Windows 上 allow_reuse_address=True 会让第二个
    # 实例也 bind 成功，于是旧进程继续接请求，表现为「重新启动还是旧页面」。
    if _port_in_use(args.host, args.port):
        if args.open_browser:
            webbrowser.open(url)
        # 退出码 3 专用于「端口已被占用」，让 bat 能区分「已在运行」和真正的
        # 启动失败（后者才需要检查 YQ_PYTHON / Node）。
        print(
            f"{url} 已有控制台在运行。\n"
            f"直接打开该地址即可；若确认是残留进程，可执行：\n"
            f"  netstat -ano | findstr :{args.port}   # 查 PID\n"
            f"  taskkill /PID <pid> /F",
            file=sys.stderr,
        )
        raise SystemExit(3)

    handler = _make_handler(WEB_DIST, DEFAULT_OUT)
    socketserver.TCPServer.allow_reuse_address = True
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
