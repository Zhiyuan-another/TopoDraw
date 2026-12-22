"""Zero-dependency local Live Studio HTTP server (`topodrawc serve`).

Lets users paste or edit any TopoDraw LaTeX snippet in a browser, switch styles
on the fly, and see the freshly compiled publication SVG diagram immediately.
"""

from __future__ import annotations

import json
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .errors import TopoDrawError
from .lowering import compile_source
from .renderer import export_svg, export_tikz, render_ir_figure
from .style_engine import BUILTIN_STYLE_PRESETS, DEFAULT_STYLE_PRESET, STYLE_PRESET_META

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLES_DIR = _REPO_ROOT / "examples"


def _load_builtin_examples() -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    if not _EXAMPLES_DIR.exists():
        return out
    def _case_sort_key(p: Path) -> Tuple[int, str]:
        m = re.match(r"case(\d+)", p.stem)
        return (int(m.group(1)) if m else 9999, p.stem)
    for p in sorted(_EXAMPLES_DIR.glob("case*.tex"), key=_case_sort_key):
        out.append({
            "name": p.stem,
            "path": str(p.relative_to(_REPO_ROOT)),
            "source": p.read_text(encoding="utf-8"),
        })
    return out


_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TopoDraw Live Studio — LaTeX 源码实时出图</title>
  <style>
    :root {
      --bg: #f4f6fb; --surface: #ffffff; --alt: #f8fafc; --border: #dde3ee;
      --text: #0f172a; --muted: #475569; --accent: #2563eb;
      --code-bg: #0f172a; --code-fg: #e2e8f0;
      --err-bg: #fef2f2; --err-fg: #b91c1c; --err-border: #fecaca;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; }
    header { background: var(--surface); border-bottom: 1px solid var(--border); padding: 10px 18px; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
    .brand { display: flex; align-items: center; gap: 10px; }
    .logo { width: 32px; height: 32px; border-radius: 8px; background: linear-gradient(135deg,#2563eb,#0ea5e9); color: #fff; font-weight: 800; display: grid; place-items: center; font-size: 13px; }
    h1 { margin: 0; font-size: 15px; }
    .sub { margin: 0; font-size: 11.5px; color: var(--muted); }
    .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    select, button { border: 1px solid var(--border); background: var(--alt); color: var(--text); padding: 6px 11px; border-radius: 7px; font-size: 12.5px; font-weight: 600; cursor: pointer; }
    button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    button:hover { border-color: var(--accent); }
    main { flex: 1; display: grid; grid-template-columns: minmax(360px, 0.92fr) minmax(420px, 1.25fr); gap: 12px; padding: 12px 16px; min-height: 0; }
    @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
    .pane { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; display: flex; flex-direction: column; overflow: hidden; min-height: 0; }
    .pane-head { padding: 8px 12px; background: var(--alt); border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; font-size: 12.5px; font-weight: 700; gap: 8px; }
    textarea { flex: 1; border: none; outline: none; resize: none; background: var(--code-bg); color: var(--code-fg); padding: 14px; font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace; font-size: 13px; line-height: 1.55; }
    .stage { flex: 1; overflow: auto; padding: 16px; display: flex; flex-direction: column; align-items: center; justify-content: flex-start; background: #eef2f8; }
    .svg-frame { background: #ffffff; border-radius: 8px; box-shadow: 0 4px 18px rgba(15,23,42,0.12); padding: 8px; max-width: 100%; }
    .svg-frame svg { display: block; max-width: 100%; height: auto; }
    .err-box { width: 100%; background: var(--err-bg); border: 1px solid var(--err-border); color: var(--err-fg); border-radius: 8px; padding: 12px 14px; font-family: "Cascadia Code", Consolas, monospace; font-size: 12.5px; white-space: pre-wrap; }
    .status { font-size: 11.5px; color: var(--muted); font-weight: 500; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="logo">TD</div>
      <div>
        <h1>TopoDraw Live Studio</h1>
        <p class="sub">输入 LaTeX 拓扑源码，自动编译并实时生成出版级矢量拓扑图（Ctrl+Enter 渲染）</p>
      </div>
    </div>
    <div class="controls">
      <select id="exampleSelect" title="加载内置示例"></select>
      <select id="styleSelect" title="全局风格自由切换（不改源码）">
        <option value="">全局默认：现代立体明暗 (modern_shaded)</option>
        <option value="modern_shaded">现代立体明暗 (modern_shaded)</option>
        <option value="immersion_xray">X-Ray 玻璃透视 (immersion_xray)</option>
        <option value="hatcher_bw">Hatcher 黑白线稿 (hatcher_bw)</option>
      </select>
      <button id="renderBtn" class="primary">渲染出图</button>
      <button id="downloadSvgBtn">下载 SVG</button>
      <button id="copyTikzBtn">复制 TikZ</button>
    </div>
  </header>
  <main>
    <section class="pane">
      <div class="pane-head">
        <span>LaTeX 拓扑源码 (.tex)</span>
        <span id="leftStatus" class="status">就绪</span>
      </div>
      <textarea id="codeArea" spellcheck="false"></textarea>
    </section>
    <section class="pane">
      <div class="pane-head">
        <span>实时渲染结果 (SVG Vector)</span>
        <span id="rightStatus" class="status">—</span>
      </div>
      <div id="stage" class="stage"></div>
    </section>
  </main>
  <script>
    const EXAMPLES = __EXAMPLES_JSON__;
    const exSel = document.getElementById("exampleSelect");
    const stSel = document.getElementById("styleSelect");
    const codeArea = document.getElementById("codeArea");
    const stage = document.getElementById("stage");
    const rightStatus = document.getElementById("rightStatus");
    const leftStatus = document.getElementById("leftStatus");
    let lastSvg = "";
    let lastTikz = "";

    EXAMPLES.forEach((ex, i) => {
      const opt = document.createElement("option");
      opt.value = i;
      opt.textContent = "示例：" + ex.name;
      exSel.appendChild(opt);
    });

    async function doRender() {
      const t0 = performance.now();
      rightStatus.textContent = "正在编译几何与 HLR...";
      try {
        const resp = await fetch("/api/render", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            source: codeArea.value,
            style: stSel.value || null,
          }),
        });
        const data = await resp.json();
        const ms = Math.round(performance.now() - t0);
        if (!data.ok) {
          stage.innerHTML = `<div class="err-box">${data.error.replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))}</div>`;
          rightStatus.textContent = `编译拦截 (${ms} ms)`;
          leftStatus.textContent = data.code || "Error";
          return;
        }
        lastSvg = data.svg;
        lastTikz = data.tikz;
        stage.innerHTML = `<div class="svg-frame">${data.svg}</div>`;
        rightStatus.textContent = `✓ ${data.symbols} 符号 · ${data.entities} TIR 实体 · ${ms} ms`;
        leftStatus.textContent = "拓扑类型校验通过";
      } catch (err) {
        stage.innerHTML = `<div class="err-box">请求失败：${err}</div>`;
        rightStatus.textContent = "连接失败";
      }
    }

    exSel.addEventListener("change", () => {
      codeArea.value = EXAMPLES[Number(exSel.value)].source;
      doRender();
    });
    stSel.addEventListener("change", doRender);
    document.getElementById("renderBtn").addEventListener("click", doRender);
    codeArea.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); doRender(); }
    });
    document.getElementById("downloadSvgBtn").addEventListener("click", () => {
      if (!lastSvg) return;
      const blob = new Blob([lastSvg], { type: "image/svg+xml;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "topodraw_figure.svg";
      a.click();
    });
    document.getElementById("copyTikzBtn").addEventListener("click", async (ev) => {
      if (!lastTikz) return;
      await navigator.clipboard.writeText(lastTikz);
      ev.target.textContent = "已复制 TikZ ✓";
      setTimeout(() => { ev.target.textContent = "复制 TikZ"; }, 1200);
    });

    if (EXAMPLES.length) {
      exSel.value = "2"; // Default to Case 3 shaded torus or Case 1
      codeArea.value = EXAMPLES[Math.min(2, EXAMPLES.length - 1)].source;
      doRender();
    }
  </script>
</body>
</html>
"""


def run_studio_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    examples = _load_builtin_examples()
    html_bytes = _STUDIO_HTML.replace(
        "__EXAMPLES_JSON__", json.dumps(examples, ensure_ascii=False).replace("</", "<\\/")
    ).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # quiet stdout
            return

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/render":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
                source = str(body.get("source", ""))
                style = body.get("style") or None
                _, check_res, ir = compile_source(source)
                rfig = render_ir_figure(ir, base_dir=_EXAMPLES_DIR, style_override=style)
                resp = {
                    "ok": True,
                    "svg": export_svg(rfig),
                    "tikz": export_tikz(rfig),
                    "symbols": len(check_res.symbols),
                    "entities": len(ir.entities),
                }
            except TopoDrawError as err:
                resp = {"ok": False, "code": err.code, "error": str(err)}
            except Exception as exc:
                resp = {"ok": False, "code": "ERR", "error": str(exc)}
            payload = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/"
    print(f"TopoDraw Live Studio running at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped TopoDraw Live Studio.")
    finally:
        srv.server_close()
