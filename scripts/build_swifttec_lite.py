#!/usr/bin/env python3
"""Build a separate forecast-only SWIFT-TEC page from current main sources.
Never modify the source forecast engine, existing page, or data files.
"""
from pathlib import Path
import re
import subprocess
import tempfile
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'

def once(s, old, new):
    n = s.count(old)
    if n != 1:
        raise ValueError(f'Expected exactly one anchor, found {n}: {old[:150]!r}')
    return s.replace(old, new, 1)

def between(s, start, end, replacement):
    if s.count(start) != 1 or s.count(end) != 1:
        raise ValueError(f'Non-unique section anchors: {start!r}, {end!r}')
    a = s.index(start)
    b = s.index(end, a + len(start))
    return s[:a] + replacement + s[b:]

def omit_iife(s, boot):
    # The appended SWIFT-TEC modules are top-level IIFEs; internal functions
    # are indented. Match a module only when its unique boot registration is inside.
    pat = re.compile(r'^\(function \(\) \{\n.*?^\}\)\(\);', re.M | re.S)
    matches = [m for m in pat.finditer(s) if boot in m.group(0)]
    if len(matches) != 1 or s.count(boot) != 1:
        raise ValueError(f'Cannot isolate module: {boot!r} ({len(matches)})')
    m = matches[0]
    return s[:m.start()] + '// SWIFT-TEC Lite: verification-only module omitted.\n' + s[m.end():]


def dedup(s, name, param):
    old = f'  async function {name}({param} = false) {{'
    # Keep original implementation and all callers; only coalesce concurrent
    # loads. A subsequent manual reload still uses the original force flag.
    new = f'''  let {name}LitePending = null;
  async function {name}({param} = false) {{
    if ({name}LitePending) return {name}LitePending;
    const pending = {name}LiteOriginal({param});
    {name}LitePending = pending;
    try {{ return await pending; }}
    finally {{ if ({name}LitePending === pending) {name}LitePending = null; }}
  }}
  async function {name}LiteOriginal({param} = false) {{'''
    return once(s, old, new)


def build_js(s):
    # Old v5.1 dashboard is superseded by v5.3. Keep v5.3 forecast controls,
    # but do not run the obsolete dashboard or the validation-only modules.
    for boot in ('setTimeout(installCleanDashboard, 150);',
                 'readyV62(bootV62);', 'readyV72(bootV72);'):
        s = omit_iife(s, boot)

    # The model coefficients and residual inputs are necessary for prediction.
    # Only remove the two performance downloads; keep array positions intact.
    s = once(s, 'fetch(KP_AI_PERF_URL, { cache: "no-store" }).then(r => r.ok ? r.json() : null),', 'Promise.resolve(null), // Lite: no NOAA performance fetch')
    s = once(s, 'fetch(ISEE_KP_AI_PERF_URL, { cache: "no-store" }).then(r => r.ok ? r.json() : null).catch(() => null),', 'Promise.resolve(null), // Lite: no ISEE performance fetch')
    s = dedup(s, 'loadKpAiData', 'force')
    s = dedup(s, 'loadTecArchiveIndex', 'force')
    s = between(s, '    const rows = kpAiLatestMonthRows();', '\n  function ensureKpAiUi() {', '    // Lite: coefficient status only; no verification charts or tables.\n  }\n')
    s = once(s, '    const table = document.getElementById("kpAiRegionTable");\n    const bars = document.getElementById("kpAiHitRateBars");\n', '')
    s = once(s, 'Load AI coefficients / hit rates', 'Load AI coefficients')
    s = once(s, '        <button class="secondary" onclick="renderKpAiPanel()">Refresh chart</button>\n', '')
    # Remove the verification containers in the advanced AI settings only.
    for id_ in ('kpAiHitRateBars', 'kpAiRegionTable'):
        pat = re.compile(r'^ *<div id="' + id_ + r'"[^\n]*</div>\n', re.M)
        s, n = pat.subn('', s)
        if n != 1:
            raise ValueError(f'Expected one {id_} container; got {n}')

    # Retain forecast/AI controls and archive availability. No learning
    # history, hit-rate JSON or RMSE loading is performed in the Lite page.
    s = between(s, '  async function loadV52Data() {', '  function syncV52ForecastControls() {', '''  async function loadV52Data(force = false) {
    setV52Status("Loading forecast model coefficients…");
    await window.loadKpAiData?.(force);
    const message = q52("kpAiStatus")?.textContent || "AI coefficient status unavailable";
    const dot = q52("swiftV52AiDot");
    if (dot) dot.className = "swift-v52-dot " + (message.startsWith("AI coefficients loaded:") ? "ok" : "warn");
    setV52Status(message);
    try {
      const index = await window.loadTecArchiveIndex?.(false);
      const frames = Array.isArray(index?.frames) ? index.frames : [];
      const count = q52("swiftV52DataCount"), note = q52("swiftV52DataNote");
      if (count) count.textContent = `${frames.length} frames`;
      if (note && frames.length) note.textContent = `${frames[0].time_utc || "--"} 〜 ${frames[frames.length - 1].time_utc || "--"}`;
    } catch (e) {
      const note = q52("swiftV52DataNote");
      if (note) note.textContent = "NOAA archive index unavailable";
    }
  }

''')
    # The graph functions and main accuracy panel are not needed in Lite.
    s = between(s, '  function drawAxes52(', '  function buildSidebarV52() {', '  function renderV52All() { /* Lite: no verification rendering */ }\n\n')
    s = between(s, '  function buildMainV52() {', '  function bootV52() {', '')
    s = between(s, '      <div class="swift-v52-mini-stats">', '      <div class="swift-v52-controls">', '''      <div class="swift-v52-sub" style="margin:8px 0;">Forecast-only mode / verification disabled · <a href="index.html" style="color:#93c5fd;">Full UI</a></div>

''')
    s = once(s, '<div class="swift-v52-title">SWIFT-TEC AI</div>', '<div class="swift-v52-title">SWIFT-TEC Lite</div>')
    s = once(s, 'onclick="window.swiftV52LoadData()">Load AI</button>', 'onclick="window.swiftV52LoadData(true)">Load AI</button>')
    s = once(s, '<div class="swift-v52-mini-label">TEC Archive</div>', '<div class="swift-v52-mini-label">NOAA TEC Archive</div>')
    s = once(s, '      buildMainV52();\n', '')
    s = once(s, '''      window.addEventListener("resize", () => {
        clearTimeout(window.__swiftV52ResizeTimer);
        window.__swiftV52ResizeTimer = setTimeout(renderV52All, 150);
      });\n''', '')
    # Keep public compatibility function for forecast add-ons, but avoid calls
    # to the deleted region/accuracy renderers.
    s = between(s, '  window.swiftV52SelectRegion = function (rid) {', '  readyV52(bootV52);', '  window.swiftV52SelectRegion = function () {};\n\n')
    s = once(s, 'setV52Status("AI training results unavailable. Run Train Kp AI Corrector.");', 'setV52Status("AI coefficients unavailable. Check data or retry Load AI.");')
    # v7.3 also provides grid coefficient Excel export; preserve that feature.
    s = once(s, '        ensureOperationalUiV73();\n', '')
    s = once(s, '    window.addEventListener("resize", () => setTimeout(renderOperationalHitGraphV73, 80));\n', '')
    s = once(s, '  window.swiftLoadOperationalHitRateV73 = loadOperationalHitRateV73;', '  // Lite: operational validation not exposed.')
    # No verification code is initialized; keep all forecast/DOP/map modules.
    for token in ('function v52RunForecast()', 'function syncV52ForecastControls()', 'function getDopAllFrame(', 'window.swiftBuildPointDopSeries', 'window.loadGnssDopData', 'function bootAddon()', 'function buildSidebarV52()'):
        if token not in s:
            raise ValueError(f'Forecast compatibility check failed: {token}')
    return '// Generated by build_swifttec_lite.py; do not edit directly.\n' + s


def build_html(s):
    s,n = re.subn(r'<title>[^<]*</title>', '<title>SWIFT-TEC Lite — Forecast Only</title>', s, count=1, flags=re.I)
    if n != 1:
        raise ValueError('Missing page title')
    s = once(s, '<script src="js/swifttec_v4_archive_dop.js"></script>', '<script src="js/swifttec_lite.js"></script>')
    # Keep the root-relative layout by placing lite.html beside index.html.
    # Preserve the original page access gate, data paths and inline forecast code.
    return s


class Scripts(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.current = None
        self.code = []
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'script' and 'src' not in a and a.get('type','').lower() in ('', 'text/javascript', 'application/javascript', 'module'):
            self.current = []
    def handle_data(self, data):
        if self.current is not None:
            self.current.append(data)
    def handle_endtag(self, tag):
        if tag == 'script' and self.current is not None:
            self.code.append(''.join(self.current)); self.current = None


def main():
    base_js = (DOCS/'js/swifttec_v4_archive_dop.js').read_text(encoding='utf-8')
    base_html = (DOCS/'index.html').read_text(encoding='utf-8')
    js, html = build_js(base_js), build_html(base_html)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)/'lite.js'; p.write_text(js, encoding='utf-8')
        subprocess.run(['node','--check',str(p)],check=True)
        parser = Scripts(); parser.feed(html)
        for i, code in enumerate(parser.code):
            p = Path(td)/f'inline{i}.js'; p.write_text(code,encoding='utf-8')
            subprocess.run(['node','--check',str(p)],check=True)
    # Validate before touching outputs. Main files are always read-only.
    for p, content in ((DOCS/'lite.html',html),(DOCS/'js/swifttec_lite.js',js)):
        if not p.exists() or p.read_text(encoding='utf-8') != content:
            p.write_text(content,encoding='utf-8')
    print(f'Built Lite: {len(base_js.encode())} -> {len(js.encode())} JS bytes; main unchanged')
    print('Verification fetches and initialization disabled; model coefficient fetches retained.')

if __name__ == '__main__':
    main()
