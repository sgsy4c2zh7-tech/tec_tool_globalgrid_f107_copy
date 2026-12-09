#!/usr/bin/env python3
"""Update only the Japan Close video renderer, leaving live UIs unchanged."""
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'scripts/render_forecast_videos_multi.mjs'
MARK = '// SWIFT-JAPAN-CLOSE-SCALE-2-5-10-20'

# This runs inside Playwright, before the contour capture so the larger legend
# is included in the existing .leaflet-control collision avoidance.
LEGEND = '''            // SWIFT-JAPAN-CLOSE-SCALE-2-5-10-20
            let legendChanged = false;
            const legend = document.querySelector("#tecMap .tec-legend");
            const existing = legend?.querySelector(".swift-video-japan-scale");
            if (viewKey === "japan_close" && legend && !existing) {
              const bar = legend.querySelector("#legendBar");
              const labels = legend.querySelector(".tec-legend-labels");
              if (bar && labels) {
                // Keep the normal legend elements available to the existing UI
                // redraw hooks. Only the video-specific presentation is changed.
                bar.dataset.swiftVideoOldDisplay = bar.style.display;
                labels.dataset.swiftVideoOldDisplay = labels.style.display;
                bar.style.setProperty("display", "none", "important");
                labels.style.setProperty("display", "none", "important");
                const panel = document.createElement("div");
                panel.className = "swift-video-japan-scale";
                panel.style.cssText = "position:relative;width:100px;height:184px;margin:3px auto 0;color:#f8fafc;font:700 13px/1.1 system-ui,sans-serif;";
                const min = limits[0], max = limits[limits.length - 1];
                const stops = limits.map((n,i) => `${colors[i]} ${(n-min)/(max-min)*100}%`).join(", ");
                const gradient = document.createElement("div");
                gradient.style.cssText = "position:absolute;left:7px;top:10px;width:24px;height:160px;border:1px solid #94a3b8;border-radius:4px;";
                gradient.style.background = `linear-gradient(to top, ${stops})`;
                panel.appendChild(gradient);
                limits.forEach((n,i) => {
                  const tick = document.createElement("div");
                  tick.style.cssText = `position:absolute;left:32px;top:${10+(max-n)/(max-min)*160}px;transform:translateY(-50%);display:flex;align-items:center;gap:5px;white-space:nowrap;`;
                  const line = document.createElement("span");
                  line.style.cssText = "width:8px;height:1px;background:#e2e8f0;";
                  const label = document.createElement("span");
                  label.textContent = `${i===0?"≤":i===limits.length-1?"≥":""}${n} m`;
                  tick.append(line,label); panel.appendChild(tick);
                });
                legend.appendChild(panel);
                legendChanged = true;
              }
            } else if (viewKey !== "japan_close" && existing) {
              existing.remove();
              for (const node of legend.querySelectorAll("[data-swift-video-old-display]")) {
                node.style.display = node.dataset.swiftVideoOldDisplay;
                delete node.dataset.swiftVideoOldDisplay;
              }
              legendChanged = true;
            }
'''

def once(s, a, b):
    if s.count(a) != 1:
        raise ValueError(f'Expected exactly one occurrence, got {s.count(a)}: {a!r}')
    return s.replace(a,b,1)

def patch(s):
    # Restrict changes to the one view object, not the shared thresholds.
    pattern = r'(?m)^    key: "japan_close",\n(?:(?!^  },\s*$)[\s\S])*?^    thresholds: \[(?P<values>[^\n\]]+)\],$'
    matches = list(re.finditer(pattern,s))
    if len(matches) != 1:
        raise ValueError('Japan Close configuration missing or ambiguous')
    m = matches[0]
    vals = [int(x.strip()) for x in m['values'].split(',')]
    if vals not in ([5,10,20,30],[2,5,10,20]):
        raise ValueError(f'Unexpected current Japan Close scale: {vals}')
    # Preserve opacity explicitly by checking the present default, not rewriting it.
    style = re.search(r'const HEATMAP_STYLE\s*=\s*\{[\s\S]*?\balpha:\s*(\d+(?:\.\d+)?)\s*,', s)
    if not style or float(style[1]) != 0.4:
        raise ValueError('Expected the existing 0.40 heatmap opacity; no change applied')
    s = s[:m.start('values')] + '2, 5, 10, 20' + s[m.end('values'):]
    if MARK in s:
        return s
    s = once(s, 'page.evaluate(async ({idx, mode, intervalM, force}) => {',
             'page.evaluate(async ({idx, mode, intervalM, force, viewKey, limits, colors}) => {')
    anchor = '            return window.swiftContourCaptureFrame(idx, mode, intervalM, force);'
    s = once(s, anchor, LEGEND + '            return window.swiftContourCaptureFrame(idx, mode, intervalM, force || legendChanged);')
    s = once(s, '}, {idx, mode: movieType.mapMode, intervalM: contourIntervalM, force: frameNo === 0});',
             '}, {idx, mode: movieType.mapMode, intervalM: contourIntervalM, force: frameNo === 0, viewKey: view.key, limits: view.thresholds, colors: HEATMAP_STYLE.colors});')
    return s

def main():
    old = TARGET.read_text(encoding='utf-8')
    new = patch(old)
    assert patch(new) == new, 'Patch must be idempotent'
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / TARGET.name
        f.write_text(new, encoding='utf-8')
        subprocess.run(['node','--check',str(f)],check=True)
    if new != old:
        TARGET.write_text(new,encoding='utf-8')
        print('Updated Japan Close scale: 2, 5, 10, 20 m; opacity unchanged (40%).')
    else:
        print('Already applied.')

if __name__ == '__main__':
    main()
