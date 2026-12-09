#!/usr/bin/env python3
"""Patch the currently integrated SWIFT-TEC renderer, not a stale full copy."""
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RENDERER = 'docs/js/swifttec_v4_archive_dop.js'
ADDON = 'docs/js/contours.js'
VIDEO_FILES = [f'scripts/render_forecast_videos_{name}.mjs' for name in (
    'legacy', 'multi', 'isee_local', 'storm_horizontal', 'noaa_japan_h2_limited')]
MARKER = '// SWIFT-CONTOUR-VIDEO-FIX-V2'

def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f'Expected one anchor, got {s.count(old)}: {old[:120]!r}')
    return s.replace(old, new, 1)

HELPERS = r'''  // SWIFT-CONTOUR-VIDEO-FIX-V2
  const swiftContourVideo = window.__swiftContourVideoMode === true;
  let swiftContourResult = null;
  function swiftContourReport(status, extra = {}) {
    swiftContourResult = {status, index: currentStepIndex, mode: swiftContourGetMode(),
      levels: 0, segments: 0, labels: 0, ...extra};
    return swiftContourResult;
  }
  // Expose a narrow, read/refresh-only interface for the headless renderer.
  window.swiftContourCaptureFrame = function(index, mode) {
    if (!swiftContourVideo) throw new Error('Contour capture requires video mode');
    if (currentStepIndex !== index || swiftContourGetMode() !== mode) {
      throw new Error(`Contour frame mismatch: expected ${index}/${mode}, got ${currentStepIndex}/${swiftContourGetMode()}`);
    }
    if (!swiftContourResult || swiftContourResult.index !== index || swiftContourResult.mode !== mode) {
      swiftContourResult = null;
      drawTecOverlay();
    }
    if (!swiftContourResult || swiftContourResult.index !== index || swiftContourResult.mode !== mode ||
        ['disabled', 'not-ready'].includes(swiftContourResult.status)) {
      throw new Error('Contour render did not finish for requested frame');
    }
    return {...swiftContourResult};
  };
  function swiftContourLayout(div) {
    if (!document.getElementById('swiftContourLayoutV2')) {
      const st = document.createElement('style'); st.id = 'swiftContourLayoutV2';
      st.textContent = `
        #tecMap #timeOverlay { left: 12px !important; right: 12px !important;
          top: 12px !important; width: auto !important; max-width: none !important;
          text-align: center !important; font-size: clamp(14px, 4.1vw, 54px) !important;
          letter-spacing: 0 !important; line-height: 1.15 !important;
          white-space: normal !important; overflow-wrap: anywhere !important; }
        .slider-card .slider-row, .swift-v64-timeline-row { flex-wrap: wrap !important; gap: 6px 10px !important; }
        .slider-card #timeSlider, #swiftTimelineSliderV64 { min-width: min(140px,100%) !important; }
        .slider-card .row.small > div { flex: 1 1 230px !important; min-width: 0 !important; }
        .slider-card .row.small select, #swiftV64MapModeSelect { max-width: 100% !important; min-width: 0 !important; }
        .slider-card .row.small input[type=range] { max-width: 100% !important; }
        .slider-card .row.small span, .swift-v64-label { white-space: normal !important; overflow-wrap: anywhere !important; }
        .swift-contour-controls { max-width: calc(100vw - 28px); box-sizing: border-box; }
      `;
      document.head.appendChild(st);
    }
    if (swiftContourVideo) { div.style.display = 'none'; return; }
    const clock = document.getElementById('timeOverlay');
    const corner = div.parentElement;
    if (clock && corner && clock.getClientRects().length) {
      const r = clock.getBoundingClientRect(), c = corner.getBoundingClientRect();
      div.style.marginTop = `${Math.max(10, Math.ceil(r.bottom - c.top + 12))}px`;
    } else { div.style.marginTop = ''; }
  }
  function swiftContourOccupied(w,h) {
    const canvas = tecCanvas.getBoundingClientRect();
    const occupied = [];
    if (!canvas.width || !canvas.height) return occupied;
    const sx=w/canvas.width, sy=h/canvas.height;
    const selectors = '.leaflet-control, #timeOverlay, #swiftVideoRenderStamp, .slider-card, #swiftTimelineDockV64, #swiftMapFocusExit, #swiftHeatmapFullscreenBtn';
    for (const el of document.querySelectorAll(selectors)) {
      const r=el.getBoundingClientRect(), style=getComputedStyle(el);
      if (!r.width || !r.height || style.display==='none' || style.visibility==='hidden' || Number(style.opacity)===0 ||
          r.right<=canvas.left || r.left>=canvas.right || r.bottom<=canvas.top || r.top>=canvas.bottom) continue;
      occupied.push({x:(r.left-canvas.left)*sx-8,y:(r.top-canvas.top)*sy-8,w:r.width*sx+16,h:r.height*sy+16});
    }
    return occupied;
  }
'''

def patch_addon(s):
    if MARKER in s: return s
    s=once(s,'  let swiftContoursEnabled = true;', '  let swiftContoursEnabled = true;\n'+HELPERS)
    s=once(s,"    div.style.display = supported ? '' : 'none';", "    div.style.display = supported ? '' : 'none';\n    swiftContourLayout(div);")
    s=once(s,'    return supported && swiftContoursEnabled;', '    return supported && (swiftContourVideo || swiftContoursEnabled);')
    s=once(s,"    if (!swiftContourSetup()) { if(swiftContourStatus) swiftContourStatus.textContent=''; return; }", "    swiftContourReport('not-ready');\n    if (!swiftContourSetup()) { if(swiftContourStatus) swiftContourStatus.textContent=''; return swiftContourReport('disabled'); }")
    s=once(s,"    const mode=swiftContourGetMode(), step=swiftContourIntervals[mode], unit=mode==='tec'?'TECU':'m';", "    const mode=swiftContourGetMode(), step=swiftContourVideo?(mode==='tec'?5:2):swiftContourIntervals[mode], unit=mode==='tec'?'TECU':'m';")
    s=once(s,"    if(!cells.length) {swiftContourStatus.textContent='No visible contour';return;}\n    const first=Math.max(1,Math.ceil(min/step)),last=Math.floor(max/step);\n    if(last-first+1>200) {swiftContourStatus.textContent='Interval too small; increase it (max 200 levels).';return;}", """    if(!cells.length) {swiftContourStatus.textContent='No visible contour';return swiftContourReport('no-valid-varying-cells',{step,unit});}
    const first=Math.max(1,Math.ceil(min/step)), naturalLast=Math.floor(max/step);
    // Preserve exact intervals, but avoid an extreme outlier disabling the entire frame.
    const last=Math.min(naturalLast,first+199), truncated=last<naturalLast;""")
    s=once(s,"    swiftContourStatus.textContent=lines.size ? `${step} ${unit} interval` : 'No visible contour';", """    const segmentsCount=Array.from(lines.values()).reduce((n,ss)=>n+ss.length,0);
    swiftContourStatus.textContent=(lines.size ? `${step} ${unit} interval` : 'No visible contour')+(truncated?` / above ${Number((last*step).toPrecision(8))} omitted`: '');
    let labelCount=0;""")
    s=once(s,"      const occupied=[];\n      const canvasRect=tecCanvas.getBoundingClientRect();\n      for(const el of map.getContainer().querySelectorAll('.leaflet-control')) {\n        const r=el.getBoundingClientRect();\n        if(r.width&&r.height) occupied.push({x:r.left-canvasRect.left-5,y:r.top-canvasRect.top-5,w:r.width+10,h:r.height+10});\n      }", "      const occupied=swiftContourOccupied(w,h);")
    s=once(s,"          occupied.push(r);c.used.push(p);", "          occupied.push({x:r.x-5,y:r.y-5,w:r.w+10,h:r.h+10});c.used.push(p);labelCount++;")
    s=once(s,"    } finally {ctx.restore();}\n  }", """    } finally {ctx.restore();}
    return swiftContourReport(segmentsCount?'drawn':'no-crossings',{step,unit,levels:lines.size,segments:segmentsCount,labels:labelCount,truncated});
  }""")
    return s

INIT = '''    // SWIFT-CONTOUR-VIDEO-FIX-V2
    await page.addInitScript(() => { window.__swiftContourVideoMode = true; });
'''
CAPTURE = '''const contourState = await page.evaluate(async ({idx, mode}) => {
  await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  if (typeof window.swiftContourCaptureFrame !== "function") throw new Error("Contour capture API missing");
  return window.swiftContourCaptureFrame(idx, mode);
}, {idx, mode: movieType.mapMode});
if (contourState.segments > 0) contourFrames++;
if (contourState.truncated) truncatedContourFrames++;
if (frameNo === 0 || frameNo % 60 === 0) console.log("[contours]", JSON.stringify(contourState));
'''

def patch_movie(s):
    if MARKER in s: return s
    s=once(s,'    await page.goto(BASE_URL, {',INIT+'    await page.goto(BASE_URL, {')
    s,n=re.subn(r'(?m)^( +)let frameNo = 0;$',r'\1let frameNo = 0;\n\1let contourFrames = 0, truncatedContourFrames = 0;',s)
    if n!=1: raise ValueError('Expected a single frame counter')
    s,n=re.subn(r'(?m)^( +)await page.screenshot\(\{',lambda m: '\n'.join(m[1]+x for x in CAPTURE.rstrip().splitlines())+'\n'+m[0],s)
    if n!=1: raise ValueError('Expected a single screenshot call')
    s,n=re.subn(r'(?m)^( +)const archiveOutput = path\.join\(archiveDayDir, fileName\);$',lambda m: m[1]+'console.log(`[contours summary] ${contourFrames}/${frameNo} frames with lines; ${truncatedContourFrames} capped frames`);\n'+m[1]+'if (contourFrames === 0) console.warn("[contours] No crossings in this movie; check data range and logged status");\n'+m[0],s)
    if n!=1: raise ValueError('Expected a single output filename')
    return s

def main():
    files={}
    for name in [RENDERER, ADDON]:
        src=(ROOT/name).read_text(encoding='utf-8')
        if 'function drawSwiftContours(frame,cfg)' not in src: raise ValueError(f'Contour addon not found: {name}')
        if name==RENDERER and src.count('drawSwiftContours(frame, cfg);')!=1: raise ValueError('Integrated draw call not found')
        files[name]=patch_addon(src)
    for name in VIDEO_FILES: files[name]=patch_movie((ROOT/name).read_text(encoding='utf-8'))
    # Validate all candidate files before writing any of them.
    with tempfile.TemporaryDirectory() as td:
        for i,(name,src) in enumerate(files.items()):
            target=Path(td)/f'{i}{Path(name).suffix}'
            target.write_text(src,encoding='utf-8')
            subprocess.run(['node','--check',str(target)],check=True)
    for name,src in files.items():
        p=ROOT/name
        if p.read_text(encoding='utf-8')!=src:
            p.write_text(src,encoding='utf-8'); print('Updated',name)
        else: print('Already applied',name)

if __name__=='__main__': main()
