#!/usr/bin/env python3
"""Switch the shared SWIFT-TEC renderer to filled contours; regenerate Lite in the workflow."""
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CORE = Path(__file__).with_name('swifttec_filled_contours_core.js').read_text(encoding='utf-8')
MAIN = 'docs/js/swifttec_v4_archive_dop.js'
ADDON = 'docs/js/contours.js'
MULTI = 'scripts/render_forecast_videos_multi.mjs'
MARK = '// SWIFT-FILLED-CONTOURS-V1:'

def once(s, a, b):
    n=s.count(a)
    if n != 1: raise ValueError(f'Expected one anchor ({n}): {a[:130]!r}')
    return s.replace(a,b,1)

def between(s, a, b, replacement):
    if s.count(a)!=1 or s.count(b)!=1: raise ValueError(f'Ambiguous section: {a!r}, {b!r}')
    start=s.index(a); end=s.index(b,start+len(a))
    return s[:start]+replacement+s[end:]

PREFIX = '''  function drawSwiftContours(frame,cfg) {
    swiftContourReport('not-ready');
    const showLines=swiftContourSetup();
    const mode=swiftContourGetMode();
    const isDop=['gdop','pdop','hdop','vdop','tdop'].includes(mode);
    const step=swiftContourVideo?(isDop?1:mode==='tec'?5:swiftContourVideoIntervalM):(swiftContourIntervals[mode]??1);
    const unit=mode==='tec'?'TECU':isDop?'':mode==='satcount'?'satellites':'m';
    const w=tecCanvas.width,h=tecCanvas.height;
    if(w<1||h<1)return;
    const band=swiftFilledScale();
    swiftFilledLegendV1();
    const {lines,truncated,validCells}=swiftFilledField(frame,cfg,mode,w,h,band,showLines,step);
    const segmentsCount=Array.from(lines.values()).reduce((n,ss)=>n+ss.length,0);
    if(swiftContourStatus)swiftContourStatus.textContent=!showLines?'':
      (lines.size?`${step}${unit?' '+unit:''} interval + color boundaries`:'No visible contour')+(truncated?' / regular levels capped':'');
    if(!showLines)return swiftContourReport('disabled',{step,unit,validCells});
'''

def patch_addon(s):
    if MARK in s:
        if 'swiftFilledField(frame,cfg,mode,w,h,band,showLines,step)' not in s: raise ValueError('Incomplete filled-contour patch')
        return s
    if '// SWIFT-CONTOUR-VIDEO-FIX-V2' not in s or 'let swiftContourVideoIntervalM = 2;' not in s:
        raise ValueError('Apply the regional video update V4 first (V2/V3 contour API required).')
    s=once(s,'  const swiftContourIntervals = { tec: 5, gps: 2, gdoptec: 2, pdoptec: 2, hdoptec: 2, vdoptec: 2 };',
           '  const swiftContourIntervals = { tec: 5, gps: 2, gdoptec: 2, pdoptec: 2, hdoptec: 2, vdoptec: 2, gdop: 1, pdop: 1, hdop: 1, vdop: 1, tdop: 1 };')
    s=once(s,"div.querySelector('.swift-contour-unit').textContent = mode === 'tec' ? 'TECU' : 'm';",
           "div.querySelector('.swift-contour-unit').textContent = mode === 'tec' ? 'TECU' : mode.endsWith('tec') || mode === 'gps' ? 'm' : 'DOP';")
    s=between(s,'  // Marching squares in geographic coordinates.','  // Liang-Barsky clipping:',CORE+'\n')
    s=between(s,'  function drawSwiftContours(frame,cfg) {','    let labelCount=0;',PREFIX)
    s=once(s,'const value=Number((k*step).toPrecision(12));','const value=Number(k.toPrecision(12));')
    s=once(s,'const text=`${value} ${unit}`, tw=ctx.measureText(text).width+10;',
           'const text=unit?`${value} ${unit}`:String(value), tw=ctx.measureText(text).width+10;')
    s=once(s,"{step,unit,levels:lines.size,segments:segmentsCount,labels:labelCount,truncated});",
           "{step,unit,levels:lines.size,segments:segmentsCount,labels:labelCount,truncated,validCells,filledBands:true});")
    # Avoid a very large temporary label candidate array for a long contour.
    s=once(s,'        for(const [a,b] of segments) {\n          const clip=swiftContourClip(a,b,w,h,Math.max(13,tw/2+4));',
           '        const stride=Math.max(1,Math.ceil(segments.length/1600));\n        for(let si=0;si<segments.length;si+=stride) {\n          const [a,b]=segments[si];\n          const clip=swiftContourClip(a,b,w,h,Math.max(13,tw/2+4));')
    return s

PREVIEW='''  function updateUnifiedPreviewV74() {
    const box=q74("swiftUnifiedPreviewV74");if(!box)return;
    const group=q74("swiftUnifiedGroupV74")?.value||modeGroupV74();
    const limits=[1,2,3,4].map(i=>Number(q74(`swiftUnifiedLimit${i}V74`)?.value));
    const colors=[1,2,3,4].map(i=>String(q74(`swiftUnifiedColor${i}V74`)?.value||""));
    const band=window.swiftFilledBandsV1?.({limits,colors,unit:DEFAULT_SCALES_V74[group]?.unit||""});
    box.replaceChildren();
    box.style.gridTemplateColumns="repeat(auto-fit,minmax(70px,1fr))";
    if(!band){box.textContent="Enter four ascending boundaries.";return;}
    band.colors.forEach((color,i)=>{
      const cell=document.createElement("div");cell.className="swift-v74-scale-cell";
      const swatch=document.createElement("div");swatch.style.cssText="height:16px;border-radius:4px;border:1px solid #20395d";swatch.style.background=color;
      const text=document.createElement("div");text.className="swift-v74-sub";text.style.textAlign="center";text.textContent=band.labels[i];
      cell.append(swatch,text);box.appendChild(cell);
    });
  }

'''

def patch_main(s):
    if MARK in s:
        if 'window.swiftFilledScaleInputV1 = ' not in s or 'filledBands:true' not in s: raise ValueError('Incomplete main patch')
        return s
    s=patch_addon(s)
    a='      const scale = scaleForMode();\n      tecCtx.imageSmoothingEnabled = false;'
    b='      drawSwiftContours(frame, cfg);'
    s=between(s,a,b,'      // Filled bands and contour lines share a single visible scalar field.\n      tecCtx.globalAlpha = 1;\n')
    s=once(s,'      tecLegendControl.addTo(map);','      tecLegendControl.addTo(map);\n      swiftFilledLegendV1();')
    # Preserve current limits/colors, including custom palettes and video settings.
    s=between(s,'  function repaintLegendV74() {','  function refreshHeatmapV74() {','''  window.swiftFilledScaleInputV1 = () => scaleForGroupV74(modeGroupV74());
  function repaintLegendV74() {
    window.swiftRenderFilledLegendV1?.();
  }

''')
    # If saved scale is invalid, fall back to the original defaults (rather than blanking the map).
    s=once(s,'limits: limits.length === 4 ? limits : def.limits.slice(),',
           'limits: limits.length === 4 && limits.every((v,i)=>!i||v>limits[i-1]) ? limits : def.limits.slice(),')
    s=once(s,'colors: colors.length === 4 ? colors : def.colors.slice(),',
           'colors: colors.length === 4 && colors.every(c=>/^#[0-9a-f]{6}$/i.test(c)) ? colors : def.colors.slice(),')
    s=between(s,'  function updateUnifiedPreviewV74() {','  function applyUnifiedScaleV74() {',PREVIEW)
    s=once(s,'Edit colors and values together. These four control points define the heatmap and legend.',
           'Four ascending boundaries create five filled bands. The middle band color is derived from colors 2 and 3. The preview and map legend show the actual ranges.')
    return s

def patch_multi(s):
    pat=r'(?m)^    key: "japan_close",\n(?:(?!^  },\s*$)[\s\S])*?^    thresholds: \[(?P<values>[^\n\]]+)\],$'
    ms=list(re.finditer(pat,s))
    if len(ms)!=1:raise ValueError('Japan Close configuration missing or ambiguous')
    m=ms[0];values=[float(x.strip()) for x in m['values'].split(',')]
    if values not in ([5,10,20,30],[2,5,10,20]):raise ValueError(f'Unexpected Japan Close thresholds {values}; review manually')
    s=s[:m.start('values')]+'2, 5, 10, 20'+s[m.end('values'):]
    # Supersede the optional earlier video-only gradient legend. The shared
    # five-band legend now works in all pages and videos.
    if '// SWIFT-JAPAN-CLOSE-SCALE-2-5-10-20' in s:
        s=between(s,'            // SWIFT-JAPAN-CLOSE-SCALE-2-5-10-20','            return window.swiftContourCaptureFrame(idx, mode, intervalM, force || legendChanged);','')
        s=once(s,'return window.swiftContourCaptureFrame(idx, mode, intervalM, force || legendChanged);','return window.swiftContourCaptureFrame(idx, mode, intervalM, force);')
        s=once(s,'page.evaluate(async ({idx, mode, intervalM, force, viewKey, limits, colors}) => {','page.evaluate(async ({idx, mode, intervalM, force}) => {')
        s=once(s,'}, {idx, mode: movieType.mapMode, intervalM: contourIntervalM, force: frameNo === 0, viewKey: view.key, limits: view.thresholds, colors: HEATMAP_STYLE.colors});','}, {idx, mode: movieType.mapMode, intervalM: contourIntervalM, force: frameNo === 0});')
    return s

def main():
    funcs={MAIN:patch_main,ADDON:patch_addon,MULTI:patch_multi}
    changes={}
    for name,fn in funcs.items():
        p=ROOT/name;old=p.read_text(encoding='utf-8');new=fn(old)
        if fn(new)!=new:raise ValueError(f'Non-idempotent patch: {name}')
        changes[name]=new
    with tempfile.TemporaryDirectory() as td:
        for name,new in changes.items():
            p=Path(td)/Path(name).name;p.write_text(new,encoding='utf-8')
            subprocess.run(['node','--check',str(p)],check=True)
    for name,new in changes.items():
        p=ROOT/name
        if p.read_text(encoding='utf-8')!=new:p.write_text(new,encoding='utf-8');print('Updated',name)
        else:print('Already applied',name)
    print('Shared filled contour renderer ready; rebuild Lite with scripts/build_swifttec_lite.py.')

if __name__=='__main__':main()
