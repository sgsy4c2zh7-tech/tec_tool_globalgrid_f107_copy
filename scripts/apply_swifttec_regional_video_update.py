#!/usr/bin/env python3
"""Apply V3+V4 to the current V2/V3 SWIFT-TEC sources, preserving existing features."""
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MARKER = '// SWIFT-REGIONAL-VIDEO-V3'
V2 = '// SWIFT-CONTOUR-VIDEO-FIX-V2'
ADDONS = ['docs/js/swifttec_v4_archive_dop.js', 'docs/js/contours.js']
MOVIES = ['legacy', 'multi']
V4 = '// SWIFT-REGIONAL-VIDEO-V4'

def replace(s, old, new, count=1):
    if s.count(old) != count:
        raise ValueError(f'Expected {count} occurrence(s), got {s.count(old)}: {old[:150]!r}')
    return s.replace(old, new)

def require(s, fragments):
    for fragment in fragments:
        if fragment not in s:
            raise ValueError(f'Missing required code: {fragment[:150]!r}')

def patch_addon(s):
    require(s, [V2])
    if MARKER not in s:
        s = replace(s, '  let swiftContourResult = null;',
            '  '+MARKER+'\n  let swiftContourVideoIntervalM = 2;\n  let swiftContourResult = null;')
        s = replace(s, '  window.swiftContourCaptureFrame = function(index, mode) {',
            '  window.swiftContourCaptureFrame = function(index, mode, intervalM = 2, force = false) {')
        s = replace(s, "    if (!swiftContourVideo) throw new Error('Contour capture requires video mode');", """    if (!swiftContourVideo) throw new Error('Contour capture requires video mode');
    if (intervalM !== 1 && intervalM !== 2) throw new Error(`Unsupported video interval: ${intervalM}`);
    swiftContourVideoIntervalM = intervalM;
    const expectedStep = mode === 'tec' ? 5 : intervalM;""")
        s = replace(s, '    if (!swiftContourResult || swiftContourResult.index !== index || swiftContourResult.mode !== mode) {',
            '    if (force || !swiftContourResult || swiftContourResult.index !== index || swiftContourResult.mode !== mode || swiftContourResult.step !== expectedStep) {')
        s = replace(s, '    if (!swiftContourResult || swiftContourResult.index !== index || swiftContourResult.mode !== mode ||\n',
            '    if (!swiftContourResult || swiftContourResult.index !== index || swiftContourResult.mode !== mode || swiftContourResult.step !== expectedStep ||\n')
        s = replace(s, "step=swiftContourVideo?(mode==='tec'?5:2):swiftContourIntervals[mode]",
            "step=swiftContourVideo?(mode==='tec'?5:swiftContourVideoIntervalM):swiftContourIntervals[mode]")
    require(s, ['let swiftContourVideoIntervalM = 2;', 'function(index, mode, intervalM = 2, force = false)', 'swiftContourResult.step !== expectedStep', "mode==='tec'?5:swiftContourVideoIntervalM", 'tec: 5, gps: 2, gdoptec: 2, pdoptec: 2, hdoptec: 2, vdoptec: 2'])
    return s

INTERVAL = {
    'legacy': 'target.key === "noaa_global" ? 2 : 1',
    'multi': 'view.key === "japan_close" ? 1 : 2',
    'isee_local': '1',
    'storm_horizontal': '1',
    'noaa_japan_h2_limited': '1',
}

HORIZONTAL = '''  {
    key: "horizontal",
    mapMode: "hdoptec",
    label: "GPS HDOP × L1 horizontal error",
    suffix: "horizontal_error",
    needsGpsDop: true,
    onlyViews: ["japan_close"],
  },
'''

def patch_movie_v3(s, name):
    require(s, [V2])
    interval = INTERVAL[name]
    if MARKER not in s:
        s = replace(s, V2, V2+'\n    '+MARKER)
        s, n = re.subn(r'(?m)^( +)let frameNo = 0;$', lambda m: m[1]+f'const contourIntervalM = {interval};\n'+m[0], s)
        if n != 1: raise ValueError(f'{name}: expected one frame counter')
        s = replace(s, 'page.evaluate(async ({idx, mode}) => {', 'page.evaluate(async ({idx, mode, intervalM, force}) => {')
        s = replace(s, 'return window.swiftContourCaptureFrame(idx, mode);', 'return window.swiftContourCaptureFrame(idx, mode, intervalM, force);')
        s = replace(s, '}, {idx, mode: movieType.mapMode});', '}, {idx, mode: movieType.mapMode, intervalM: contourIntervalM, force: frameNo === 0});')
        s, n = re.subn(r'(?m)^( +)frames: indices.length,$', lambda m: m[0]+'\n'+m[1]+'contour_interval_m: contourIntervalM,\n'+m[1]+'contour_frames_with_lines: contourFrames,\n'+m[1]+'contour_capped_frames: truncatedContourFrames,', s)
        if n != 1: raise ValueError(f'{name}: expected one movie metadata entry')
        if name == 'legacy':
            s = replace(s, '    // Add horizontal error only to the NOAA Japan target.\n    onlyTargets: ["noaa_japan"],', '    // Horizontal error is generated for all three targets.\n    onlyTargets: ["noaa_global", "isee_japan", "noaa_japan"],')
            s = replace(s, ' *   NOAA Global: L1 + VDOP×L1 vertical error', ' *   NOAA Global: L1 + HDOP×L1 horizontal + VDOP×L1 vertical error')
            s = replace(s, ' *   ISEE Japan: L1 + VDOP×L1 vertical error', ' *   ISEE Japan: L1 + HDOP×L1 horizontal + VDOP×L1 vertical error')
            for prefix in ['noaa', 'isee']:
                anchor = f'      {prefix}_l1_error: fileFor(day, "{prefix}", "l1_error"),'
                s = replace(s, anchor, anchor+f'\n      {prefix}_horizontal_error: fileFor(day, "{prefix}", "horizontal_error"),')
                anchor = f'      {prefix}_l1_error: "data/videos_legacy/latest/{prefix}_l1_error.mp4",'
                s = replace(s, anchor, anchor+f'\n      {prefix}_horizontal_error: "data/videos_legacy/latest/{prefix}_horizontal_error.mp4",')
        elif name == 'multi':
            s = replace(s, '  {\n    key: "vertical",\n    mapMode: "vdoptec",', HORIZONTAL+'  {\n    key: "vertical",\n    mapMode: "vdoptec",')
            s = replace(s, '      for (const movieType of MOVIE_TYPES) {', '      for (const movieType of MOVIE_TYPES) {\n        if (movieType.onlyViews && !movieType.onlyViews.includes(view.key)) continue;', count=2)
            s = replace(s, 'mapMode === "vdoptec" ? "doptec" : "gps"', '["hdoptec", "vdoptec"].includes(mapMode) ? "doptec" : "gps"', count=2)
            s = replace(s, '          gps_only_for_vertical_error: movieType.key === "vertical",', '          gps_only_for_vertical_error: movieType.key === "vertical",\n          gps_only_for_dop_error: movieType.needsGpsDop,')
            s = replace(s, '      gps_constellation_only_for_vertical_error: true,', '      gps_constellation_only_for_vertical_error: true,\n      gps_constellation_only_for_dop_error: true,\n      horizontal_metric: "GPS HDOP × L1 horizontal error",')
            s = replace(s, ' * Generates exactly six videos per run:', ' * Generates seven videos per run:')
            s = replace(s, ' *   - ISEE Japan Close: L1 + GPS VDOP×L1', ' *   - ISEE Japan Close: L1 + GPS HDOP×L1 + GPS VDOP×L1')
            # Existing manifest paths referenced an old directory; match actual output root.
            s = replace(s, '`data/videos/archive/${run.day}/${slot}/${name}`', '`data/videos_multi/archive/${run.day}/${slot}/${name}`')
            s = replace(s, '`data/videos/latest/${fileName}`', '`data/videos_multi/latest/${fileName}`')
    require(s, [f'const contourIntervalM = {interval};', 'swiftContourCaptureFrame(idx, mode, intervalM, force)', 'intervalM: contourIntervalM, force: frameNo === 0', 'contour_interval_m: contourIntervalM,'])
    if name == 'legacy':
        require(s, ['onlyTargets: ["noaa_global", "isee_japan", "noaa_japan"]', 'noaa_horizontal_error: fileFor', 'isee_horizontal_error: fileFor', 'data/videos_legacy/latest/noaa_horizontal_error.mp4', 'data/videos_legacy/latest/isee_horizontal_error.mp4'])
    elif name == 'multi':
        require(s, ['onlyViews: ["japan_close"]', 'data/videos_multi/latest/${fileName}', 'data/videos_multi/archive/${run.day}/${slot}/${name}'])
        if s.count('if (movieType.onlyViews && !movieType.onlyViews.includes(view.key)) continue;') != 2:
            raise ValueError('Multi-region render/manifest filters not synchronized')
    return s


NEW_VIEWS = '''  // NOAA Thailand / mainland Southeast Asia
  {
    key: "thailand",
    sources: ["noaa"],
    label: "Thailand / Mainland Southeast Asia",
    camera: {
      type: "fitBounds",
      bounds: [[5.3, 96.0], [21.0, 106.5]],
      padding: [18, 18],
    },
    thresholds: [5, 10, 20, 30],
  },

  // NOAA Taiwan / Okinawa and the Ryukyu Islands
  {
    key: "taiwan_okinawa",
    sources: ["noaa"],
    label: "Taiwan / Okinawa",
    camera: {
      type: "fitBounds",
      bounds: [[21.0, 118.5], [28.8, 129.8]],
      padding: [18, 18],
    },
    thresholds: [5, 10, 20, 30],
  },

'''

REGIONAL_INTERVAL = '["japan_close", "thailand", "taiwan_okinawa"].includes(view.key) ? 1 : 2'

def patch_movie(s, name):
    if name != 'multi':
        return patch_movie_v3(s, name)
    if V4 not in s:
        s = patch_movie_v3(s, name)
        s = replace(s, MARKER, MARKER+'\n    '+V4)
        s = replace(s, '  // NOAA Philippines / South China Sea', NEW_VIEWS+'  // NOAA Philippines / South China Sea')
        s = replace(s, 'onlyViews: ["japan_close"],', 'onlyViews: ["japan_close", "thailand", "taiwan_okinawa"],')
        s = replace(s, 'const contourIntervalM = view.key === "japan_close" ? 1 : 2;', f'const contourIntervalM = {REGIONAL_INTERVAL};')
        s = replace(s, ' * Generates seven videos per run:', ' * Generates 13 videos per run:')
        s = replace(s, ' *   - NOAA Philippines: L1 + GPS VDOP×L1', ' *   - NOAA Philippines: L1 + GPS VDOP×L1\n *   - NOAA Thailand: L1 + GPS HDOP×L1 + GPS VDOP×L1\n *   - NOAA Taiwan / Okinawa: L1 + GPS HDOP×L1 + GPS VDOP×L1')
    require(s, [V2, MARKER, V4, 'key: "thailand"', 'key: "taiwan_okinawa"', 'onlyViews: ["japan_close", "thailand", "taiwan_okinawa"]', f'const contourIntervalM = {REGIONAL_INTERVAL};', 'swiftContourCaptureFrame(idx, mode, intervalM, force)', 'data/videos_multi/latest/${fileName}', 'data/videos_multi/archive/${run.day}/${slot}/${name}', 'contour_interval_m: contourIntervalM,'])
    for k in ['thailand', 'taiwan_okinawa']:
        if s.count(f'key: "{k}",') != 1:
            raise ValueError(f'Duplicate or missing view: {k}')
    if s.count('if (movieType.onlyViews && !movieType.onlyViews.includes(view.key)) continue;') != 2:
        raise ValueError('Multi-region render/manifest filters not synchronized')
    return s

def main():
    planned = {}
    for p in ADDONS:
        planned[p] = patch_addon((ROOT / p).read_text(encoding='utf-8'))
    if planned[ADDONS[0]].count('drawSwiftContours(frame, cfg);') != 1:
        raise ValueError('Expected integrated contour renderer hook')
    for name in MOVIES:
        p = f'scripts/render_forecast_videos_{name}.mjs'
        planned[p] = patch_movie((ROOT / p).read_text(encoding='utf-8'), name)
    # Syntax-check the entire candidate files and idempotence before any source is modified.
    with tempfile.TemporaryDirectory() as td:
        for n, (p, s) in enumerate(planned.items()):
            t = Path(td) / f'{n}{Path(p).suffix}'
            t.write_text(s, encoding='utf-8')
            subprocess.run(['node', '--check', str(t)], check=True)
            again = patch_addon(s) if p in ADDONS else patch_movie(s, Path(p).stem.removeprefix('render_forecast_videos_'))
            if again != s: raise ValueError(f'Non-idempotent patch: {p}')
    for p, s in planned.items():
        target = ROOT / p
        if target.read_text(encoding='utf-8') != s:
            target.write_text(s, encoding='utf-8')
            print('Updated:', p)
        else:
            print('Already applied:', p)
    print('Legacy: 9 movies (global 2 m; ISEE/NOAA Japan 1 m).')
    print('Multi-region: 13 movies (Japan Close, Thailand, Taiwan/Okinawa 1 m; East Asia/Philippines 2 m).')
    print('Browser defaults unchanged. Retired workflow schedules are controlled by the separate YAML files.')

if __name__ == '__main__':
    main()
