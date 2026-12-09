#!/usr/bin/env python3
"""Apply the contour addition to the inspected SWIFT-TEC renderer, or stop safely."""
from pathlib import Path
import sys
root = Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
p = root / 'docs/js/swifttec_v4_archive_dop.js'
s = p.read_text(encoding='utf-8')
if 'function drawSwiftContours(frame,cfg)' in s:
    print('Already applied; no changes.'); sys.exit(0)
anchor = '  function installOverrides() {'
end = '      tecCtx.globalAlpha = 1.0;\n    };\n\n    if (typeof updateLegend'
if s.count(anchor)!=1 or s.count(end)!=1:
    raise SystemExit('Renderer differs from inspected version. No changes made.')
addition = (Path(__file__).resolve().parent / 'docs/js/contours.js').read_text(encoding='utf-8')
s = s.replace(anchor, addition+'\n'+anchor, 1)
s = s.replace(end, '      tecCtx.globalAlpha = 1.0;\n      drawSwiftContours(frame, cfg);\n    };\n\n    if (typeof updateLegend', 1)
p.write_text(s, encoding='utf-8')
print('Patched:', p)
