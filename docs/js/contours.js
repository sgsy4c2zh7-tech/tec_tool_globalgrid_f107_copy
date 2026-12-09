  // SWIFT-TEC contours: same grid and units as the active heatmap.
  const swiftContourIntervals = { tec: 5, gps: 2, gdoptec: 2, pdoptec: 2, hdoptec: 2, vdoptec: 2 };
  let swiftContoursEnabled = true;
  // SWIFT-CONTOUR-VIDEO-FIX-V2
  const swiftContourVideo = window.__swiftContourVideoMode === true;
  // SWIFT-REGIONAL-VIDEO-V3
  let swiftContourVideoIntervalM = 2;
  let swiftContourResult = null;
  function swiftContourReport(status, extra = {}) {
    swiftContourResult = {status, index: currentStepIndex, mode: swiftContourGetMode(),
      levels: 0, segments: 0, labels: 0, ...extra};
    return swiftContourResult;
  }
  // Expose a narrow, read/refresh-only interface for the headless renderer.
  window.swiftContourCaptureFrame = function(index, mode, intervalM = 2, force = false) {
    if (!swiftContourVideo) throw new Error('Contour capture requires video mode');
    if (intervalM !== 1 && intervalM !== 2) throw new Error(`Unsupported video interval: ${intervalM}`);
    swiftContourVideoIntervalM = intervalM;
    const expectedStep = mode === 'tec' ? 5 : intervalM;
    if (currentStepIndex !== index || swiftContourGetMode() !== mode) {
      throw new Error(`Contour frame mismatch: expected ${index}/${mode}, got ${currentStepIndex}/${swiftContourGetMode()}`);
    }
    if (force || !swiftContourResult || swiftContourResult.index !== index || swiftContourResult.mode !== mode || swiftContourResult.step !== expectedStep) {
      swiftContourResult = null;
      drawTecOverlay();
    }
    if (!swiftContourResult || swiftContourResult.index !== index || swiftContourResult.mode !== mode || swiftContourResult.step !== expectedStep ||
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

  // Browser settings persist locally; unattended video browsers use the defaults above.
  try {
    const saved = JSON.parse(localStorage.getItem('swifttec_contours_v1') || '{}');
    for (const mode of Object.keys(swiftContourIntervals)) {
      const v = Number(saved.intervals?.[mode]);
      if (Number.isFinite(v) && v >= 0.01) swiftContourIntervals[mode] = v;
    }
    if (typeof saved.enabled === 'boolean') swiftContoursEnabled = saved.enabled;
  } catch {}
  function swiftContourSave() {
    try { localStorage.setItem('swifttec_contours_v1', JSON.stringify({enabled:swiftContoursEnabled, intervals:swiftContourIntervals})); } catch {}
  }
  let swiftContourControl = null;
  let swiftContourInput = null;
  let swiftContourStatus = null;
  let swiftContourToggle = null;
  let swiftContourMode = null;
  function swiftContourGetMode() { return normalizeDopMode(mapMode); }
  function swiftContourSetup() {
    if (!swiftContourControl) {
      swiftContourControl = L.control({position: 'topright'});
      swiftContourControl.onAdd = function () {
        const div = L.DomUtil.create('div', 'leaflet-bar swift-contour-controls');
        div.style.cssText = 'background:rgba(255,255,255,.95);color:#172033;padding:6px 8px;font:12px/1.4 sans-serif;border-radius:5px;';
        div.innerHTML = '<label><input type="checkbox" checked> Contours</label><br><label>Interval <input type="number" min="0.01" step="any" style="width:58px"> <span class="swift-contour-unit"></span></label><div class="swift-contour-status" style="font-size:10px;max-width:160px"></div>';
        swiftContourToggle = div.querySelector('input[type=checkbox]');
        swiftContourInput = div.querySelector('input[type=number]');
        swiftContourStatus = div.querySelector('.swift-contour-status');
        swiftContourToggle.checked = swiftContoursEnabled;
        swiftContourToggle.addEventListener('change', () => { swiftContoursEnabled = swiftContourToggle.checked; swiftContourSave(); requestDraw(); });
        swiftContourInput.addEventListener('change', () => {
          const mode = swiftContourGetMode();
          const v = Number(swiftContourInput.value);
          if (Number.isFinite(v) && v >= 0.01 && Object.hasOwn(swiftContourIntervals, mode)) swiftContourIntervals[mode] = v;
          swiftContourInput.value = swiftContourIntervals[mode] ?? '';
          swiftContourSave(); requestDraw();
        });
        L.DomEvent.disableClickPropagation(div); L.DomEvent.disableScrollPropagation(div);
        return div;
      };
      swiftContourControl.addTo(map);
    }
    const mode = swiftContourGetMode();
    const supported = Object.hasOwn(swiftContourIntervals, mode);
    const div = swiftContourControl.getContainer();
    div.style.display = supported ? '' : 'none';
    swiftContourLayout(div);
    if (mode !== swiftContourMode) {
      swiftContourMode = mode;
      swiftContourInput.value = swiftContourIntervals[mode] ?? '';
      div.querySelector('.swift-contour-unit').textContent = mode === 'tec' ? 'TECU' : 'm';
    }
    return supported && (swiftContourVideo || swiftContoursEnabled);
  }
  // Marching squares in geographic coordinates. Missing corners are never filled.
  // Corner order: bottom-left, bottom-right, top-right, top-left (grid order).
  function swiftContourCell(values, points, level) {
    if (!values.every(Number.isFinite)) return [];
    const hits = [];
    for (let k=0; k<4; k++) {
      const next=(k+1)%4, a=values[k], b=values[next];
      if ((a >= level) === (b >= level)) continue;
      const f=(level-a)/(b-a);
      hits.push([points[k][0]+f*(points[next][0]-points[k][0]), points[k][1]+f*(points[next][1]-points[k][1])]);
    }
    if (hits.length===2) return [[hits[0],hits[1]]];
    if (hits.length===4) {
      const d=(values[0]-level)*(values[2]-level)-(values[1]-level)*(values[3]-level);
      return d>=0 ? [[hits[0],hits[1]],[hits[2],hits[3]]] : [[hits[0],hits[3]],[hits[1],hits[2]]];
    }
    return [];
  }
  // Liang-Barsky clipping: labels can be placed on visible segments even at high zoom.
  function swiftContourClip(a,b,w,h,margin=0) {
    const dx=b.x-a.x, dy=b.y-a.y;
    let lo=0, hi=1;
    for (const [p,q] of [[-dx,a.x-margin],[dx,w-margin-a.x],[-dy,a.y-margin],[dy,h-margin-a.y]]) {
      if (p===0) { if(q<0) return null; continue; }
      const t=q/p;
      if(p<0) lo=Math.max(lo,t); else hi=Math.min(hi,t);
      if(lo>hi) return null;
    }
    return [{x:a.x+lo*dx,y:a.y+lo*dy},{x:a.x+hi*dx,y:a.y+hi*dy}];
  }
  function drawSwiftContours(frame,cfg) {
    swiftContourReport('not-ready');
    if (!swiftContourSetup()) { if(swiftContourStatus) swiftContourStatus.textContent=''; return swiftContourReport('disabled'); }
    const mode=swiftContourGetMode(), step=swiftContourVideo?(mode==='tec'?5:swiftContourVideoIntervalM):swiftContourIntervals[mode], unit=mode==='tec'?'TECU':'m';
    const w=tecCanvas.width,h=tecCanvas.height;
    if(w<1||h<1) return;
    const lat=gGrid.latArr,lon=gGrid.lonArr;
    const vals=Array.from({length:gGrid.nLat},(_,i)=>Array.from({length:gGrid.nLon},(_,j)=>{
      const raw=frame?.[i]?.[j];
      if(raw==null || !Number.isFinite(Number(raw))) return NaN;
      const v=modeValue(Number(raw),i,j,cfg);
      return Number.isFinite(v)?v:NaN;
    }));
    // Restrict work to visible grid cells; never infer values outside the data domain.
    const visible=map.getBounds();
    const cells=[]; let min=Infinity,max=-Infinity;
    for(let i=0;i<lat.length-1;i++) {
      if(Math.max(lat[i],lat[i+1])<visible.getSouth() || Math.min(lat[i],lat[i+1])>visible.getNorth()) continue;
      for(let j=0;j<lon.length-1;j++) {
        if(Math.max(lon[j],lon[j+1])<visible.getWest() || Math.min(lon[j],lon[j+1])>visible.getEast()) continue;
        const v=[vals[i][j],vals[i][j+1],vals[i+1][j+1],vals[i+1][j]];
        if(!v.every(Number.isFinite)) continue;
        const low=Math.min(...v),high=Math.max(...v);
        if(low===high) continue;
        min=Math.min(min,low);max=Math.max(max,high);
        cells.push({v,low,high,p:[[lat[i],lon[j]],[lat[i],lon[j+1]],[lat[i+1],lon[j+1]],[lat[i+1],lon[j]]]});
      }
    }
    if(!cells.length) {swiftContourStatus.textContent='No visible contour';return swiftContourReport('no-valid-varying-cells',{step,unit});}
    const first=Math.max(1,Math.ceil(min/step)), naturalLast=Math.floor(max/step);
    // Preserve exact intervals, but avoid an extreme outlier disabling the entire frame.
    const last=Math.min(naturalLast,first+199), truncated=last<naturalLast;
    const lines=new Map();
    for(const cell of cells) {
      const start=Math.max(first,Math.ceil(cell.low/step)),end=Math.min(last,Math.floor(cell.high/step));
      for(let k=start;k<=end;k++) {
        for(const [a,b] of swiftContourCell(cell.v,cell.p,k*step)) {
          const segment=swiftContourClip(map.latLngToContainerPoint(a),map.latLngToContainerPoint(b),w,h);
          if(!segment || Math.hypot(segment[1].x-segment[0].x,segment[1].y-segment[0].y)<0.1) continue;
          if(!lines.has(k)) lines.set(k,[]);
          lines.get(k).push(segment);
        }
      }
    }
    const segmentsCount=Array.from(lines.values()).reduce((n,ss)=>n+ss.length,0);
    swiftContourStatus.textContent=(lines.size ? `${step} ${unit} interval` : 'No visible contour')+(truncated?` / above ${Number((last*step).toPrecision(8))} omitted`: '');
    let labelCount=0;
    const ctx=tecCtx;
    ctx.save();
    try {
      ctx.globalAlpha=1;ctx.lineCap='round';ctx.lineJoin='round';
      ctx.beginPath();
      for(const segments of lines.values()) for(const [a,b] of segments){ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);}
      ctx.lineWidth=2.4;ctx.strokeStyle='rgba(255,255,255,.82)';ctx.stroke();
      ctx.lineWidth=1.05;ctx.strokeStyle='rgba(18,25,36,.88)';ctx.stroke();
      ctx.font='bold 12px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
      const occupied=swiftContourOccupied(w,h);
      const overlaps=(r)=>occupied.some(o=>r.x<o.x+o.w&&r.x+r.w>o.x&&r.y<o.y+o.h&&r.y+r.h>o.y);
      // First pass: one label for every visible level, starting with the longest segment.
      // Subsequent passes repeat labels on long lines, respecting screen-space collisions.
      const candidates=[];
      for(const [k,segments] of lines) {
        const value=Number((k*step).toPrecision(12));
        const text=`${value} ${unit}`, tw=ctx.measureText(text).width+10;
        const pts=[];
        for(const [a,b] of segments) {
          const clip=swiftContourClip(a,b,w,h,Math.max(13,tw/2+4));
          if(!clip) continue;
          const [p,q]=clip, length=Math.hypot(q.x-p.x,q.y-p.y);
          for(const f of [0.5,0.15,0.85]) pts.push({x:p.x+(q.x-p.x)*f,y:p.y+(q.y-p.y)*f,length});
        }
        pts.sort((a,b)=>b.length-a.length);
        candidates.push({text,tw,pts,used:[]});
      }
      candidates.sort((a,b)=>(b.pts[0]?.length||0)-(a.pts[0]?.length||0));
      for(let pass=0;pass<4;pass++) for(const c of candidates) {
        for(const p of c.pts) {
          if(c.used.some(o=>Math.hypot(o.x-p.x,o.y-p.y)<150)) continue;
          const r={x:p.x-c.tw/2,y:p.y-10,w:c.tw,h:20};
          if(overlaps(r)) continue;
          occupied.push({x:r.x-5,y:r.y-5,w:r.w+10,h:r.h+10});c.used.push(p);labelCount++;
          ctx.lineWidth=3.5;ctx.strokeStyle='rgba(255,255,255,.98)';ctx.strokeText(c.text,p.x,p.y);
          ctx.fillStyle='#101827';ctx.fillText(c.text,p.x,p.y);
          break;
        }
      }
    } finally {ctx.restore();}
    return swiftContourReport(segmentsCount?'drawn':'no-crossings',{step,unit,levels:lines.size,segments:segmentsCount,labels:labelCount,truncated});
  }
