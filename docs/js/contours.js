  // SWIFT-TEC contours: same grid and units as the active heatmap.
  const swiftContourIntervals = { tec: 5, gps: 2, gdoptec: 2, pdoptec: 2, hdoptec: 2, vdoptec: 2, gdop: 1, pdop: 1, hdop: 1, vdop: 1, tdop: 1 };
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
      div.querySelector('.swift-contour-unit').textContent = mode === 'tec' ? 'TECU' : mode.endsWith('tec') || mode === 'gps' ? 'm' : 'DOP';
    }
    return supported && (swiftContourVideo || swiftContoursEnabled);
  }
  // SWIFT-FILLED-CONTOURS-V1: same triangular interpolation for fills and isolines.
  // The four existing user-selected colors remain; a fifth band is derived between
  // the middle colors (yellow for the classic blue/cyan/orange/red video palette).
  function swiftBandDefinition(s) {
    const limits = (s?.limits || []).map(Number);
    const colors = (s?.colors || []).map(String);
    if (limits.length !== 4 || !limits.every(Number.isFinite) ||
        limits.some((v,i)=>i>0 && v<=limits[i-1]) || colors.length!==4 ||
        !colors.every(c=>/^#[\da-f]{6}$/i.test(c))) return null;
    const a=colors[1].toLowerCase(), b=colors[2].toLowerCase();
    const classic=(a==='#00e5e5'&&b==='#ff9f0a')||(b==='#00e5e5'&&a==='#ff9f0a');
    const middle=classic?'#ffdc00':'#'+[1,3,5].map(i=>Math.round((parseInt(a.slice(i,i+2),16)+parseInt(b.slice(i,i+2),16))/2).toString(16).padStart(2,'0')).join('');
    const bandColors=[colors[0],colors[1],middle,colors[2],colors[3]];
    const fmt=v=>String(Number(v.toPrecision(12)));
    const unit=s.unit?` ${s.unit}`:'';
    const labels=[`< ${fmt(limits[0])}${unit}`,...limits.slice(0,-1).map((v,i)=>`${fmt(v)} – < ${fmt(limits[i+1])}${unit}`),`≥ ${fmt(limits[3])}${unit}`];
    return {limits,colors:bandColors,labels,unit:s.unit||''};
  }
  window.swiftFilledBandsV1=swiftBandDefinition;
  function swiftFilledScale() {
    const band=swiftBandDefinition(window.swiftFilledScaleInputV1?.());
    if (!band) throw new Error('Filled contour scale is unavailable or invalid');
    return band;
  }
  function swiftBandIndex(limits,v) {
    let k=0;while(k<limits.length&&v>=limits[k])k++;return k;
  }
  function swiftBandCross(a,b,level) {
    // Order the endpoints so adjacent triangles produce identical edge crossings.
    if(a.v>b.v) [a,b]=[b,a];
    const t=(level-a.v)/(b.v-a.v);
    return {x:a.x+(b.x-a.x)*t,y:a.y+(b.y-a.y)*t,v:level};
  }
  function swiftBandClipAbove(tri,level) {
    const poly=[];
    for(let i=0;i<tri.length;i++) {
      const a=tri[i],b=tri[(i+1)%tri.length];
      if(a.v>=level)poly.push(a);
      if((a.v>=level)!==(b.v>=level))poly.push(swiftBandCross(a,b,level));
    }
    return poly;
  }
  function swiftBandTriangleLine(tri,level) {
    const hits=[];
    for(let i=0;i<3;i++) {
      const a=tri[i],b=tri[(i+1)%3];
      if((a.v>=level)!==(b.v>=level))hits.push(swiftBandCross(a,b,level));
    }
    if(hits.length!==2 || (hits[0].x===hits[1].x&&hits[0].y===hits[1].y))return null;
    return hits;
  }
  function swiftBandAddPolygon(path,poly) {
    if(poly.length<3)return;
    path.moveTo(poly[0].x,poly[0].y);
    for(let i=1;i<poly.length;i++)path.lineTo(poly[i].x,poly[i].y);
    path.closePath();
  }
  let swiftBandCanvas=null;
  function swiftBandPaint(paths,colors,w,h) {
    if(!swiftBandCanvas)swiftBandCanvas=document.createElement('canvas');
    if(swiftBandCanvas.width!==w)swiftBandCanvas.width=w;
    if(swiftBandCanvas.height!==h)swiftBandCanvas.height=h;
    const ctx=swiftBandCanvas.getContext('2d');
    ctx.globalAlpha=1;ctx.clearRect(0,0,w,h);
    // Paint cumulative superlevel regions opaquely; apply the user opacity once.
    // This avoids multiplying opacity when adjacent or nested bands overlap.
    for(let i=0;i<paths.length;i++){ctx.fillStyle=colors[i];ctx.fill(paths[i]);}
    tecCtx.save();
    try{tecCtx.globalAlpha=tecAlpha;tecCtx.drawImage(swiftBandCanvas,0,0);}finally{tecCtx.restore();}
  }
  function swiftFilledLegendV1() {
    const legend=map?.getContainer()?.querySelector('.tec-legend');
    if(!legend)return;
    const band=swiftFilledScale(),mode=swiftContourGetMode();
    const signature=JSON.stringify([mode,band.limits,band.colors,band.unit]);
    let panel=legend.querySelector('.swift-filled-band-legend');
    // Old gradient painters can still access their original nodes, but are hidden.
    for(const el of legend.querySelectorAll('#legendBar,.tec-legend-labels,.swift-video-japan-scale'))el.style.setProperty('display','none','important');
    if(panel?.dataset.signature===signature)return;
    if(!panel){panel=document.createElement('div');panel.className='swift-filled-band-legend';legend.appendChild(panel);}
    panel.dataset.signature=signature;
    panel.style.cssText='display:grid;gap:4px;margin:4px 0 1px;font:600 12px/1.25 system-ui,sans-serif;color:#f8fafc;';
    panel.replaceChildren();
    // Largest numerical band first, consistent with the previous vertical legend.
    for(let i=4;i>=0;i--){
      const row=document.createElement('div');row.style.cssText='display:flex;align-items:center;gap:6px;white-space:nowrap;';
      const swatch=document.createElement('span');swatch.style.cssText='display:inline-block;width:19px;height:13px;border:1px solid #94a3b8;border-radius:2px;flex:none;';swatch.style.background=band.colors[i];
      const txt=document.createElement('span');txt.textContent=band.labels[i];row.append(swatch,txt);panel.appendChild(row);
    }
  }
  window.swiftRenderFilledLegendV1=swiftFilledLegendV1;
  function swiftFilledField(frame,cfg,mode,w,h,band,showLines,step) {
    const paths=Array.from({length:5},()=>new Path2D()),lines=new Map();
    const lat=gGrid.latArr,lon=gGrid.lonArr;
    const metric=metricForMode(mode);
    // One DOP cache lookup per frame rather than rebuilding the satellite key for each grid vertex.
    const dopFrame=metric?getDopAllFrame(currentStepIndex):null;
    const dopValues=metric?dopFrame?.[metric]:null;
    const isDopOnly=metric&&!mode.endsWith('tec');
    const discrete=mode==='satcount';
    const value=(i,j)=>{
      if(isDopOnly){const d=dopValues?.[i]?.[j];return Number.isFinite(d)?d:NaN;}
      const r=frame?.[i]?.[j];if(r==null||!Number.isFinite(Number(r)))return NaN;
      const raw=Number(r);
      if(mode==='gps')return raw*cfg.kL1;
      if(metric){const d=dopValues?.[i]?.[j];return Number.isFinite(d)?d*raw*cfg.kL1:NaN;}
      return raw;
    };
    if(lat.length<2||lon.length<2)return {lines,truncated:false,validCells:0};
    // Leaflet EPSG:3857 has separable X(longitude), Y(latitude). Project each axis once.
    const xs=Array.from(lon,x=>map.latLngToContainerPoint([lat[0],x]).x);
    const ys=Array.from(lat,y=>map.latLngToContainerPoint([y,lon[0]]).y);
    const rows=[],cols=[];
    for(let i=0;i<ys.length-1;i++)if(Math.max(ys[i],ys[i+1])>=0&&Math.min(ys[i],ys[i+1])<=h&&ys[i]!==ys[i+1])rows.push(i);
    for(let j=0;j<xs.length-1;j++)if(Math.max(xs[j],xs[j+1])>=0&&Math.min(xs[j],xs[j+1])<=w&&xs[j]!==xs[j+1])cols.push(j);
    const vals=new Map();
    function vertex(i,j){const key=i*lon.length+j;if(!vals.has(key))vals.set(key,{x:xs[j],y:ys[i],v:value(i,j)});return vals.get(key);}
    const triangles=[];let min=Infinity,max=-Infinity,validCells=0;
    for(const i of rows)for(const j of cols){
      const a=vertex(i,j),b=vertex(i,j+1),c=vertex(i+1,j+1),d=vertex(i+1,j);
      if(discrete){
        // Satellite counts are categorical integers. No interpolation into fractional counts.
        if(!Number.isFinite(a.v))continue;
        const k=swiftBandIndex(band.limits,a.v),x=Math.min(a.x,c.x),y=Math.min(a.y,c.y),rw=Math.abs(c.x-a.x),rh=Math.abs(c.y-a.y);
        for(let n=0;n<=k;n++)paths[n].rect(x,y,rw,rh);
        validCells++;continue;
      }
      // Missing data is never extrapolated. Keep each fully observed triangle only.
      const ts=[[a,b,c],[a,c,d]];let valid=false;
      for(const tri of ts){
        if(!tri.every(p=>Number.isFinite(p.v)))continue;
        valid=true;swiftBandAddPolygon(paths[0],tri);
        const low=Math.min(...tri.map(p=>p.v)),high=Math.max(...tri.map(p=>p.v));
        min=Math.min(min,low);max=Math.max(max,high);
        for(let k=0;k<4;k++){
          const level=band.limits[k];if(level>high)break;
          swiftBandAddPolygon(paths[k+1],level<=low?tri:swiftBandClipAbove(tri,level));
        }
        if(showLines&&high>low)triangles.push({tri,low,high});
      }
      if(valid)validCells++;
    }
    swiftBandPaint(paths,band.colors,w,h);
    if(!showLines||!triangles.length)return {lines,truncated:false,validCells};
    const first=Math.max(1,Math.ceil(min/step)),naturalLast=Math.floor(max/step);
    const last=Math.min(naturalLast,first+199),truncated=last<naturalLast;
    // A color boundary is always included even if it does not coincide with the
    // user interval or lies outside the regular 200-level performance guard.
    const regular=[];
    for(let n=0;n<200&&first+n<=last;n++)regular.push(Number(((first+n)*step).toPrecision(12)));
    const levels=Array.from(new Set([...regular,...band.limits])).sort((a,b)=>a-b);
    for(const {tri,low,high} of triangles){
      // Binary search first crossing. Do not iterate all 200 levels for every triangle.
      let lo=0,hi=levels.length;while(lo<hi){const m=(lo+hi)>>1;if(levels[m]<=low)lo=m+1;else hi=m;}
      for(let k=lo;k<levels.length&&levels[k]<=high;k++){
        const level=levels[k],hit=swiftBandTriangleLine(tri,level);if(!hit)continue;
        const seg=swiftContourClip(hit[0],hit[1],w,h);
        if(!seg||Math.hypot(seg[1].x-seg[0].x,seg[1].y-seg[0].y)<0.1)continue;
        if(!lines.has(level))lines.set(level,[]);lines.get(level).push(seg);
      }
    }
    return {lines,truncated,validCells};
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
        const value=Number(k.toPrecision(12));
        const text=unit?`${value} ${unit}`:String(value), tw=ctx.measureText(text).width+10;
        const pts=[];
        const stride=Math.max(1,Math.ceil(segments.length/1600));
        for(let si=0;si<segments.length;si+=stride) {
          const [a,b]=segments[si];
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
    return swiftContourReport(segmentsCount?'drawn':'no-crossings',{step,unit,levels:lines.size,segments:segmentsCount,labels:labelCount,truncated,validCells,filledBands:true});
  }
