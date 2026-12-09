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
