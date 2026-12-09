/* SWIFT-TEC v4 add-on: 30-day NOAA TEC archive + selectable replay + multi-GNSS DOP/TEC.
   Load this after the original SWIFT-TEC script. */
(function () {
  const TEC_INDEX_URL = "data/tec/index.json";
  const TEC_BASE_URL = "data/tec/";
  const SATELLITE_JS_URL = "vendor/satellite.min.js";
  const KP_AI_COEFF_URL = "data/ai/kp_coefficients.json";
  const KP_AI_PERF_URL = "data/ai/kp_performance.json";
  const KP_AI_GRID_COEFF_URL = "data/ai/kp_grid_coefficients.json";
  const KP_AI_BAND_RESIDUAL_DIR = "data/ai/kp_band_residual/";
  const ISEE_KP_AI_COEFF_URL = "data/ai/isee_japan/kp_coefficients.json";
  const ISEE_KP_AI_PERF_URL = "data/ai/isee_japan/kp_performance.json";
  const ISEE_KP_AI_GRID_COEFF_URL = "data/ai/isee_japan/kp_grid_coefficients.json";

  const GNSS_SOURCES = {
    gps:     { label: "GPS",     url: "data/gnss/gps_latest.tle",     liveUrl: "https://celestrak.org/NORAD/elements/gp.php?GROUP=gps-ops&FORMAT=tle",     checked: true  },
    galileo: { label: "Galileo", url: "data/gnss/galileo_latest.tle", liveUrl: "https://celestrak.org/NORAD/elements/gp.php?GROUP=galileo&FORMAT=tle", checked: false },
    glonass: { label: "GLONASS", url: "data/gnss/glonass_latest.tle", liveUrl: "https://celestrak.org/NORAD/elements/gp.php?GROUP=glo-ops&FORMAT=tle", checked: false },
    beidou:  { label: "BeiDou",  url: "data/gnss/beidou_latest.tle",  liveUrl: "https://celestrak.org/NORAD/elements/gp.php?GROUP=beidou&FORMAT=tle",  checked: false },
    qzss:    { label: "QZSS",    url: "data/gnss/qzss_latest.tle",    liveUrl: "https://celestrak.org/NORAD/elements/gp.php?GROUP=qzss&FORMAT=tle",    checked: true  },
  };

  let archiveIndex = null;
  let gnssSatList = [];
  let gnssLoaded = false;
  let dopFrameCache = new Map();
  let tecInterpCache = new Map();

  let originalDrawTecOverlay = null;
  let originalUpdateLegend = null;
  let originalSampleAtLatLon = null;
  let originalChangeMapMode = null;
  let originalReadTecInputsForForecastApi = null;
  let originalFillForecastStartCandidatesForForecastApi = null;
  let originalBuildNoaaTecTodForForecastApi = null;
  let originalRunForecastForForecastApi = null;
  let forecastTecApiReady = false;
  let forecastTecApiSourceLabel = "Not fetched";

  // data/tecに保存されるTECはNOAA 30分値。UIではTEC系30分、DOP系10分へ展開する。
  const TEC_REPLAY_STEP_MIN = 30;
  const DOP_REPLAY_STEP_MIN = 10;
  const TEC_FORECAST_HOURS = 96;
  const DEFAULT_TEC_FORECAST_BASE_DAYS = 7;
  let rawDisplayFrames = [];
  let activeTimelineStepMin = TEC_REPLAY_STEP_MIN;
  let tecSmoothCache = new Map();
  let selectionVersion = 0;
  let isee10DayBaseForecastActive = false;
  window.swiftNoaaBaseTecForecastActiveV830 = false;
  let iseeBaseKpDisplaySeries = []; // legacy display metadata only

  let kpAiCoefficients = null;
  let kpAiPerformance = null;
  let kpAiGridCoefficients = null;
  const kpBandResidualByMonth = new Map();
  let iseeKpAiCoefficients = null;
  let iseeKpAiPerformance = null;
  let iseeKpAiGridCoefficients = null;
  let kpAiLoaded = false;
  let kpAiLoadError = null;
  let kpAiRenderMode = "hitrate";

  const dopColorScale = [
    { limit: 2,  color: "#00ff00" },
    { limit: 4,  color: "#ffff00" },
    { limit: 8,  color: "#ff9900" },
    { limit: 16, color: "#ff0000" },
  ];

  const dopTecColorScale = [
    { limit: 5,  color: "#00ff00" },
    { limit: 10, color: "#ffff00" },
    { limit: 20, color: "#ff9900" },
    { limit: 40, color: "#ff0000" },
  ];

  const satCountColorScale = [
    { limit: 4,  color: "#ff0000" },
    { limit: 6,  color: "#ff9900" },
    { limit: 8,  color: "#ffff00" },
    { limit: 16, color: "#00ff00" },
  ];

  function c(v, a, b) {
    if (typeof clamp === "function") return clamp(v, a, b);
    return v < a ? a : (v > b ? b : v);
  }

  function isoNoMs(t) {
    if (!(t instanceof Date) || isNaN(t.getTime())) return "--";
    return t.toISOString().replace(".000Z", "Z");
  }

  function setV4Status(msg) {
    const el = document.getElementById("v4ArchiveStatus");
    if (el) el.textContent = msg || "";
    if (typeof logInfo === "function") logInfo(msg || "");
  }

  async function readJsonMaybeGz(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${url}`);
    if (!url.endsWith(".gz")) return await res.json();

    const buf = await res.arrayBuffer();
    if (!("DecompressionStream" in window)) {
      throw new Error("This browser does not support gzip decompression (DecompressionStream). Save as json instead of json.gz: " + url);
    }
    const ds = new DecompressionStream("gzip");
    const stream = new Blob([buf]).stream().pipeThrough(ds);
    const text = await new Response(stream).text();
    return JSON.parse(text);
  }

  async function loadTecArchiveIndex(force = false) {
    if (archiveIndex && !force) return archiveIndex;
    archiveIndex = await readJsonMaybeGz(TEC_INDEX_URL);
    const frames = Array.isArray(archiveIndex.frames) ? archiveIndex.frames : [];
    frames.sort((a, b) => String(a.time_utc).localeCompare(String(b.time_utc)));
    archiveIndex.frames = frames;
    populateArchiveSelectors();
    return archiveIndex;
  }

  function populateArchiveSelectors() {
    const startSel = document.getElementById("archiveStartSelect");
    const endSel = document.getElementById("archiveEndSelect");
    const info = document.getElementById("archiveIndexInfo");
    if (!startSel || !endSel || !archiveIndex) return;

    startSel.innerHTML = "";
    endSel.innerHTML = "";
    const frames = archiveIndex.frames || [];
    for (const f of frames) {
      const label = String(f.time_utc || "").replace(".000Z", "Z");
      const opt1 = document.createElement("option");
      opt1.value = f.time_utc;
      opt1.textContent = label;
      startSel.appendChild(opt1);

      const opt2 = document.createElement("option");
      opt2.value = f.time_utc;
      opt2.textContent = label;
      endSel.appendChild(opt2);
    }

    if (frames.length) {
      startSel.value = frames[Math.max(0, frames.length - 13)].time_utc; // default: roughly latest 24h at 2h step
      endSel.value = frames[frames.length - 1].time_utc;
    }
    if (info) {
      info.textContent = frames.length
        ? `History ${frames.length} frames / ${frames[0].time_utc} 〜 ${frames[frames.length - 1].time_utc} / updated=${archiveIndex.updated_utc || "--"}`
        : "No history";
    }
  }

  async function loadArchiveFrame(entry) {
    const url = TEC_BASE_URL + entry.file;
    const frame = await readJsonMaybeGz(url);
    const time = new Date(frame.time_utc || entry.time_utc);
    return {
      time,
      gridMeta: {
        latArr: frame.lat_arr,
        lonArr: frame.lon_arr,
        nLat: frame.n_lat || (frame.lat_arr ? frame.lat_arr.length : 0),
        nLon: frame.n_lon || (frame.lon_arr ? frame.lon_arr.length : 0),
      },
      grid: frame.grid,
      sourceFile: frame.source_file || entry.file,
    };
  }

  function selectedArchiveEntries() {
    if (!archiveIndex || !Array.isArray(archiveIndex.frames)) return [];
    const startVal = document.getElementById("archiveStartSelect")?.value;
    const endVal = document.getElementById("archiveEndSelect")?.value;
    const start = startVal ? new Date(startVal).getTime() : -Infinity;
    const end = endVal ? new Date(endVal).getTime() : Infinity;
    const a = Math.min(start, end);
    const b = Math.max(start, end);
    return archiveIndex.frames.filter(f => {
      const t = new Date(f.time_utc).getTime();
      return isFinite(t) && t >= a && t <= b;
    });
  }

  function isDopLikeMode() {
    return [
      "satcount",
      "gdop", "pdop", "hdop", "vdop", "tdop",
      "gdoptec", "pdoptec", "hdoptec", "vdoptec",
      "dop", "doptec",
    ].includes(mapMode);
  }

  function buildUniformTimeline(frames, stepMinutes) {
    if (!frames.length) return [];
    const start = frames[0].time.getTime();
    const end = frames[frames.length - 1].time.getTime();
    const stepMs = Math.max(1, stepMinutes) * 60000;
    const out = [];
    for (let t = start; t <= end + 1000; t += stepMs) out.push(new Date(t));
    if (out.length && out[out.length - 1].getTime() < end) out.push(new Date(end));
    return out;
  }

  function setSliderForTimeline() {
    const slider = document.getElementById("timeSlider");
    if (slider) {
      slider.min = "0";
      slider.max = String(Math.max(0, gForecastTimes.length - 1));
      slider.value = String(c(currentStepIndex, 0, Math.max(0, gForecastTimes.length - 1)));
    }
  }

  function getTimelineLabel() {
    if (isDopLikeMode()) return `DOP:  ${DOP_REPLAY_STEP_MIN}-minute intervals`;
    return `TEC:  ${TEC_REPLAY_STEP_MIN}-minute intervals`;
  }

  function adoptCurrentForecastAsRawFramesIfNeeded() {
    if (rawDisplayFrames.length) return;
    if (!gGrid || !Array.isArray(gForecastFrames) || !Array.isArray(gForecastTimes)) return;
    if (!gForecastFrames.length || !Array.isArray(gForecastFrames[0])) return;
    rawDisplayFrames = gForecastFrames.map((grid, i) => ({
      time: gForecastTimes[i],
      grid,
      gridMeta: gGrid,
      sourceFile: "forecast",
    })).filter(f => f.time instanceof Date && !isNaN(f.time.getTime()) && Array.isArray(f.grid));
  }

  function applyTimelineForCurrentMode(resetIndex = true) {
    adoptCurrentForecastAsRawFramesIfNeeded();
    if (!rawDisplayFrames.length) return;
    tecInterpCache.clear();
    tecSmoothCache.clear();

    activeTimelineStepMin = isDopLikeMode() ? DOP_REPLAY_STEP_MIN : TEC_REPLAY_STEP_MIN;
    gForecastTimes = buildUniformTimeline(rawDisplayFrames, activeTimelineStepMin);
    // 保存TECは30分値。TEC表示では基本的にそのまま使い、DOP系では10分時刻へ時間補間する。
    gForecastFrames = new Array(gForecastTimes.length).fill(null);

    if (resetIndex) currentStepIndex = 0;
    currentStepIndex = c(currentStepIndex, 0, Math.max(0, gForecastTimes.length - 1));
    gForecastStart = gForecastTimes[0] || null;
    setSliderForTimeline();
    dynamicOnSliderChange();
  }

  function interpolateGridAtTime(t) {
    if (!rawDisplayFrames.length) return null;
    if (!(t instanceof Date) || isNaN(t.getTime())) return rawDisplayFrames[0].grid;

    const strength = getFourierSmoothStrength();
    const smoothKey = `${t.toISOString()}|s=${strength.toFixed(2)}|v=${selectionVersion}`;
    if (tecSmoothCache.has(smoothKey)) return tecSmoothCache.get(smoothKey);

    const rawKey = t.toISOString();
    let grid = tecInterpCache.get(rawKey);
    if (!grid) {
      const targetMs = t.getTime();
      if (rawDisplayFrames.length === 1 || targetMs <= rawDisplayFrames[0].time.getTime()) {
        grid = rawDisplayFrames[0].grid;
      } else {
        const last = rawDisplayFrames[rawDisplayFrames.length - 1];
        if (targetMs >= last.time.getTime()) {
          grid = last.grid;
        } else {
          let lo = rawDisplayFrames[0];
          let hi = rawDisplayFrames[rawDisplayFrames.length - 1];
          for (let k = 0; k < rawDisplayFrames.length - 1; k++) {
            const a = rawDisplayFrames[k];
            const b = rawDisplayFrames[k + 1];
            if (a.time.getTime() <= targetMs && targetMs <= b.time.getTime()) {
              lo = a; hi = b; break;
            }
          }
          const span = Math.max(1, hi.time.getTime() - lo.time.getTime());
          const w = c((targetMs - lo.time.getTime()) / span, 0, 1);
          if (w <= 1e-9) grid = lo.grid;
          else if (w >= 1 - 1e-9) grid = hi.grid;
          else {
            const nLat = gGrid.nLat, nLon = gGrid.nLon;
            const out = Array.from({ length: nLat }, () => Array(nLon).fill(0));
            for (let i = 0; i < nLat; i++) {
              const rowA = lo.grid[i] || [];
              const rowB = hi.grid[i] || [];
              const rowO = out[i];
              for (let j = 0; j < nLon; j++) {
                const rawA = rowA[j];
                const rawB = rowB[j];
                const a = (rawA === null || rawA === undefined || rawA === "") ? NaN : Number(rawA);
                const b = (rawB === null || rawB === undefined || rawB === "") ? NaN : Number(rawB);
                if (isFinite(a) && isFinite(b)) rowO[j] = a * (1 - w) + b * w;
                else if (isFinite(a)) rowO[j] = a;
                else if (isFinite(b)) rowO[j] = b;
                else rowO[j] = NaN;
              }
            }
            grid = out;
          }
        }
      }
      tecInterpCache.set(rawKey, grid);
      if (tecInterpCache.size > 60) {
        const firstKey = tecInterpCache.keys().next().value;
        tecInterpCache.delete(firstKey);
      }
    }

    // 0 TECの孤立穴だけを表示用に補正する。
    // NOAAの実データ表示方針は維持し、時間補間以外の平滑化・再スケールは行わない。
    return patchIsolatedZeroHoles(grid);
  }


  function getFourierSmoothStrength() {
    const el = document.getElementById("fourierSmoothSelect");
    const v = parseFloat(el?.value ?? "0.20");
    return isFinite(v) ? c(v, 0, 0.95) : 0.20;
  }

  function medianFinite(vals) {
    const a = vals.filter(v => isFinite(v)).sort((x, y) => x - y);
    if (!a.length) return 0;
    return a[Math.floor(a.length / 2)];
  }

  function cloneGrid(g) {
    return (g || []).map(row => (row || []).map(v => {
      const x = Number(v);
      return isFinite(x) ? Math.max(0, x) : NaN;
    }));
  }

  function inpaintGrid(grid, iterations = 6) {
    const nLat = gGrid?.nLat || grid.length;
    const nLon = gGrid?.nLon || (grid[0] ? grid[0].length : 0);
    let out = cloneGrid(grid);
    const observed = Array.from({ length: nLat }, () => Array(nLon).fill(false));
    const all = [];
    for (let i = 0; i < nLat; i++) {
      for (let j = 0; j < nLon; j++) {
        if (isFinite(out[i]?.[j])) {
          observed[i][j] = true;
          all.push(out[i][j]);
        }
      }
    }
    const fallback = medianFinite(all);
    for (let i = 0; i < nLat; i++) {
      if (!out[i]) out[i] = Array(nLon).fill(NaN);
      for (let j = 0; j < nLon; j++) {
        if (!isFinite(out[i][j])) out[i][j] = NaN;
      }
    }

    // 欠損点だけを近傍平均で埋める。観測点は一切平均化しない。
    for (let iter = 0; iter < iterations; iter++) {
      const next = out.map(r => r.slice());
      let changed = 0;
      for (let i = 0; i < nLat; i++) {
        for (let j = 0; j < nLon; j++) {
          if (observed[i][j] && isFinite(out[i][j])) continue;
          const vals = [];
          for (let di = -1; di <= 1; di++) {
            for (let dj = -1; dj <= 1; dj++) {
              if (di === 0 && dj === 0) continue;
              const ii = i + di;
              let jj = j + dj;
              if (ii < 0 || ii >= nLat) continue;
              if (jj < 0) jj += nLon;
              if (jj >= nLon) jj -= nLon;
              const v = out[ii]?.[jj];
              if (isFinite(v)) vals.push(v);
            }
          }
          if (vals.length) {
            next[i][j] = vals.reduce((a, b) => a + b, 0) / vals.length;
            changed++;
          }
        }
      }
      out = next;
      if (!changed) break;
    }

    for (let i = 0; i < nLat; i++) {
      for (let j = 0; j < nLon; j++) {
        if (!isFinite(out[i][j])) out[i][j] = fallback;
        out[i][j] = Math.max(0, out[i][j]);
      }
    }
    return out;
  }

  function lowPassFourier1D(arr, keepHarmonics) {
    const n = arr.length;
    if (n <= 2) return arr.slice();
    const K = Math.max(0, Math.min(Math.floor(n / 2), keepHarmonics));
    const re = new Array(K + 1).fill(0);
    const im = new Array(K + 1).fill(0);
    for (let k = 0; k <= K; k++) {
      let sr = 0, si = 0;
      for (let x = 0; x < n; x++) {
        const ang = -2 * Math.PI * k * x / n;
        const v = Number(arr[x]) || 0;
        sr += v * Math.cos(ang);
        si += v * Math.sin(ang);
      }
      re[k] = sr;
      im[k] = si;
    }
    const out = new Array(n).fill(0);
    for (let x = 0; x < n; x++) {
      let v = re[0] / n;
      for (let k = 1; k <= K; k++) {
        const ang = 2 * Math.PI * k * x / n;
        v += (2 / n) * (re[k] * Math.cos(ang) - im[k] * Math.sin(ang));
      }
      out[x] = Math.max(0, v);
    }
    return out;
  }

  function finiteGridValues(grid) {
    const vals = [];
    for (const row of (grid || [])) {
      for (const v0 of (row || [])) {
        const v = Number(v0);
        if (isFinite(v)) vals.push(Math.max(0, v));
      }
    }
    vals.sort((a, b) => a - b);
    return vals;
  }

  function percentileFiniteGrid(grid, p) {
    const vals = finiteGridValues(grid);
    return percentileSorted(vals, p);
  }

  function matchTecDistribution(smoothed, reference) {
    // 旧版の見え方に寄せるため、フーリエで山が潰れてもTECの物理的なレンジを戻す。
    // 中央値を基準に、P05/P95の幅をreferenceと一致させる。
    const refVals = finiteGridValues(reference);
    const smVals = finiteGridValues(smoothed);
    if (refVals.length < 8 || smVals.length < 8) return smoothed;

    const refP05 = percentileSorted(refVals, 0.05);
    const refP50 = percentileSorted(refVals, 0.50);
    const refP95 = percentileSorted(refVals, 0.95);
    const smP05  = percentileSorted(smVals, 0.05);
    const smP50  = percentileSorted(smVals, 0.50);
    const smP95  = percentileSorted(smVals, 0.95);

    const refAmp = Math.max(1e-6, refP95 - refP05);
    const smAmp  = Math.max(1e-6, smP95 - smP05);
    let gain = c(refAmp / smAmp, 0.45, 3.50);

    const refMax = percentileSorted(refVals, 0.995);
    const hardMax = Math.max(120, refMax * 1.25);

    return smoothed.map(row => row.map(v0 => {
      const v = Number(v0);
      if (!isFinite(v)) return NaN;
      const restored = refP50 + (v - smP50) * gain;
      return c(restored, 0, hardMax);
    }));
  }

  function fourierSmoothGrid(grid, strength = 0.20) {
    const nLat = gGrid?.nLat || grid.length;
    const nLon = gGrid?.nLon || (grid[0] ? grid[0].length : 0);

    // 旧版は格子値をそのまま矩形で塗っていたため、TEC振幅はそのまま残っていた。
    // ここでは欠損だけ埋め、観測済みセルのTEC値は基準値として保持する。
    const filled = inpaintGrid(grid, 3);

    // 歯抜けを消すために低域は使うが、以前より高周波を多めに残す。
    // nLon=72, nLat=91程度なら keepLon/keepLat が十分大きく、局所的なTEC山を潰しにくい。
    const keepLon = Math.max(14, Math.round(nLon * (0.72 - 0.22 * strength)));
    const keepLat = Math.max(14, Math.round(nLat * (0.72 - 0.22 * strength)));

    const rowSmooth = Array.from({ length: nLat }, () => Array(nLon).fill(0));
    for (let i = 0; i < nLat; i++) rowSmooth[i] = lowPassFourier1D(filled[i], keepLon);

    const colSmooth = Array.from({ length: nLat }, () => Array(nLon).fill(0));
    for (let j = 0; j < nLon; j++) {
      const col = new Array(nLat);
      for (let i = 0; i < nLat; i++) col[i] = rowSmooth[i][j];
      const sm = lowPassFourier1D(col, keepLat);
      for (let i = 0; i < nLat; i++) colSmooth[i][j] = sm[i];
    }

    // 値を小さくしすぎないよう、平滑値の混合率は控えめ。
    const blend = c(0.06 + 0.28 * strength, 0, 0.32);
    const out = Array.from({ length: nLat }, () => Array(nLon).fill(0));
    for (let i = 0; i < nLat; i++) {
      for (let j = 0; j < nLon; j++) {
        const raw = isFinite(filled[i][j]) ? filled[i][j] : colSmooth[i][j];
        const sm = isFinite(colSmooth[i][j]) ? colSmooth[i][j] : raw;
        out[i][j] = Math.max(0, raw * (1 - blend) + sm * blend);
      }
    }

    return matchTecDistribution(out, filled);
  }

  function patchIsolatedZeroHoles(grid, zeroThreshold = 0.05, minNeighborCount = 4, neighborPositiveThreshold = 0.2) {
    if (!Array.isArray(grid) || !grid.length || !Array.isArray(grid[0])) return grid;
    const nLat = grid.length;
    const nLon = grid[0].length;
    const out = grid.map(row => row.slice());

    for (let i = 0; i < nLat; i++) {
      for (let j = 0; j < nLon; j++) {
        const v = Number(grid[i]?.[j]);
        if (isFinite(v) && v > zeroThreshold) continue;

        const vals = [];
        for (let di = -1; di <= 1; di++) {
          for (let dj = -1; dj <= 1; dj++) {
            if (di === 0 && dj === 0) continue;
            const ii = i + di;
            let jj = j + dj;
            if (ii < 0 || ii >= nLat) continue;
            if (jj < 0) jj += nLon;
            if (jj >= nLon) jj -= nLon;
            const nv = Number(grid[ii]?.[jj]);
            if (isFinite(nv) && nv > neighborPositiveThreshold) vals.push(nv);
          }
        }
        if (vals.length < minNeighborCount) continue;
        vals.sort((a, b) => a - b);
        const med = vals[Math.floor(vals.length / 2)];
        out[i][j] = med;
      }
    }
    return out;
  }

  function normalizeLon180(lon) {
    let x = Number(lon);
    if (!isFinite(x)) return 0;
    while (x < -180) x += 360;
    while (x >= 180) x -= 360;
    return x;
  }

  function kpAiRegionId(lat, lon) {
    const la = Number(lat);
    const lo = normalizeLon180(lon);
    const latBand = la < -30 ? 0 : (la < 30 ? 1 : 2); // 0=S,1=EQ,2=N
    let lonBand = Math.floor((lo + 180) / 60);
    lonBand = c(lonBand, 0, 5);
    return `R${String(latBand * 6 + lonBand + 1).padStart(2, "0")}`;
  }

  function kpAiMonthKey(t) {
    return (t instanceof Date && !isNaN(t.getTime())) ? String(t.getUTCMonth() + 1) : String((new Date()).getUTCMonth() + 1);
  }

  function kpAiUsingIseeJapan() {
    return String(document.getElementById("tecSourceSelect")?.value || "").toLowerCase() === "isee";
  }

  function kpAiActiveCoefficients() {
    return kpAiUsingIseeJapan() && iseeKpAiCoefficients ? iseeKpAiCoefficients : kpAiCoefficients;
  }

  function kpAiActivePerformance() {
    return kpAiUsingIseeJapan() && iseeKpAiPerformance ? iseeKpAiPerformance : kpAiPerformance;
  }

  function kpAiActiveGridCoefficients() {
    return kpAiUsingIseeJapan() && iseeKpAiGridCoefficients ? iseeKpAiGridCoefficients : kpAiGridCoefficients;
  }

  function kpAiEnabled() {
    const el = document.getElementById("kpAiCorrectionEnabled");
    return !!(el && el.checked && kpAiActiveCoefficients() && kpAiLoaded);
  }

  function kpAiClipLimit() {
    const el = document.getElementById("kpAiCorrectionClip");
    const v = parseFloat(el?.value || kpAiActiveCoefficients()?.model?.correction_clip_tecu || "20");
    return isFinite(v) ? c(v, 1, 60) : 20;
  }

  function kpAiKpAtTime(t) {
    try {
      if (Array.isArray(gKpSeries) && gKpSeries.length) {
        let best = null, bestDiff = Infinity;
        for (const r of gKpSeries) {
          const rt = r.t instanceof Date ? r.t : new Date(r.t || r.time || r.time_utc || 0);
          const kp = Number(r.kp ?? r.Kp ?? r.value);
          if (!isFinite(kp) || isNaN(rt.getTime())) continue;
          const d = Math.abs(rt.getTime() - t.getTime());
          if (d < bestDiff) { bestDiff = d; best = kp; }
        }
        if (best !== null && bestDiff <= 4 * 3600000) return best;
      }
    } catch {}
    const el = document.getElementById("kpAiFallbackKp");
    const fallback = parseFloat(el?.value || "3");
    return isFinite(fallback) ? fallback : 3.0;
  }

  function kpAiCoeffFor(regionId, monthKey) {
    const cfs = kpAiActiveCoefficients()?.coefficients || {};
    const r = cfs[regionId] || {};
    return r[monthKey] || r[String(parseInt(monthKey, 10))] || null;
  }

  function kpAiCorrectionValue(lat, lon, t, kp) {
    if (!kpAiEnabled()) return 0;
    const rid = kpAiRegionId(lat, lon);
    const mk = kpAiMonthKey(t);
    const cf = kpAiCoeffFor(rid, mk);
    if (!cf || Number(cf.sample_count || 0) < 8) return 0;
    const x = (isFinite(kp) ? kp : 3.0) - 3.0;
    const k0 = Number(cf.k0 || 0), k1 = Number(cf.k1 || 0), k2 = Number(cf.k2 || 0), k3 = Number(cf.k3 || 0);
    const y = k0 + k1 * x + k2 * x * x + k3 * x * x * x;
    const lim = kpAiClipLimit();
    return isFinite(y) ? c(y, -lim, lim) : 0;
  }


  function kpAiGridMonthFor(monthKey) {
    const activeGrid = kpAiActiveGridCoefficients();
    const g = activeGrid?.coefficients_grid || activeGrid?.grid_coefficients || {};
    return g[monthKey] || g[String(parseInt(monthKey, 10))] || null;
  }

  function kpAiNearestIndex(arr, value) {
    if (!Array.isArray(arr) || !arr.length) return -1;
    let best = 0, bestD = Infinity;
    const v = Number(value);
    for (let i = 0; i < arr.length; i++) {
      const d = Math.abs(Number(arr[i]) - v);
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }

  function kpAiGridCoeffAt(monthGrid, i, j, lat, lon) {
    if (!monthGrid) return null;
    let ii = i, jj = j;
    const activeGrid = kpAiActiveGridCoefficients();
    const latArr = activeGrid?.lat_arr || activeGrid?.latArr;
    const lonArr = activeGrid?.lon_arr || activeGrid?.lonArr;
    if (Array.isArray(latArr) && Array.isArray(lonArr)) {
      if (!monthGrid.k0?.[ii] || monthGrid.k0?.[ii]?.[jj] === undefined) {
        ii = kpAiNearestIndex(latArr, lat);
        jj = kpAiNearestIndex(lonArr, lon);
      }
    }
    const n = Number(monthGrid.sample_count?.[ii]?.[jj] ?? monthGrid.count?.[ii]?.[jj] ?? 0);
    if (!isFinite(n) || n < 4) return null;
    return {
      k0: Number(monthGrid.k0?.[ii]?.[jj] || 0),
      k1: Number(monthGrid.k1?.[ii]?.[jj] || 0),
      k2: Number(monthGrid.k2?.[ii]?.[jj] || 0),
      k3: Number(monthGrid.k3?.[ii]?.[jj] || 0),
      sample_count: n,
    };
  }

  function kpAiBaseKpAtTime(t) {
    try {
      const v = todValueAt(gBaseKpTod, t);
      if (isFinite(v)) return Number(v);
    } catch {}
    // If base Kp is not ready, neutral Kp=3 gives F(KpB)=k0 and keeps the correction bounded.
    return 3.0;
  }

  function kpAiFValue(cf, kp) {
    const x = (isFinite(kp) ? kp : 3.0) - 3.0;
    return Number(cf.k0 || 0) + Number(cf.k1 || 0) * x + Number(cf.k2 || 0) * x * x + Number(cf.k3 || 0) * x * x * x;
  }


  function kpBandLabel(kp) {
    const x = Number(kp);
    if (!Number.isFinite(x) || x < 5) return "0-4";
    if (x < 7) return "5-6";
    if (x < 9) return "7-8";
    return "9";
  }

  function kpBandFallback(label) {
    if (label === "9") return ["9", "7-8", "5-6", "0-4"];
    if (label === "7-8") return ["7-8", "5-6", "0-4"];
    if (label === "5-6") return ["5-6", "0-4"];
    return ["0-4"];
  }

  async function loadKpBandResidualMonth(month) {
    const m = Number(month);
    if (kpBandResidualByMonth.has(m)) return kpBandResidualByMonth.get(m);
    const url = KP_AI_BAND_RESIDUAL_DIR + String(m).padStart(2, "0") + ".json";
    try {
      const r = await fetch(url, { cache: "no-store" });
      const doc = r.ok ? await r.json() : null;
      kpBandResidualByMonth.set(m, doc);
      return doc;
    } catch (e) {
      console.warn("NOAA band residual not available:", url, e?.message || e);
      kpBandResidualByMonth.set(m, null);
      return null;
    }
  }

  async function loadKpBandResidualCurrentMonths() {
    const now = new Date();
    const end = new Date(now.getTime() + 5 * 86400000);
    const months = new Set([now.getUTCMonth() + 1, end.getUTCMonth() + 1]);
    await Promise.all([...months].map(loadKpBandResidualMonth));
  }

  function kpBandResidualAt(monthKey, kp, i, j) {
    const doc = kpBandResidualByMonth.get(Number(monthKey));
    if (!doc) return 0;
    const bands = doc.bands || {};
    const label = kpBandLabel(kp);
    for (const bname of kpBandFallback(label)) {
      const b = bands[bname];
      if (!b) continue;
      const n = Number(b.sample_count?.[i]?.[j] ?? 0);
      const minApply = Number(b.min_apply_samples ?? 1);
      const r = Number(b.residual?.[i]?.[j] ?? 0);
      if (Number.isFinite(n) && n >= minApply && Number.isFinite(r)) return r;
    }
    return 0;
  }

  function applyKpAiCorrectionToGrid(grid, t) {
    if (!kpAiEnabled() || !grid || !gGrid) return grid;

    // User model:
    //   BaseTEC = PrevObservedTEC - F(KpB)
    //   ForecastTEC = BaseTEC + F(KpF)
    // Therefore the AI Kp term is not F(KpF) alone.
    // It is the net Kp term:
    //   AI_delta = F(KpF) - F(KpB)
    const kpF = kpAiKpAtTime(t);
    const kpB = kpAiBaseKpAtTime(t);
    const mk = kpAiMonthKey(t);
    const monthGrid = kpAiGridMonthFor(mk);
    const lim = kpAiClipLimit();

    const out = Array.from({ length: gGrid.nLat }, () => Array(gGrid.nLon).fill(NaN));
    for (let i = 0; i < gGrid.nLat; i++) {
      const lat = gGrid.latArr[i];
      for (let j = 0; j < gGrid.nLon; j++) {
        const v = Number(grid?.[i]?.[j]);
        if (!isFinite(v)) { out[i][j] = NaN; continue; }

        let cf = kpAiGridCoeffAt(monthGrid, i, j, lat, gGrid.lonArr[j]);
        if (!cf) {
          const rid = kpAiRegionId(lat, gGrid.lonArr[j]);
          cf = kpAiCoeffFor(rid, mk);
        }

        let corr = 0;
        if (cf && Number(cf.sample_count || 0) >= 4) {
          const y = kpAiFValue(cf, kpF) - kpAiFValue(cf, kpB);
          // ISEE forecast frames already contain their dedicated Japan Kp term;
          // apply this NOAA band residual only in the NOAA path.
          const band = kpAiUsingIseeJapan() ? 0 : kpBandResidualAt(mk, kpF, i, j);
          const total = y + band;
          corr = isFinite(total) ? c(total, -lim, lim) : 0;
        }
        out[i][j] = Math.max(0, v + corr);
      }
    }
    return out;
  }

  async function loadKpAiData(force = false) {
    if (kpAiLoaded && !force) return;
    kpAiLoadError = null;
    try {
      const [coeff, perf, gridCoeff, iseeCoeff, iseePerf, iseeGridCoeff] = await Promise.all([
        fetch(KP_AI_COEFF_URL, { cache: "no-store" }).then(r => r.ok ? r.json() : null),
        fetch(KP_AI_PERF_URL, { cache: "no-store" }).then(r => r.ok ? r.json() : null),
        fetch(KP_AI_GRID_COEFF_URL, { cache: "no-store" }).then(r => r.ok ? r.json() : null).catch(() => null),
        fetch(ISEE_KP_AI_COEFF_URL, { cache: "no-store" }).then(r => r.ok ? r.json() : null).catch(() => null),
        fetch(ISEE_KP_AI_PERF_URL, { cache: "no-store" }).then(r => r.ok ? r.json() : null).catch(() => null),
        fetch(ISEE_KP_AI_GRID_COEFF_URL, { cache: "no-store" }).then(r => r.ok ? r.json() : null).catch(() => null),
      ]);
      kpAiCoefficients = coeff;
      kpAiPerformance = perf;
      kpAiGridCoefficients = gridCoeff;
      await loadKpBandResidualCurrentMonths();
      iseeKpAiCoefficients = iseeCoeff;
      iseeKpAiPerformance = iseePerf;
      iseeKpAiGridCoefficients = iseeGridCoeff;
      kpAiLoaded = !!(coeff || gridCoeff || iseeCoeff || iseeGridCoeff);
      renderKpAiPanel();
    } catch (e) {
      kpAiLoadError = e.message;
      kpAiLoaded = false;
      renderKpAiPanel();
    }
  }

  function kpAiPerfRows() {
    const rows = [];
    const metrics = kpAiPerformance?.metrics || {};
    for (const [rid, byMonth] of Object.entries(metrics)) {
      for (const [month, m] of Object.entries(byMonth || {})) {
        rows.push({ region_id: rid, month: Number(month), ...m });
      }
    }
    return rows;
  }

  function kpAiLatestMonthRows() {
    const rows = kpAiPerfRows();
    if (!rows.length) return [];
    const nowMonth = (new Date()).getUTCMonth() + 1;
    const hasNow = rows.some(r => Number(r.month) === nowMonth);
    const month = hasNow ? nowMonth : rows[rows.length - 1].month;
    const selected = rows.filter(r => Number(r.month) === Number(month));
    selected.sort((a, b) => String(a.region_id).localeCompare(String(b.region_id)));
    return selected;
  }

  function renderKpAiPanel() {
    const status = document.getElementById("kpAiStatus");
    const table = document.getElementById("kpAiRegionTable");
    const bars = document.getElementById("kpAiHitRateBars");
    if (status) {
      if (kpAiLoaded) {
        const updated = kpAiCoefficients?.updated_utc || "--";
        status.textContent = `AI coefficients loaded: grid cells + 18-region summary / updated=${updated}`;
      } else if (kpAiLoadError) {
        status.textContent = `AI coefficients not loaded: ${kpAiLoadError}`;
      } else {
        status.textContent = "AI coefficients not loaded. Run the Train Kp AI Corrector workflow.";
      }
    }
    const rows = kpAiLatestMonthRows();
    if (bars) {
      if (!rows.length) bars.innerHTML = '<div class="small">No performance data</div>';
      else bars.innerHTML = rows.map(r => {
        const hit = Number(r.corrected_hit_rate ?? r.hit_rate ?? 0) * 100;
        const raw = Number(r.raw_hit_rate ?? 0) * 100;
        const w = c(hit, 0, 100);
        return `<div class="small" style="margin:2px 0;">${r.region_id} <span class="mono">${hit.toFixed(0)}%</span> <span style="opacity:.65;">raw ${raw.toFixed(0)}%</span><div style="height:6px;background:#111827;border:1px solid #334;border-radius:999px;overflow:hidden;"><div style="height:100%;width:${w}%;background:#3b82f6;"></div></div></div>`;
      }).join("");
    }
    if (table) {
      if (!rows.length) table.innerHTML = '<div class="small">No coefficient or performance data</div>';
      else table.innerHTML = `<table><thead><tr><th>Region</th><th>Month</th><th>N</th><th>Hit</th><th>RMSE</th><th>k0/k1/k2/k3</th></tr></thead><tbody>${rows.map(r => {
        const cf = kpAiCoeffFor(r.region_id, String(r.month)) || {};
        const hit = Number(r.corrected_hit_rate ?? 0) * 100;
        const rmse = Number(r.corrected_rmse ?? r.rmse ?? NaN);
        return `<tr><td class="mono">${r.region_id}</td><td>${r.month}</td><td>${r.sample_count || 0}</td><td>${isFinite(hit)?hit.toFixed(0):"--"}%</td><td>${isFinite(rmse)?rmse.toFixed(2):"--"}</td><td class="mono">${Number(cf.k0||0).toFixed(2)} / ${Number(cf.k1||0).toFixed(2)} / ${Number(cf.k2||0).toFixed(2)} / ${Number(cf.k3||0).toFixed(2)}</td></tr>`;
      }).join("")}</tbody></table>`;
    }
  }

  function ensureKpAiUi() {
    if (document.getElementById("kpAiCorrectorCard")) return;
    const card = document.createElement("div");
    card.className = "card";
    card.id = "kpAiCorrectorCard";
    card.innerHTML = `
      <div class="card-header"><h2>8d. Kp Cubic AI Corrector</h2><span>AI analysis of all grid cells / 18-region summary</span></div>
      <div class="small">
        • Correct only Kp-related residuals using <b>k0 + k1(Kp-3) + k2(Kp-3)^2 + k3(Kp-3)^3</b>.<br>
        • Coefficients are trained for <b>all grid cells × 12 months</b> and summarized in 18 regions in the UI.
      </div>
      <div class="row small" style="margin-top:6px;">
        <label><input id="kpAiCorrectionEnabled" type="checkbox" onchange="tecInterpCache.clear(); requestDraw();"> Enable AI Kp correction</label>
        <div>Correction limit [TECU]:<br><input id="kpAiCorrectionClip" type="number" value="20" min="1" max="60" step="1" style="width:80px;" onchange="tecInterpCache.clear(); requestDraw();"></div>
        <div>Fallback Kp:<br><input id="kpAiFallbackKp" type="number" value="3" min="0" max="9" step="0.33" style="width:80px;" onchange="tecInterpCache.clear(); requestDraw();"></div>
      </div>
      <div class="row">
        <button onclick="loadKpAiData(true)">Load AI coefficients / hit rates</button>
        <button class="secondary" onclick="renderKpAiPanel()">Refresh chart</button>
      </div>
      <div class="small" id="kpAiStatus">AI coefficients not loaded</div>
      <div id="kpAiHitRateBars" style="max-height:210px;overflow:auto;border:1px solid #222b3f;border-radius:6px;padding:4px;margin-top:4px;"></div>
      <div id="kpAiRegionTable" style="max-height:210px;overflow:auto;border:1px solid #222b3f;border-radius:6px;padding:4px;margin-top:4px;"></div>
    `;
    const sidebar = document.querySelector(".sidebar");
    const after = document.getElementById("forecastTecApiCard") || document.getElementById("satelliteSelectionList")?.closest(".card") || document.getElementById("v4ArchiveStatus")?.closest(".card");
    if (sidebar && after) after.insertAdjacentElement("afterend", card);
    else if (sidebar) sidebar.appendChild(card);
    renderKpAiPanel();
  }

  function currentTecGrid() {
    const t = gForecastTimes[currentStepIndex];
    if (!(t instanceof Date) || isNaN(t.getTime())) return null;
    const grid = interpolateGridAtTime(t);

    // ISEE frames are already final forecast VTEC.
    if (isee10DayBaseForecastActive) return grid;

    // v8.30 NOAA dynamic BaseTEC forecast.
    // The original engine already owns all Kp/grid-AI functions in this IIFE,
    // so do the final calculation HERE instead of calling across IIFE scopes.
    //
    // applyKpAiCorrectionToGrid:
    //   observed TEC + F(KpF) - F(KpB)
    // which is algebraically:
    //   BaseTEC = observed TEC - F(KpB)
    //   ForecastTEC = BaseTEC + F(KpF)
    if (window.swiftNoaaBaseTecForecastActiveV830) {
      return applyKpAiCorrectionToGrid(grid, t);
    }

    return applyKpAiCorrectionToGrid(grid, t);
  }

  function maybeAutoPlayAfterLoad() {
    const chk = document.getElementById("movieAutoPlayAfterLoad");
    if (chk && chk.checked) playArchiveMovie();
  }

  function setDisplayedFrames(frames, sourceLabel) {
    if (!frames.length) throw new Error("No TEC frames to display. Select another time range.");

    const label = String(sourceLabel || "");
    if (!label.includes("ISEE Mean Forecast")) {
      isee10DayBaseForecastActive = false;
    }
    window.swiftNoaaBaseTecForecastActiveV830 = label.includes("NOAA BaseTEC Forecast");
    const meta = frames[0].gridMeta;
    gGrid = { latArr: meta.latArr, lonArr: meta.lonArr, nLat: meta.nLat, nLon: meta.nLon };
    rawDisplayFrames = frames.slice().sort((a, b) => a.time - b.time);
    dopFrameCache.clear();
    tecInterpCache.clear();
    tecSmoothCache.clear();
    currentStepIndex = 0;

    if (typeof initMapIfNeeded === "function") initMapIfNeeded();
    if (typeof updateLegend === "function") updateLegend();
    applyTimelineForCurrentMode(true);
    if (typeof updateKpLabels === "function") updateKpLabels();
    setV4Status(`${sourceLabel}: base ${rawDisplayFrames.length} frames loaded. Timeline=${getTimelineLabel()} / ${isoNoMs(rawDisplayFrames[0].time)} 〜 ${isoNoMs(rawDisplayFrames[rawDisplayFrames.length - 1].time)}`);
    maybeAutoPlayAfterLoad();
  }

  window.swiftInstallIsee10DayBaseForecast = function (frames, kpSeries, meta = {}) {
    if (!Array.isArray(frames) || !frames.length) throw new Error("Japan Base10 forecast frames are empty.");

    const normalized = frames.map((f, idx) => {
      const t = f.time instanceof Date ? f.time : new Date(f.time || f.time_utc || 0);
      if (isNaN(t.getTime())) throw new Error(`Japan forecast invalid time at frame ${idx}`);
      const gm = f.gridMeta || meta.gridMeta;
      if (!gm || !Array.isArray(gm.latArr) || !Array.isArray(gm.lonArr)) {
        throw new Error("Japan forecast grid metadata is missing.");
      }
      return {
        time: t,
        grid: f.grid,
        gridMeta: gm,
        sourceFile: f.sourceFile || "ISEE Mean Forecast",
        // v8.13: preserve display-only Base10 metadata.
        // v8.12 accidentally dropped these fields here, so KpB UI fell back to 3.00.
        baseKpDisplay: Number(f.baseKpDisplay ?? f.base_kp_display ?? NaN),
        baseDaysUsed: Number(f.baseDaysUsed ?? f.base_days_used ?? NaN),
        baseSlotUtc: f.baseSlotUtc || f.base_slot_utc || "",
      };
    });

    isee10DayBaseForecastActive = true;

    if (Array.isArray(kpSeries) && kpSeries.length) {
      gKpSeries = kpSeries.map(x => ({
        t: x.t instanceof Date ? x.t : new Date(x.t || x.time || 0),
        kp: Number(x.kp),
      }));
    }

    // Base10 is already Kp-removed.
    // Calculation-side KpB stays neutral (=3) so no historical Kp term is
    // subtracted a second time.  UI-side KpB is stored separately as the
    // weighted historical Kp actually used to create each Base10 slot.
    if (normalized.length) {
      gBaseKpSeries = normalized.map(f => ({ t: f.time, kp: 3.0 }));
      try { gBaseKpTod = buildTodSeriesFromTimeSeries(gBaseKpSeries, "kp", 30); } catch {}

      iseeBaseKpDisplaySeries = []; // ISEE v8.14: no Base Kp by design
    }

    setDisplayedFrames(normalized, "ISEE Mean Forecast");
    isee10DayBaseForecastActive = true; // setDisplayedFrames preserves it, explicit for safety.

    gForecastStart = normalized[0].time;
    gForecastTimes = buildUniformTimeline(normalized, TEC_REPLAY_STEP_MIN);
    gForecastFrames = new Array(gForecastTimes.length).fill(null);
    currentStepIndex = 0;
    setSliderForTimeline();
    dynamicOnSliderChange();

    try {
      if (typeof gMap !== "undefined" && gMap?.fitBounds) {
        gMap.fitBounds([[24,122],[46,150]], { padding:[8,8] });
      }
    } catch {}

    try { updateKpLabels?.(); } catch {}
    setV4Status(
      `ISEE Mean Forecast: ${normalized.length} frames / VTEC [TECU] / ` +
      `${isoNoMs(normalized[0].time)} 〜 ${isoNoMs(normalized[normalized.length-1].time)}`
    );
  };

  window.swiftIsIseeForecastActiveV831 = function () {
    return !!isee10DayBaseForecastActive;
  };

  window.swiftClearIsee10DayBaseForecastMode = function () {
    isee10DayBaseForecastActive = false;
    iseeBaseKpDisplaySeries = [];
  };

  async function loadTecArchiveRange() {
    try {
      setV4Status("Loading TEC archive index…");
      await loadTecArchiveIndex();
      const entries = selectedArchiveEntries();
      if (!entries.length) throw new Error("No archived TEC in the selected range. Run GitHub Actions and try again.");
      setV4Status(`Loading TEC archive… ${entries.length} frames`);
      const frames = [];
      for (const e of entries) frames.push(await loadArchiveFrame(e));
      setDisplayedFrames(frames, "Historical TEC");
    } catch (e) {
      console.error(e);
      setV4Status("Failed to load TEC archive: " + e.message);
    }
  }

  async function loadTecArchivePlusCurrentForecast() {
    try {
      const existingFrames = Array.isArray(gForecastFrames) ? gForecastFrames.slice() : [];
      const existingTimes = Array.isArray(gForecastTimes) ? gForecastTimes.slice() : [];
      await loadTecArchiveIndex();
      const entries = selectedArchiveEntries();
      const historyFrames = [];
      for (const e of entries) historyFrames.push(await loadArchiveFrame(e));

      const combined = historyFrames.slice();
      if (existingFrames.length && existingTimes.length) {
        const lastHist = combined.length ? combined[combined.length - 1].time.getTime() : -Infinity;
        for (let i = 0; i < existingFrames.length; i++) {
          const t = existingTimes[i];
          if (t instanceof Date && !isNaN(t.getTime()) && t.getTime() > lastHist && Array.isArray(existingFrames[i])) {
            combined.push({ time: t, grid: existingFrames[i], gridMeta: gGrid, sourceFile: "forecast" });
          }
        }
      }
      setDisplayedFrames(combined, "Historical TEC + current forecast");
    } catch (e) {
      console.error(e);
      setV4Status("Failed to load history + forecast: " + e.message);
    }
  }


  function getTecForecastBaseDays() {
    const el = document.getElementById("tecForecastBaseDays");
    const v = parseFloat(el?.value || String(DEFAULT_TEC_FORECAST_BASE_DAYS));
    return isFinite(v) ? c(v, 1, 30) : DEFAULT_TEC_FORECAST_BASE_DAYS;
  }

  function timeOfDayHours(t) {
    return t.getUTCHours() + t.getUTCMinutes() / 60 + t.getUTCSeconds() / 3600;
  }

  function buildTemporalFourierForecastFrames(historyFrames, forecastHours = TEC_FORECAST_HOURS, stepMinutes = 120) {
    if (!historyFrames.length) throw new Error("No archived TEC available for forecasting.");
    const frames = historyFrames.slice().sort((a, b) => a.time - b.time);
    const meta = frames[0].gridMeta;
    const nLat = meta.nLat, nLon = meta.nLon;
    const H = 3; // 24h周期の第3高調波まで。過学習を避けつつ日変化を残す。
    const lastTime = frames[frames.length - 1].time;
    const stepMs = Math.max(1, stepMinutes) * 60000;
    const nFuture = Math.round(forecastHours * 60 / stepMinutes);
    const targetTimes = [];
    for (let k = 1; k <= nFuture; k++) targetTimes.push(new Date(lastTime.getTime() + k * stepMs));

    // 各時刻の位相だけ先に計算。
    const histPhase = frames.map(f => 2 * Math.PI * timeOfDayHours(f.time) / 24);
    const targPhase = targetTimes.map(t => 2 * Math.PI * timeOfDayHours(t) / 24);

    const outFrames = targetTimes.map(t => ({
      time: t,
      gridMeta: meta,
      grid: Array.from({ length: nLat }, () => Array(nLon).fill(0)),
      sourceFile: "data-driven temporal Fourier 3-day forecast",
      forecast: true,
    }));

    for (let i = 0; i < nLat; i++) {
      for (let j = 0; j < nLon; j++) {
        const y = [];
        const p = [];
        for (let n = 0; n < frames.length; n++) {
          const v = Number(frames[n].grid?.[i]?.[j]);
          if (isFinite(v)) { y.push(Math.max(0, v)); p.push(histPhase[n]); }
        }
        if (!y.length) continue;
        const mean = y.reduce((a, b) => a + b, 0) / y.length;
        const a = new Array(H + 1).fill(0);
        const b = new Array(H + 1).fill(0);
        for (let h = 1; h <= H; h++) {
          let ca = 0, sb = 0;
          for (let n = 0; n < y.length; n++) {
            ca += y[n] * Math.cos(h * p[n]);
            sb += y[n] * Math.sin(h * p[n]);
          }
          a[h] = (2 / y.length) * ca;
          b[h] = (2 / y.length) * sb;
        }
        for (let k = 0; k < targetTimes.length; k++) {
          let pred = mean;
          for (let h = 1; h <= H; h++) pred += a[h] * Math.cos(h * targPhase[k]) + b[h] * Math.sin(h * targPhase[k]);
          // 外挿暴れを抑える。履歴平均から大きく外れた場合は少し丸める。
          pred = Math.max(0, pred);
          outFrames[k].grid[i][j] = pred;
        }
      }
    }
    return outFrames;
  }

  async function loadTecDataDriven3DayForecast() {
    try {
      setV4Status("Generating a 3-day TEC forecast from data/tec history…");
      await loadTecArchiveIndex();
      const frames = archiveIndex.frames || [];
      if (!frames.length) throw new Error("No history in data/tec/index.json. Run the NOAA TEC fetch workflow first.");
      const endVal = document.getElementById("archiveEndSelect")?.value || frames[frames.length - 1].time_utc;
      const endMs = new Date(endVal).getTime();
      const baseDays = getTecForecastBaseDays();
      const startMs = endMs - baseDays * 24 * 3600000;
      const entries = frames.filter(f => {
        const t = new Date(f.time_utc).getTime();
        return isFinite(t) && t >= startMs && t <= endMs;
      });
      if (entries.length < 6) throw new Error("Insufficient forecast history. Increase the baseline period or accumulate more data/tec.");
      setV4Status(`Loading TEC history… baseline: ${baseDays} days / ${entries.length} frames`);
      const history = [];
      for (const e of entries) history.push(await loadArchiveFrame(e));
      history.sort((a, b) => a.time - b.time);
      const forecast = buildTemporalFourierForecastFrames(history, TEC_FORECAST_HOURS, 120);
      // 表示は履歴末尾24h + 3日予報。計算用rawは2時間値、UIで30分/10分へ補間。
      const histTailStart = history[history.length - 1].time.getTime() - 24 * 3600000;
      const histTail = history.filter(f => f.time.getTime() >= histTailStart);
      setDisplayedFrames(histTail.concat(forecast), `Data-based 3-day TEC forecast (Fourier daily cycle / baseline: ${baseDays} days）`);
    } catch (e) {
      console.error(e);
      setV4Status("Data-based 3-day TEC forecast failed: " + e.message);
    }
  }

  function dynamicOnSliderChange() {
    const slider = document.getElementById("timeSlider");
    const maxStep = Math.max(0, (gForecastTimes && gForecastTimes.length ? gForecastTimes.length - 1 : N_STEPS));
    const v = parseInt(slider?.value || "0", 10) || 0;
    currentStepIndex = c(v, 0, maxStep);
    const t = gForecastTimes[currentStepIndex] || gForecastStart;
    const hours = gForecastStart && t ? (t.getTime() - gForecastStart.getTime()) / 3600000 : (currentStepIndex * DT_MINUTES) / 60;
    const label = document.getElementById("timeLabel");
    const utc = document.getElementById("utcLabel");
    if (label) label.textContent = gForecastTimes.length
      ? `frame ${currentStepIndex + 1} / ${gForecastTimes.length}  (t=${hours.toFixed(1)}h / ${getTimelineLabel()})`
      : `t = ${hours.toFixed(1)} h`;
    if (utc) utc.textContent = `UTC: ${(t ? isoNoMs(t) : "--")}`;
    if (typeof setOverlayTime === "function") setOverlayTime(t);
    if (typeof updateKpLabels === "function") updateKpLabels();
    updateGnssQuickStatus();

    // v8.29: guarantee each slider step produces a fresh heatmap frame.
    // Timestamp-keyed interpolation already changes naturally; selectionVersion
    // also prevents any stale display cache from surviving source/mode changes.
    if (window.swiftNoaaBaseTecForecastActiveV830 || isee10DayBaseForecastActive) {
      tecSmoothCache.clear();
    }

    if (typeof requestDraw === "function") {
      requestDraw();
      setTimeout(requestDraw, 16);
    }
  }

  function playArchiveMovie() {
    const speedSel = document.getElementById("movieSpeedSelect");
    const speed = Math.max(1, parseFloat(speedSel?.value || "1") || 1);
    const slider = document.getElementById("timeSlider");
    if (!slider) return;
    stopArchiveMovie();
    setV4Status(`Autoplay: ${getTimelineLabel()} / speed x${speed}`);
    window._swiftTecV4Timer = setInterval(() => {
      const max = parseInt(slider.max || "0", 10) || 0;
      let v = parseInt(slider.value || "0", 10) || 0;
      v += 1;
      if (v > max) v = 0;
      slider.value = String(v);
      dynamicOnSliderChange();
    }, 800 / speed);
  }

  function stopArchiveMovie() {
    if (window._swiftTecV4Timer) {
      clearInterval(window._swiftTecV4Timer);
      window._swiftTecV4Timer = null;
    }
  }

  function loadScriptOnce(url) {
    const urls = [
      url,
      "vendor/satellite.min.js",
      "https://unpkg.com/satellite.js/dist/satellite.min.js",
      "https://cdn.jsdelivr.net/npm/satellite.js/dist/satellite.min.js",
      "https://unpkg.com/satellite.js@5.0.0/dist/satellite.min.js",
      "https://cdn.jsdelivr.net/npm/satellite.js@5.0.0/dist/satellite.min.js",
    ].filter((v, i, a) => v && a.indexOf(v) === i);

    return new Promise((resolve, reject) => {
      if (window.satellite) return resolve();

      let idx = 0;
      const errors = [];
      const tryNext = () => {
        if (window.satellite) return resolve();
        if (idx >= urls.length) {
          return reject(new Error("satellite.js  failed to load: " + errors.join(" / ")));
        }
        const src = urls[idx++];
        const s = document.createElement("script");
        s.src = src;
        s.async = true;
        s.onload = () => {
          if (window.satellite) resolve();
          else {
            errors.push(src + " loaded but window.satellite missing");
            tryNext();
          }
        };
        s.onerror = () => {
          errors.push(src);
          tryNext();
        };
        document.head.appendChild(s);
      };
      tryNext();
    });
  }

  function parseTleText(tle) {
    const lines = String(tle || "").split(/\r?\n/).map(x => x.trim()).filter(Boolean);
    const out = [];
    for (let i = 0; i < lines.length - 2; i++) {
      if (lines[i + 1].startsWith("1 ") && lines[i + 2].startsWith("2 ")) {
        out.push({ name: lines[i], l1: lines[i + 1], l2: lines[i + 2] });
        i += 2;
      } else if (lines[i].startsWith("1 ") && lines[i + 1].startsWith("2 ")) {
        out.push({ name: "SAT-" + lines[i].slice(2, 7).trim(), l1: lines[i], l2: lines[i + 1] });
        i += 1;
      }
    }
    return out;
  }

  function noradFromLine1(l1) {
    const s = String(l1 || "");
    return s.length >= 7 ? s.slice(2, 7).trim() : "";
  }

  function shortSatName(name, constellation, norad) {
    const s = String(name || "").replace(/\s+/g, " ").trim();
    const prn = (s.match(/PRN\s*([A-Z0-9]+)/i) || [])[1];
    if (prn) return `${GNSS_SOURCES[constellation]?.label || constellation} PRN ${prn}`;
    const cospar = (s.match(/\(([A-Z0-9 \-]+)\)/) || [])[1];
    if (cospar) return `${GNSS_SOURCES[constellation]?.label || constellation} ${cospar}`;
    return s || `${GNSS_SOURCES[constellation]?.label || constellation} ${norad}`;
  }

  function selectedConstellationsFromUi() {
    const out = [];
    for (const [key, src] of Object.entries(GNSS_SOURCES)) {
      const cbVisible = document.getElementById(`gnssConstV66_${key}`);
      const cb = cbVisible || document.getElementById(`gnssConst_${key}`);
      if (!cb) {
        if (src.checked) out.push(key);
      } else if (cb.checked) {
        out.push(key);
      }
    }
    return out;
  }

  async function fetchTleIfExists(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) return null;
    const text = await res.text();
    return text;
  }

  function markSelectionChanged() {
    selectionVersion++;
    dopFrameCache.clear();
    tecSmoothCache.clear();
    updateGnssQuickStatus();
    if (typeof requestDraw === "function") requestDraw();
  }

  async function loadGnssDopData() {
    try {
      setV4Status("Loading GNSS TLE… local data/gnss → CelesTrak live fallback");
      await loadScriptOnce(SATELLITE_JS_URL);

      const selectedConst = selectedConstellationsFromUi();
      if (!selectedConst.length) throw new Error("No GNSS constellation selected. Select GPS or another constellation.");

      const previous = new Map(gnssSatList.map(s => [s.id, { selected: s.selected, active: s.active }]));
      const loaded = [];
      const failed = [];

      for (const key of selectedConst) {
        const src = GNSS_SOURCES[key];
        try {
          let tle = await fetchTleIfExists(src.url);
          let tleSource = "local";
          if (!tle && src.liveUrl) {
            tle = await fetchTleIfExists(src.liveUrl);
            tleSource = "CelesTrak";
          }
          if (!tle) {
            failed.push(`${src.label}: not found local/live`);
            continue;
          }
          const records = parseTleText(tle);
          for (const r of records) {
            const norad = noradFromLine1(r.l1);
            const id = `${key}:${norad || r.name}`;
            const prev = previous.get(id);
            loaded.push({
              id,
              constellation: key,
              constellationLabel: src.label,
              norad,
              name: r.name,
              displayName: shortSatName(r.name, key, norad),
              l1: r.l1,
              l2: r.l2,
              satrec: satellite.twoline2satrec(r.l1, r.l2),
              selected: prev ? prev.selected : true,
              active: prev ? prev.active : true,
              lastOk: true,
            });
          }
        } catch (e) {
          failed.push(`${src.label}: ${e.message}`);
        }
      }

      gnssSatList = loaded;
      gnssLoaded = gnssSatList.length > 0;
      selectionVersion++;
      dopFrameCache.clear();
      renderSatelliteSelection();

      const byConst = summarizeByConstellation();
      const summary = Object.entries(byConst).map(([k, n]) => `${GNSS_SOURCES[k]?.label || k}=${n}`).join(" / ");
      const warn = failed.length ? ` / Not fetched: ${failed.join(", ")}` : "";
      setV4Status(`GNSS DOP ready: ${gnssSatList.length} satellites (${summary})${warn}`);
      updateGnssQuickStatus();
      if (typeof requestDraw === "function") requestDraw();
    } catch (e) {
      console.error(e);
      gnssLoaded = false;
      setV4Status("GNSS DOP preparation failed: " + e.message);
    }
  }

  // 後方互換: 既存ボタン名を残す。
  async function loadGpsDopData() {
    return loadGnssDopData();
  }

  function summarizeByConstellation() {
    const out = {};
    for (const s of gnssSatList) out[s.constellation] = (out[s.constellation] || 0) + 1;
    return out;
  }

  function selectedActiveSats() {
    return gnssSatList.filter(s => s.selected && s.active);
  }

  function updateGnssQuickStatus() {
    const el = document.getElementById("gnssQuickStatus");
    if (!el) return;
    const total = gnssSatList.length;
    const active = selectedActiveSats().length;
    const inactive = total - gnssSatList.filter(s => s.active).length;
    const selected = gnssSatList.filter(s => s.selected).length;
    el.textContent = `Loaded=${total} / Use=${active} / Selected=${selected} / inactive=${inactive} / mask=${getElevationMaskDeg()}°`;
  }

  function renderSatelliteSelection() {
    const box = document.getElementById("satelliteSelectionList");
    if (!box) return;

    if (!gnssSatList.length) {
      box.innerHTML = `<div class="small">Not loaded. Click Load GNSS TLE / Prepare DOP first.</div>`;
      updateGnssQuickStatus();
      return;
    }

    const rows = gnssSatList.map((s, idx) => {
      const statusClass = s.active ? "sat-active" : "sat-inactive";
      return `
        <tr>
          <td><input type="checkbox" ${s.selected ? "checked" : ""} onchange="setSatelliteSelected(${idx}, this.checked)"></td>
          <td class="mono">${s.constellationLabel}</td>
          <td>${escapeHtml(s.displayName)}</td>
          <td class="mono">${escapeHtml(s.norad || "--")}</td>
          <td>
            <select onchange="setSatelliteActive(${idx}, this.value === 'active')" class="${statusClass}">
              <option value="active" ${s.active ? "selected" : ""}>Active</option>
              <option value="inactive" ${!s.active ? "selected" : ""}>Inactive</option>
            </select>
          </td>
        </tr>
      `;
    }).join("");

    box.innerHTML = `
      <div style="max-height:260px; overflow:auto; border:1px solid #222b3f; border-radius:6px;">
        <table>
          <thead>
            <tr><th>Use</th><th>System</th><th>Satellite</th><th>NORAD</th><th>Status</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    `;
    updateGnssQuickStatus();
  }

  function escapeHtml(s) {
    return String(s ?? "").replace(/[&<>"']/g, ch => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;"
    }[ch]));
  }

  function setSatelliteSelected(idx, checked) {
    if (!gnssSatList[idx]) return;
    gnssSatList[idx].selected = !!checked;
    markSelectionChanged();
    renderSatelliteSelection();
  }

  function setSatelliteActive(idx, active) {
    if (!gnssSatList[idx]) return;
    gnssSatList[idx].active = !!active;
    if (!active) gnssSatList[idx].selected = false;
    markSelectionChanged();
    renderSatelliteSelection();
  }

  function setAllSatSelected(selected) {
    for (const s of gnssSatList) {
      if (s.active) s.selected = !!selected;
    }
    markSelectionChanged();
    renderSatelliteSelection();
  }

  function setAllSatActive(active) {
    for (const s of gnssSatList) {
      s.active = !!active;
      s.selected = !!active;
    }
    markSelectionChanged();
    renderSatelliteSelection();
  }

  function getElevationMaskDeg() {
    const el = document.getElementById("dopElevationMaskDeg");
    const v = parseFloat(el?.value || "10");
    return isFinite(v) ? c(v, 0, 45) : 10;
  }

  function geodeticToEcfKm(latRad, lonRad, hKm) {
    const a = 6378.137;
    const e2 = 0.00669437999014;
    const sinLat = Math.sin(latRad);
    const cosLat = Math.cos(latRad);
    const n = a / Math.sqrt(1 - e2 * sinLat * sinLat);
    return {
      x: (n + hKm) * cosLat * Math.cos(lonRad),
      y: (n + hKm) * cosLat * Math.sin(lonRad),
      z: (n * (1 - e2) + hKm) * sinLat,
    };
  }

  function invert4(m) {
    const n = 4;
    const a = m.map((row, i) => row.concat([0, 0, 0, 0].map((_, j) => (i === j ? 1 : 0))));
    for (let col = 0; col < n; col++) {
      let pivot = col;
      for (let r = col + 1; r < n; r++) if (Math.abs(a[r][col]) > Math.abs(a[pivot][col])) pivot = r;
      if (Math.abs(a[pivot][col]) < 1e-10) return null;
      if (pivot !== col) [a[pivot], a[col]] = [a[col], a[pivot]];
      const div = a[col][col];
      for (let cc = 0; cc < 2 * n; cc++) a[col][cc] /= div;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const f = a[r][col];
        for (let cc = 0; cc < 2 * n; cc++) a[r][cc] -= f * a[col][cc];
      }
    }
    return a.map(row => row.slice(n));
  }

  function propagatedGnssEcf(time) {
    if (!gnssLoaded || !window.satellite) return [];
    const gmst = satellite.gstime(time);
    const sats = [];
    for (const item of selectedActiveSats()) {
      try {
        const pv = satellite.propagate(item.satrec, time);
        if (!pv || !pv.position) {
          item.lastOk = false;
          continue;
        }
        const ecf = satellite.eciToEcf(pv.position, gmst);
        item.lastOk = isFinite(ecf.x) && isFinite(ecf.y) && isFinite(ecf.z);
        if (item.lastOk) {
          sats.push({
            id: item.id,
            constellation: item.constellation,
            name: item.displayName,
            x: ecf.x, y: ecf.y, z: ecf.z,
          });
        }
      } catch {
        item.lastOk = false;
      }
    }
    return sats;
  }

  function enuLosAndRange(latRad, lonRad, sat, rec) {
    const dx = sat.x - rec.x;
    const dy = sat.y - rec.y;
    const dz = sat.z - rec.z;
    const range = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (!isFinite(range) || range <= 0) return null;

    const sinLat = Math.sin(latRad), cosLat = Math.cos(latRad);
    const sinLon = Math.sin(lonRad), cosLon = Math.cos(lonRad);

    const east = -sinLon * dx + cosLon * dy;
    const north = -sinLat * cosLon * dx - sinLat * sinLon * dy + cosLat * dz;
    const up = cosLat * cosLon * dx + cosLat * sinLon * dy + sinLat * dz;
    const elev = Math.asin(c(up / range, -1, 1));

    return {
      elev,
      ux: dx / range,
      uy: dy / range,
      uz: dz / range,
      east: east / range,
      north: north / range,
      up: up / range,
    };
  }

  function ecefToEnuCov(C, latRad, lonRad) {
    const sinLat = Math.sin(latRad), cosLat = Math.cos(latRad);
    const sinLon = Math.sin(lonRad), cosLon = Math.cos(lonRad);
    const R = [
      [-sinLon,             cosLon,              0],
      [-sinLat * cosLon,   -sinLat * sinLon,    cosLat],
      [ cosLat * cosLon,    cosLat * sinLon,    sinLat],
    ];

    function mulRowCol(r, cidx) {
      let s = 0;
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) s += R[r][a] * C[a][b] * R[cidx][b];
      return s;
    }

    return [
      [mulRowCol(0, 0), mulRowCol(0, 1), mulRowCol(0, 2)],
      [mulRowCol(1, 0), mulRowCol(1, 1), mulRowCol(1, 2)],
      [mulRowCol(2, 0), mulRowCol(2, 1), mulRowCol(2, 2)],
    ];
  }

  function dopAllAt(latDeg, lonDeg, sats, minElevDeg) {
    const latRad = latDeg * Math.PI / 180;
    const lonRad = lonDeg * Math.PI / 180;
    const rec = geodeticToEcfKm(latRad, lonRad, 0);
    const minElevRad = minElevDeg * Math.PI / 180;
    const rows = [];
    let visibleCount = 0;

    for (const sat of sats) {
      const los = enuLosAndRange(latRad, lonRad, sat, rec);
      if (!los) continue;
      if (los.elev < minElevRad) continue;
      visibleCount++;
      // 符号はDOP値に影響しない。clock項を含む4未知数。
      rows.push([-los.ux, -los.uy, -los.uz, 1]);
    }

    if (rows.length < 4) {
      return { count: visibleCount, gdop: NaN, pdop: NaN, hdop: NaN, vdop: NaN, tdop: NaN };
    }

    const n = 4;
    const ata = Array.from({ length: n }, () => Array(n).fill(0));
    for (const r of rows) {
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) ata[i][j] += r[i] * r[j];
    }

    const inv = invert4(ata);
    if (!inv) return { count: visibleCount, gdop: NaN, pdop: NaN, hdop: NaN, vdop: NaN, tdop: NaN };

    const qxx = inv[0][0], qyy = inv[1][1], qzz = inv[2][2], qtt = inv[3][3];
    const Cxyz = [
      [inv[0][0], inv[0][1], inv[0][2]],
      [inv[1][0], inv[1][1], inv[1][2]],
      [inv[2][0], inv[2][1], inv[2][2]],
    ];
    const Cenu = ecefToEnuCov(Cxyz, latRad, lonRad);
    const hdop = Math.sqrt(Math.max(0, Cenu[0][0] + Cenu[1][1]));
    const vdop = Math.sqrt(Math.max(0, Cenu[2][2]));
    const pdop = Math.sqrt(Math.max(0, qxx + qyy + qzz));
    const tdop = Math.sqrt(Math.max(0, qtt));
    const gdop = Math.sqrt(Math.max(0, qxx + qyy + qzz + qtt));

    return { count: visibleCount, gdop, pdop, hdop, vdop, tdop };
  }

  function dopCacheKey(stepIndex) {
    const t = gForecastTimes[stepIndex];
    const ids = selectedActiveSats().map(s => s.id).join(",");
    return `${t ? t.toISOString() : "no-time"}|v${selectionVersion}|mask${getElevationMaskDeg()}|${ids}`;
  }

  function getDopAllFrame(stepIndex) {
    if (!gGrid || !gForecastTimes.length || !gnssLoaded) return null;
    const t = gForecastTimes[stepIndex];
    if (!(t instanceof Date) || isNaN(t.getTime())) return null;
    const key = dopCacheKey(stepIndex);
    if (dopFrameCache.has(key)) return dopFrameCache.get(key);

    const sats = propagatedGnssEcf(t);
    const minElev = getElevationMaskDeg();
    const frame = {
      count: Array.from({ length: gGrid.nLat }, () => Array(gGrid.nLon).fill(0)),
      gdop:  Array.from({ length: gGrid.nLat }, () => Array(gGrid.nLon).fill(NaN)),
      pdop:  Array.from({ length: gGrid.nLat }, () => Array(gGrid.nLon).fill(NaN)),
      hdop:  Array.from({ length: gGrid.nLat }, () => Array(gGrid.nLon).fill(NaN)),
      vdop:  Array.from({ length: gGrid.nLat }, () => Array(gGrid.nLon).fill(NaN)),
      tdop:  Array.from({ length: gGrid.nLat }, () => Array(gGrid.nLon).fill(NaN)),
    };

    for (let i = 0; i < gGrid.nLat; i++) {
      const lat = gGrid.latArr[i];
      for (let j = 0; j < gGrid.nLon; j++) {
        const d = dopAllAt(lat, gGrid.lonArr[j], sats, minElev);
        frame.count[i][j] = d.count;
        frame.gdop[i][j] = d.gdop;
        frame.pdop[i][j] = d.pdop;
        frame.hdop[i][j] = d.hdop;
        frame.vdop[i][j] = d.vdop;
        frame.tdop[i][j] = d.tdop;
      }
    }

    dopFrameCache.set(key, frame);
    // 10分再生で増えすぎないよう簡易上限。
    if (dopFrameCache.size > 10) {
      const firstKey = dopFrameCache.keys().next().value;
      dopFrameCache.delete(firstKey);
    }
    return frame;
  }

  function normalizeDopMode(mode) {
    if (mode === "dop") return "pdop";
    if (mode === "doptec") return "pdoptec";
    return mode;
  }

  function metricForMode(mode) {
    const m = normalizeDopMode(mode);
    if (m === "satcount") return "count";
    if (["gdop", "pdop", "hdop", "vdop", "tdop"].includes(m)) return m;
    if (["gdoptec", "pdoptec", "hdoptec", "vdoptec"].includes(m)) return m.replace("tec", "");
    return null;
  }

  function modeValue(baseTec, i, j, cfg) {
    const m = normalizeDopMode(mapMode);
    if (m === "gps") return baseTec * cfg.kL1;
    if (m === "satcount") {
      const df = getDopAllFrame(currentStepIndex);
      return df ? df.count[i][j] : NaN;
    }
    if (["gdop", "pdop", "hdop", "vdop", "tdop"].includes(m)) {
      const df = getDopAllFrame(currentStepIndex);
      return df ? df[m][i][j] : NaN;
    }
    if (["gdoptec", "pdoptec", "hdoptec", "vdoptec"].includes(m)) {
      const metric = m.replace("tec", "");
      const df = getDopAllFrame(currentStepIndex);
      const dop = df ? df[metric][i][j] : NaN;
      return isFinite(dop) ? dop * baseTec * cfg.kL1 : NaN;
    }
    return baseTec;
  }

  function scaleForMode() {
    const m = normalizeDopMode(mapMode);
    if (m === "gps") return gGpsColorScale;
    if (m === "satcount") return satCountColorScale;
    if (["gdop", "pdop", "hdop", "vdop", "tdop"].includes(m)) return dopColorScale;
    if (["gdoptec", "pdoptec", "hdoptec", "vdoptec"].includes(m)) return dopTecColorScale;
    return gTecColorScale;
  }

  function titleForMode() {
    const m = normalizeDopMode(mapMode);
    if (m === "gps") return "GPS L1 [m]";
    if (m === "satcount") return "Visible GNSS Sats";
    if (m === "gdop") return "GDOP";
    if (m === "pdop") return "PDOP";
    if (m === "hdop") return "HDOP";
    if (m === "vdop") return "VDOP";
    if (m === "tdop") return "TDOP";
    if (m === "gdoptec") return "GDOP×L1 [m]";
    if (m === "pdoptec") return "PDOP×L1 [m]";
    if (m === "hdoptec") return "HDOP×L1 [m]";
    if (m === "vdoptec") return "VDOP×L1 [m]";
    return "TEC [TECU]";
  }

  function parseCssColorToRgb(css) {
    const s = String(css || "").trim();
    if (!s) return [255, 255, 255];
    if (s.startsWith("#")) {
      let h = s.slice(1);
      if (h.length === 3) h = h.split("").map(ch => ch + ch).join("");
      if (h.length === 6) {
        return [
          parseInt(h.slice(0, 2), 16),
          parseInt(h.slice(2, 4), 16),
          parseInt(h.slice(4, 6), 16),
        ];
      }
    }
    const m = s.match(/rgba?\(([^)]+)\)/i);
    if (m) {
      const parts = m[1].split(",").map(v => Number(v.trim()));
      return [parts[0] || 0, parts[1] || 0, parts[2] || 0];
    }
    return [255, 255, 255];
  }

  function colorToRgbaArray(css, alpha = 255) {
    const [r, g, b] = parseCssColorToRgb(css);
    return [r, g, b, alpha];
  }

  function sampleArrayBilinear(arr, iFloat, jFloat) {
    if (!arr) return NaN;
    const i0 = Math.floor(iFloat), j0 = Math.floor(jFloat);
    const i1 = Math.min(gGrid.nLat - 1, i0 + 1), j1 = Math.min(gGrid.nLon - 1, j0 + 1);
    const fi = c(iFloat - i0, 0, 1), fj = c(jFloat - j0, 0, 1);
    const v00 = Number(arr?.[i0]?.[j0]);
    const v10 = Number(arr?.[i1]?.[j0]);
    const v01 = Number(arr?.[i0]?.[j1]);
    const v11 = Number(arr?.[i1]?.[j1]);
    const vals = [v00, v10, v01, v11].filter(v => isFinite(v));
    if (!vals.length) return NaN;
    const fallback = vals.reduce((a, b) => a + b, 0) / vals.length;
    const a00 = isFinite(v00) ? v00 : fallback;
    const a10 = isFinite(v10) ? v10 : fallback;
    const a01 = isFinite(v01) ? v01 : fallback;
    const a11 = isFinite(v11) ? v11 : fallback;
    const top = a00 * (1 - fj) + a01 * fj;
    const bottom = a10 * (1 - fj) + a11 * fj;
    return top * (1 - fi) + bottom * fi;
  }

  function sampleModeValueBilinear(tecFrame, dopFrame, iFloat, jFloat, cfg) {
    const m = normalizeDopMode(mapMode);
    const tec = sampleArrayBilinear(tecFrame, iFloat, jFloat);
    if (m === "gps") return isFinite(tec) ? tec * cfg.kL1 : NaN;
    if (m === "satcount") return sampleArrayBilinear(dopFrame?.count, iFloat, jFloat);
    if (["gdop", "pdop", "hdop", "vdop", "tdop"].includes(m)) {
      return sampleArrayBilinear(dopFrame?.[m], iFloat, jFloat);
    }
    if (["gdoptec", "pdoptec", "hdoptec", "vdoptec"].includes(m)) {
      const metric = m.replace("tec", "");
      const dop = sampleArrayBilinear(dopFrame?.[metric], iFloat, jFloat);
      return (isFinite(dop) && isFinite(tec)) ? dop * tec * cfg.kL1 : NaN;
    }
    return tec;
  }

  function getAdaptiveColorEnabled() {
    const el = document.getElementById("adaptiveColorScaleSelect");
    if (!el) return true;
    return el.value !== "fixed";
  }

  function percentileSorted(sorted, p) {
    if (!sorted.length) return NaN;
    const x = c(p, 0, 1) * (sorted.length - 1);
    const i = Math.floor(x);
    const f = x - i;
    const a = sorted[i];
    const b = sorted[Math.min(sorted.length - 1, i + 1)];
    return a * (1 - f) + b * f;
  }

  function adaptiveScaleForFrame(frame, cfg, baseScale) {
    if (!getAdaptiveColorEnabled()) return baseScale;
    const m = normalizeDopMode(mapMode);
    // DOP単独と衛星数は物理的な固定レンジの方が見やすい。
    if (["satcount", "gdop", "pdop", "hdop", "vdop", "tdop"].includes(m)) return baseScale;

    const dopFrame = isDopLikeMode() ? getDopAllFrame(currentStepIndex) : null;
    const vals = [];
    const nLat = gGrid?.nLat || 0;
    const nLon = gGrid?.nLon || 0;
    const stepI = Math.max(1, Math.floor(nLat / 80));
    const stepJ = Math.max(1, Math.floor(nLon / 120));
    for (let i = 0; i < nLat; i += stepI) {
      for (let j = 0; j < nLon; j += stepJ) {
        let v;
        if (["gdoptec", "pdoptec", "hdoptec", "vdoptec"].includes(m)) {
          const metric = m.replace("tec", "");
          const dop = Number(dopFrame?.[metric]?.[i]?.[j]);
          const tec = Number(frame?.[i]?.[j]);
          v = (isFinite(dop) && isFinite(tec)) ? dop * tec * cfg.kL1 : NaN;
        } else {
          v = modeValue(Number(frame?.[i]?.[j]), i, j, cfg);
        }
        if (isFinite(v)) vals.push(v);
      }
    }
    if (vals.length < 8) return baseScale;
    vals.sort((a, b) => a - b);
    let p05 = percentileSorted(vals, 0.05);
    let p45 = percentileSorted(vals, 0.45);
    let p75 = percentileSorted(vals, 0.75);
    let p97 = percentileSorted(vals, 0.97);

    const med = percentileSorted(vals, 0.50);
    let range = p97 - p05;
    const minRange = m === "tec" ? Math.max(4, med * 0.35) : Math.max(1, Math.abs(med) * 0.35);
    if (!isFinite(range) || range < minRange) {
      p05 = Math.max(0, med - minRange / 2);
      p97 = med + minRange / 2;
      p45 = p05 + (p97 - p05) * 0.42;
      p75 = p05 + (p97 - p05) * 0.72;
    }

    const colors = baseScale.map(s => s.color);
    return [
      { limit: +p05.toFixed(2), color: colors[0] || "#0000ff" },
      { limit: +p45.toFixed(2), color: colors[1] || "#ffffff" },
      { limit: +p75.toFixed(2), color: colors[2] || "#ffff00" },
      { limit: +p97.toFixed(2), color: colors[3] || "#ff0000" },
    ];
  }

  function drawSmoothHeatmap(frame, cfg, scale) {
    const w = tecCanvas.width, h = tecCanvas.height;
    if (w <= 0 || h <= 0) return;

    // 高解像度でも重くなり過ぎないよう、内部解像度を少し落として描画し、canvasで拡大する。
    const qualityEl = document.getElementById("heatmapQualitySelect");
    const q = qualityEl ? parseFloat(qualityEl.value || "0.65") : 0.65;
    const renderScale = c(q || 0.65, 0.3, 1.0);
    const rw = Math.max(240, Math.round(w * renderScale));
    const rh = Math.max(160, Math.round(h * renderScale));

    const off = document.createElement("canvas");
    off.width = rw;
    off.height = rh;
    const ctx = off.getContext("2d");
    const img = ctx.createImageData(rw, rh);
    const data = img.data;
    const alphaByte = Math.round(c(tecAlpha, 0, 1) * 255);

    const latMax = gGrid.latArr[gGrid.nLat - 1];
    const latMin = gGrid.latArr[0];
    const lonMin = gGrid.lonArr[0];
    const lonMax = gGrid.lonArr[gGrid.nLon - 1];

    const latSpan = Math.max(1e-6, latMax - latMin);
    const lonSpan = Math.max(1e-6, lonMax - lonMin);

    const dopFrame = isDopLikeMode() ? getDopAllFrame(currentStepIndex) : null;

    const latByY = new Array(rh);
    for (let y = 0; y < rh; y++) {
      const py = (y + 0.5) / renderScale;
      const ll = map.containerPointToLatLng([w / 2, py]);
      latByY[y] = c(ll.lat, latMin, latMax);
    }

    const lonByX = new Array(rw);
    for (let x = 0; x < rw; x++) {
      const px = (x + 0.5) / renderScale;
      const ll = map.containerPointToLatLng([px, h / 2]);
      let lon = ll.lng;
      while (lon < lonMin) lon += 360;
      while (lon > lonMax) lon -= 360;
      lonByX[x] = c(lon, lonMin, lonMax);
    }

    for (let y = 0; y < rh; y++) {
      const lat = latByY[y];
      const iFloat = ((lat - latMin) / latSpan) * (gGrid.nLat - 1);
      for (let x = 0; x < rw; x++) {
        const lon = lonByX[x];
        const jFloat = ((lon - lonMin) / lonSpan) * (gGrid.nLon - 1);
        const val = sampleModeValueBilinear(frame, dopFrame, iFloat, jFloat, cfg);
        if (!isFinite(val)) continue;
        const rgba = colorToRgbaArray(valueToColor(val, scale), alphaByte);
        const k = (y * rw + x) * 4;
        data[k] = rgba[0];
        data[k + 1] = rgba[1];
        data[k + 2] = rgba[2];
        data[k + 3] = rgba[3];
      }
    }

    ctx.putImageData(img, 0, 0);
    tecCtx.imageSmoothingEnabled = true;
    tecCtx.clearRect(0, 0, w, h);
    tecCtx.drawImage(off, 0, 0, w, h);
  }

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

  function installOverrides() {
    if (typeof onSliderChange === "function") onSliderChange = dynamicOnSliderChange;
    if (typeof changeMapMode === "function" && !originalChangeMapMode) originalChangeMapMode = changeMapMode;
    changeMapMode = function () {
      mapMode = document.getElementById("mapModeSelect")?.value || "tec";
      applyTimelineForCurrentMode(false);
      if (typeof updateLegend === "function") updateLegend();
      if (typeof requestDraw === "function") requestDraw();
      setV4Status(`Display mode changed: ${titleForMode()} / ${getTimelineLabel()}`);
    };

    if (typeof drawTecOverlay === "function" && !originalDrawTecOverlay) originalDrawTecOverlay = drawTecOverlay;
    drawTecOverlay = function () {
      if (!map || !tecCanvas || !tecCtx) return;
      if (!gGrid || !gForecastTimes.length) return;

      const w = tecCanvas.width, h = tecCanvas.height;
      tecCtx.clearRect(0, 0, w, h);

      const frame = currentTecGrid();
      if (!frame) return;

      const cfg = getConfigFromUI();
      // Filled bands and contour lines share a single visible scalar field.
      tecCtx.globalAlpha = 1;
      drawSwiftContours(frame, cfg);
    };

    if (typeof updateLegend === "function" && !originalUpdateLegend) originalUpdateLegend = updateLegend;
    updateLegend = function () {
      if (!map) return;
      if (tecLegendControl) {
        tecLegendControl.remove();
        tecLegendControl = null;
      }
      const scale = scaleForMode();
      const title = titleForMode();
      tecLegendControl = L.control({ position: "bottomright" });
      tecLegendControl.onAdd = function () {
        const div = L.DomUtil.create("div", "leaflet-control tec-legend");
        const minLabel = scale[0]?.limit ?? 0;
        const maxLabel = scale[scale.length - 1]?.limit ?? "--";
        div.innerHTML = `
          <div class="tec-legend-title">${title}</div>
          <canvas id="legendBar" width="18" height="130" style="display:block;margin:0 auto 4px auto;border:1px solid #444;border-radius:4px;"></canvas>
          <div class="tec-legend-labels"><span>${minLabel}</span><span>${maxLabel}</span></div>
        `;
        setTimeout(() => {
          const c0 = document.getElementById("legendBar");
          if (!c0) return;
          const ctx = c0.getContext("2d");
          const minV = Number(minLabel) || 0;
          const maxV = Number(maxLabel) || 1;
          for (let y = 0; y < c0.height; y++) {
            const v = maxV - (maxV - minV) * (y / Math.max(1, c0.height - 1));
            ctx.fillStyle = valueToColor(v, scale);
            ctx.fillRect(0, y, c0.width, 1);
          }
        }, 0);
        return div;
      };
      tecLegendControl.addTo(map);
      swiftFilledLegendV1();
    };

    if (typeof sampleAtLatLon === "function" && !originalSampleAtLatLon) originalSampleAtLatLon = sampleAtLatLon;
    sampleAtLatLon = function (lat, lon) {
      if (!gGrid || !gForecastTimes.length) return "No calculation yet.";
      let bestI = 0, bestJ = 0, bestD = 1e99;
      for (let i = 0; i < gGrid.nLat; i++) {
        const dLat = Math.abs(gGrid.latArr[i] - lat);
        if (dLat > bestD) continue;
        for (let j = 0; j < gGrid.nLon; j++) {
          let dLon = Math.abs(gGrid.lonArr[j] - lon);
          dLon = Math.min(dLon, 360 - dLon);
          const d = dLat + dLon * 0.4;
          if (d < bestD) { bestD = d; bestI = i; bestJ = j; }
        }
      }
      const frame = currentTecGrid();
      const tec = frame?.[bestI]?.[bestJ];
      const cfg = getConfigFromUI();
      const l1 = (isFinite(tec) ? tec : 0) * cfg.kL1;
      const df = getDopAllFrame(currentStepIndex);
      const t = gForecastTimes[currentStepIndex];
      const vals = {
        count: df ? df.count[bestI][bestJ] : NaN,
        gdop: df ? df.gdop[bestI][bestJ] : NaN,
        pdop: df ? df.pdop[bestI][bestJ] : NaN,
        hdop: df ? df.hdop[bestI][bestJ] : NaN,
        vdop: df ? df.vdop[bestI][bestJ] : NaN,
        tdop: df ? df.tdop[bestI][bestJ] : NaN,
      };
      function f(v, digits = 2) { return isFinite(v) ? Number(v).toFixed(digits) : "--"; }
      return [
        `Clicked: lat=${lat.toFixed(3)}, lon=${lon.toFixed(3)}`,
        `Nearest Grid: lat=${gGrid.latArr[bestI].toFixed(2)}, lon=${gGrid.lonArr[bestJ].toFixed(2)}`,
        `Time: ${(t ? isoNoMs(t) : "--")}`,
        `TEC: ${(isFinite(tec) ? tec.toFixed(2) : "NaN")} TECU`,
        `L1 iono error: ${l1.toFixed(2)} m`,
        `Visible GNSS sats: ${isFinite(vals.count) ? vals.count : "--"}`,
        `GDOP: ${f(vals.gdop)} / PDOP: ${f(vals.pdop)} / HDOP: ${f(vals.hdop)} / VDOP: ${f(vals.vdop)} / TDOP: ${f(vals.tdop)}`,
        `GDOP×L1: ${f(vals.gdop * l1)} m`,
        `PDOP×L1: ${f(vals.pdop * l1)} m`,
        `HDOP×L1: ${f(vals.hdop * l1)} m`,
        `VDOP×L1: ${f(vals.vdop * l1)} m`,
        `GNSS selected-active: ${selectedActiveSats().length} / loaded: ${gnssSatList.length}`,
      ].join("\n");
    };
  }

  function addModeOptions() {
    const sel = document.getElementById("mapModeSelect");
    if (!sel) return;
    const opts = [
      ["satcount", "Visible GNSS satellites"],
      ["gdop", "GDOP"],
      ["pdop", "PDOP"],
      ["hdop", "HDOP"],
      ["vdop", "VDOP"],
      ["tdop", "TDOP"],
      ["gdoptec", "GDOP × TEC positioning error [m]"],
      ["pdoptec", "PDOP × TEC positioning error [m]"],
      ["hdoptec", "HDOP × TEC horizontal error [m]"],
      ["vdoptec", "VDOP × TEC vertical error [m]"],
      // 後方互換
      ["dop", "GPS PDOP (legacy)"],
      ["doptec", "DOP × TEC (legacy)"],
    ];
    for (const [value, label] of opts) {
      if ([...sel.options].some(o => o.value === value)) continue;
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = label;
      sel.appendChild(opt);
    }
  }

  function ensureGnssUi() {
    // 既存HTMLに8bカードが無い場合の最低限フォールバック。
    if (document.getElementById("satelliteSelectionList")) {
      setupConstellationDefaults();
      return;
    }
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <div class="card-header"><h2>8b. GNSS / DOP Settings</h2><span>multi-GNSS / satellite select</span></div>
      <div class="small">Select GPS / Galileo / GLONASS / BeiDou / QZSS to calculate DOP.</div>
      <div class="row small" id="gnssConstellationBox"></div>
      <div class="row small">
        <div>Elevation mask[deg]:<br><input id="dopElevationMaskDeg" type="number" value="10" min="0" max="45" step="1" style="width:80px;" onchange="markGnssSelectionChanged()"></div>
        <div>Rendering quality:<br>
          <select id="heatmapQualitySelect" onchange="requestDraw()">
            <option value="0.45">Lightweight</option>
            <option value="0.65" selected>Standard</option>
            <option value="1.0">High detail</option>
          </select>
        </div>
      </div>
      <div class="row">
        <button onclick="loadGnssDopData()">Load GNSS TLE / Prepare DOP</button>
        <button class="secondary" onclick="setAllSatSelected(true)">Select all satellites</button>
        <button class="secondary" onclick="setAllSatSelected(false)">Deselect all satellites</button>
        <button class="secondary" onclick="setAllSatActive(true)">All active</button>
        <button class="secondary" onclick="setAllSatActive(false)">All inactive</button>
      </div>
      <div class="small" id="gnssQuickStatus">GNSS not loaded</div>
      <div id="satelliteSelectionList"></div>
    `;
    const sidebar = document.querySelector(".sidebar");
    const target = document.getElementById("v4ArchiveStatus")?.closest(".card");
    if (sidebar && target) target.insertAdjacentElement("afterend", card);
    else if (sidebar) sidebar.appendChild(card);
    setupConstellationDefaults();
  }

  function setupConstellationDefaults() {
    const box = document.getElementById("gnssConstellationBox");
    if (box && !box.dataset.ready) {
      box.innerHTML = Object.entries(GNSS_SOURCES).map(([key, src]) => `
        <label class="small" style="white-space:nowrap;">
          <input id="gnssConst_${key}" type="checkbox" ${src.checked ? "checked" : ""}>
          ${src.label}
        </label>
      `).join(" ");
      box.dataset.ready = "1";
    }
    const q = document.getElementById("heatmapQualitySelect");
    if (q && !q.value) q.value = "0.65";
    renderSatelliteSelection();
  }



  /* =========================================================
   * Forecast TEC API source selector
   * - NOAA direct API: SWPC geojson_2d_urt latest 24h / 30min slots
   * - Archive data API: docs/data/tec/index.json + json.gz latest/selected 24h
   * The original SWIFT-TEC forecast model is kept. Only the input TEC source is switched.
   * ========================================================= */
  const NOAA_GLOTEC_INDEX_DIRECT_URL = "https://services.swpc.noaa.gov/products/glotec/geojson_2d_urt.json";
  const NOAA_GLOTEC_BASE_DIRECT_URL = "https://services.swpc.noaa.gov/products/glotec/geojson_2d_urt/";
  const FORECAST_TEC_SOURCE_STORAGE_KEY = "swifttec_forecast_tec_api_source_v1";
  const FORECAST_TEC_SLOT_MIN = 30;
  const FORECAST_TEC_WINDOW_HOURS = 24;
  const FORECAST_TEC_MAX_DIFF_MIN = 24;

  function parseUtcFromGloTecFilenameV48(name) {
    const m = String(name || "").match(/(\d{8})T(\d{6})Z/i);
    if (!m) return null;
    const y = Number(m[1].slice(0, 4));
    const mo = Number(m[1].slice(4, 6));
    const d = Number(m[1].slice(6, 8));
    const hh = Number(m[2].slice(0, 2));
    const mm = Number(m[2].slice(2, 4));
    const ss = Number(m[2].slice(4, 6));
    const t = new Date(Date.UTC(y, mo - 1, d, hh, mm, ss));
    return isNaN(t.getTime()) ? null : t;
  }

  function basenameV48(path) {
    return String(path || "").replace(/\/$/, "").split("/").pop() || "";
  }

  function asNoaaGloTecUrlV48(path) {
    const p = String(path || "");
    if (p.startsWith("http://") || p.startsWith("https://")) return p;
    if (p.includes("/")) return "https://services.swpc.noaa.gov/" + p.replace(/^\/+/, "");
    return NOAA_GLOTEC_BASE_DIRECT_URL + p;
  }

  function normalizeNoaaGloTecIndexV48(obj) {
    let items = [];
    if (Array.isArray(obj)) items = obj;
    else if (obj && typeof obj === "object") {
      for (const key of ["files", "data", "items"]) {
        if (Array.isArray(obj[key])) { items = obj[key]; break; }
      }
      if (!items.length) {
        for (const v of Object.values(obj)) {
          if (Array.isArray(v)) { items = v; break; }
        }
      }
    }
    return items.map(x => {
      if (typeof x === "string") return x;
      if (x && typeof x === "object") return x.url || x.href || x.path || x.name || x.file || x.filename || "";
      return String(x || "");
    }).filter(x => x.toLowerCase().includes(".geojson"));
  }

  function floorUtcToSlotV48(t, stepMin = FORECAST_TEC_SLOT_MIN) {
    const d = new Date(Date.UTC(t.getUTCFullYear(), t.getUTCMonth(), t.getUTCDate(), t.getUTCHours(), t.getUTCMinutes(), 0));
    const total = d.getUTCHours() * 60 + d.getUTCMinutes();
    const floored = Math.floor(total / stepMin) * stepMin;
    return new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate(), 0, floored, 0));
  }

  function buildForecastTecTargetSlotsV48(endTime, hours = FORECAST_TEC_WINDOW_HOURS, stepMin = FORECAST_TEC_SLOT_MIN) {
    const end = floorUtcToSlotV48(endTime, stepMin);
    const n = Math.round((hours * 60) / stepMin);
    const start = new Date(end.getTime() - (n - 1) * stepMin * 60000);
    const out = [];
    for (let k = 0; k < n; k++) out.push(new Date(start.getTime() + k * stepMin * 60000));
    return out;
  }

  function nearestEntryForSlotV48(entries, slot, maxDiffMin = FORECAST_TEC_MAX_DIFF_MIN) {
    let best = null;
    let bestDiff = Infinity;
    for (const e of entries) {
      const diff = Math.abs(e.time.getTime() - slot.getTime());
      if (diff < bestDiff) { bestDiff = diff; best = e; }
    }
    if (!best || bestDiff > maxDiffMin * 60000) return null;
    return best;
  }

  function setForecastTecApiStatus(msg) {
    const el = document.getElementById("forecastTecApiStatus");
    if (el) el.textContent = msg || "";
    if (msg && typeof logInfo === "function") logInfo(msg);
  }

  function getForecastTecApiMode() {
    return document.getElementById("forecastTecApiSourceSelect")?.value || "noaa_direct_30m";
  }

  function setForecastTecApiMode(mode) {
    const sel = document.getElementById("forecastTecApiSourceSelect");
    if (sel) sel.value = mode;
    localStorage.setItem(FORECAST_TEC_SOURCE_STORAGE_KEY, mode);
  }

  function populateForecastTecArchiveEndSelect() {
    const sel = document.getElementById("forecastTecArchiveEndSelect");
    if (!sel || !archiveIndex || !Array.isArray(archiveIndex.frames)) return;
    const old = sel.value;
    sel.innerHTML = "";
    const frames = archiveIndex.frames.slice().sort((a, b) => String(a.time_utc).localeCompare(String(b.time_utc)));
    for (const f of frames) {
      const opt = document.createElement("option");
      opt.value = f.time_utc;
      opt.textContent = String(f.time_utc).replace(".000Z", "Z");
      sel.appendChild(opt);
    }
    if (old && [...sel.options].some(o => o.value === old)) sel.value = old;
    else if (frames.length) sel.value = frames[frames.length - 1].time_utc;
  }

  function ensureForecastTecApiUi() {
    if (document.getElementById("forecastTecApiCard")) return;
    const card = document.createElement("div");
    card.className = "card";
    card.id = "forecastTecApiCard";
    card.innerHTML = `
      <div class="card-header"><h2>8c. Forecast TEC API Input</h2><span>Direct NOAA / archived data</span></div>
      <div class="small">
        • Select forecast TEC input from <b>direct NOAA API</b> or <b>the docs/data/tec archive API</b>.<br>
        • Both sources provide <b>the past 24 hours at 30-minute intervals</b> for the original SWIFT-TEC Base extraction + Kp/flare additive model.
      </div>
      <div class="row small" style="margin-top:6px;">
        <div style="flex:1.4;">
          Forecast TEC source:<br>
          <select id="forecastTecApiSourceSelect" style="width:100%;" onchange="setForecastTecApiMode(this.value)">
            <option value="noaa_direct_30m">Direct NOAA API (latest 24 h / 30 min)</option>
            <option value="archive_data_30m">Archived data API (24 h up to selected time / 30 min)</option>
          </select>
        </div>
        <div style="flex:1;">
          data APIEnd UTC:<br>
          <select id="forecastTecArchiveEndSelect" style="width:100%;"></select>
        </div>
      </div>
      <div class="row" style="margin-top:4px;">
        <button onclick="loadForecastTecFromSelectedApi(false)">Fetch forecast TEC via API</button>
        <button class="secondary" onclick="loadForecastTecFromSelectedApi(true)">Fetch again and run forecast</button>
      </div>
      <div class="row small" style="margin-top:4px;">
        <label><input type="checkbox" id="forecastTecAutoFetch" checked> Automatically fetch this source before forecasting</label>
        <span class="pill" id="forecastTecReadyPill">TEC input: not fetched</span>
      </div>
      <div class="small" id="forecastTecApiStatus">Forecast TEC API not fetched</div>
    `;
    const sidebar = document.querySelector(".sidebar");
    const target = document.getElementById("v4ArchiveStatus")?.closest(".card");
    if (sidebar && target) target.insertAdjacentElement("afterend", card);
    else if (sidebar) sidebar.appendChild(card);

    const saved = localStorage.getItem(FORECAST_TEC_SOURCE_STORAGE_KEY);
    if (saved) setForecastTecApiMode(saved);
    populateForecastTecArchiveEndSelect();
  }

  async function loadForecastTecFromNoaaDirectApi30m() {
    setForecastTecApiStatus("Fetching forecast TEC at 30-minute intervals from NOAA API…");
    const idx = await fetch(NOAA_GLOTEC_INDEX_DIRECT_URL, { cache: "no-store" });
    if (!idx.ok) throw new Error(`NOAA index HTTP ${idx.status}`);
    const obj = await idx.json();
    const paths = normalizeNoaaGloTecIndexV48(obj);
    if (!paths.length) throw new Error("No GeoJSON found in NOAA GloTEC index.");

    const entries = paths.map(p => {
      const fn = basenameV48(p);
      const time = parseUtcFromGloTecFilenameV48(fn) || parseUtcFromGloTecFilenameV48(p);
      return time ? { fn, time, url: asNoaaGloTecUrlV48(p) } : null;
    }).filter(Boolean).sort((a, b) => a.time - b.time);
    if (!entries.length) throw new Error("Cannot extract UTC from NOAA GeoJSON filenames.");

    const latest = entries[entries.length - 1].time;
    const targets = buildForecastTecTargetSlotsV48(latest, FORECAST_TEC_WINDOW_HOURS, FORECAST_TEC_SLOT_MIN);
    const picks = targets.map(slot => nearestEntryForSlotV48(entries, slot, FORECAST_TEC_MAX_DIFF_MIN));
    const miss = picks.filter(x => !x).length;
    if (miss) throw new Error(`Missing 30-minute slots from NOAA API: ${miss}/${targets.length} slots`);

    const frames = [];
    for (let k = 0; k < picks.length; k++) {
      const p = picks[k];
      setForecastTecApiStatus(`NOAA API fetching ${k + 1}/${picks.length}: ${p.fn}`);
      const res = await fetch(p.url, { cache: "no-store" });
      if (!res.ok) throw new Error(`NOAA GeoJSON HTTP ${res.status}: ${p.fn}`);
      const txt = await res.text();
      const f = parseNoaaGloTecGeoJson(txt, targets[k], 2.0, 5.0);
      frames.push({ frame: f, time: targets[k], file: p.fn });
    }
    installForecastTecFramesV48(frames, "direct NOAA API 30-minute values");
  }

  async function loadForecastTecFromArchiveDataApi30m() {
    setForecastTecApiStatus("Fetching forecast TEC at 30-minute intervals from data/tec API…");
    await loadTecArchiveIndex(true);
    populateForecastTecArchiveEndSelect();
    const frames = archiveIndex?.frames || [];
    if (!frames.length) throw new Error("No history in data/tec/index.json. Run Fetch NOAA TEC archive first.");

    const endSel = document.getElementById("forecastTecArchiveEndSelect");
    const endTime = endSel?.value ? new Date(endSel.value) : new Date(frames[frames.length - 1].time_utc);
    if (isNaN(endTime.getTime())) throw new Error("Invalid data API end time (UTC).");
    const targets = buildForecastTecTargetSlotsV48(endTime, FORECAST_TEC_WINDOW_HOURS, FORECAST_TEC_SLOT_MIN);

    const entries = frames.map(f => ({
      time: new Date(f.time_utc),
      file: f.file,
      raw: f,
    })).filter(e => !isNaN(e.time.getTime())).sort((a, b) => a.time - b.time);

    const picks = targets.map(slot => nearestEntryForSlotV48(entries, slot, 16));
    const miss = picks.filter(x => !x).length;
    if (miss) throw new Error(`Missing 30-minute slots from data/tec API: ${miss}/${targets.length} slots. Run the archive workflow.`);

    const loaded = [];
    for (let k = 0; k < picks.length; k++) {
      const p = picks[k];
      setForecastTecApiStatus(`data API fetching ${k + 1}/${picks.length}: ${p.file}`);
      const fr = await loadArchiveFrame(p.raw);
      loaded.push({
        frame: {
          latArr: fr.gridMeta.latArr,
          lonArr: fr.gridMeta.lonArr,
          nLat: fr.gridMeta.nLat,
          nLon: fr.gridMeta.nLon,
          grid: fr.grid,
          validTime: targets[k],
        },
        time: targets[k],
        file: p.file,
      });
    }
    installForecastTecFramesV48(loaded, "data/tec archive API, 30-minute values");
  }

  function installForecastTecFramesV48(items, label) {
    if (!items.length) throw new Error("Forecast TEC frames are empty.");
    gNoaaDayFrames = items.map(x => x.frame);
    gNoaaDayTimes = items.map(x => x.time);
    gNoaaDayFiles = items.map(x => x.file || "");
    const first = gNoaaDayTimes[0];
    gNoaaDayKey = first instanceof Date && !isNaN(first.getTime()) ? first.toISOString().slice(0, 10) : null;
    forecastTecApiReady = true;
    forecastTecApiSourceLabel = label;

    const tecSel = document.getElementById("tecSourceSelect");
    if (tecSel) tecSel.value = "noaa";
    const pill = document.getElementById("forecastTecReadyPill");
    if (pill) pill.textContent = `TEC input: ${label} / ${items.length} frames`;

    if (typeof renderNoaa12Table === "function") renderNoaa12Table();
    if (typeof fillForecastStartCandidates === "function") fillForecastStartCandidates();
    setForecastTecApiStatus(`${label}: ${items.length} framesFetch complete / ${isoNoMs(gNoaaDayTimes[0])} 〜 ${isoNoMs(gNoaaDayTimes[gNoaaDayTimes.length - 1])}`);
  }

  async function loadForecastTecFromSelectedApi(runAfter = false) {
    const mode = getForecastTecApiMode();
    setForecastTecApiMode(mode);
    if (mode === "archive_data_30m") await loadForecastTecFromArchiveDataApi30m();
    else await loadForecastTecFromNoaaDirectApi30m();
    if (runAfter && typeof runForecast === "function") runForecast();
  }

  function buildGenericNoaaTecTodFromFramesV48(frames, times, stepMinutes = 30) {
    if (!frames || frames.length < 2 || !times || times.length < 2) return null;
    const good = frames.map((frame, i) => ({ frame, time: times[i] }))
      .filter(x => x.time instanceof Date && !isNaN(x.time.getTime()) && x.frame && Array.isArray(x.frame.grid))
      .sort((a, b) => a.time - b.time);
    if (good.length < 2) return null;

    const first = good[0].time;
    const dayStart = new Date(Date.UTC(first.getUTCFullYear(), first.getUTCMonth(), first.getUTCDate(), 0, 0, 0));
    const n = Math.round(24 * 60 / stepMinutes);
    const out = [];

    function todMinutes(t) { return t.getUTCHours() * 60 + t.getUTCMinutes() + t.getUTCSeconds() / 60; }
    const source = good.map(x => ({ ...x, mins: todMinutes(x.time) })).sort((a, b) => a.mins - b.mins);

    function bracket(mins) {
      let lo = source[0], hi = source[source.length - 1];
      for (let i = 0; i < source.length - 1; i++) {
        if (source[i].mins <= mins && mins <= source[i + 1].mins) return [source[i], source[i + 1], false];
      }
      // wrap around midnight
      if (mins < source[0].mins) return [source[source.length - 1], source[0], true];
      return [source[source.length - 1], source[0], true];
    }

    for (let k = 0; k < n; k++) {
      const mins = k * stepMinutes;
      const [lo, hi, wrap] = bracket(mins);
      let loM = lo.mins;
      let hiM = hi.mins;
      let m = mins;
      if (wrap) {
        if (hiM < loM) hiM += 1440;
        if (m < loM) m += 1440;
      }
      const span = Math.max(1, hiM - loM);
      const f = c((m - loM) / span, 0, 1);
      const A = lo.frame;
      const B = hi.frame;
      const nLat = A.nLat, nLon = A.nLon;
      const grid = Array.from({ length: nLat }, () => Array(nLon).fill(0));
      for (let i = 0; i < nLat; i++) {
        for (let j = 0; j < nLon; j++) {
          const v0 = Number(A.grid?.[i]?.[j]);
          const v1 = Number(B.grid?.[i]?.[j]);
          const a = isFinite(v0) ? v0 : (isFinite(v1) ? v1 : 0);
          const b = isFinite(v1) ? v1 : a;
          grid[i][j] = a + (b - a) * f;
        }
      }
      out.push({ latArr: A.latArr, lonArr: A.lonArr, nLat, nLon, grid });
    }

    return { stepMinutes, frames: out, dayKey: toDayKeyUtc(dayStart), gridMeta: good[0].frame, sourceCount: good.length };
  }

  function installForecastTecApiOverrides() {
    if (typeof readTecInputs === "function" && !originalReadTecInputsForForecastApi) {
      originalReadTecInputsForForecastApi = readTecInputs;
      readTecInputs = function () {
        const src = document.getElementById("tecSourceSelect")?.value || "noaa";
        if (src === "noaa") {
          if (!gNoaaDayFrames || gNoaaDayFrames.length < 2) {
            throw new Error("NOAA input is missing. Fetch forecast TEC in section 8c or enable automatic fetching.");
          }
          return { source: "noaa", frames: gNoaaDayFrames, times: gNoaaDayTimes || [], gridMeta: gNoaaDayFrames[0] };
        }
        return originalReadTecInputsForForecastApi();
      };
    }

    if (typeof buildNoaaTecTodFrom12Frames === "function" && !originalBuildNoaaTecTodForForecastApi) {
      originalBuildNoaaTecTodForForecastApi = buildNoaaTecTodFrom12Frames;
      buildNoaaTecTodFrom12Frames = function (frames, times, stepMinutes = 30) {
        return buildGenericNoaaTecTodFromFramesV48(frames, times, stepMinutes);
      };
    }

    if (typeof fillForecastStartCandidates === "function" && !originalFillForecastStartCandidatesForForecastApi) {
      originalFillForecastStartCandidatesForForecastApi = fillForecastStartCandidates;
      fillForecastStartCandidates = function () {
        return originalFillForecastStartCandidatesForForecastApi();
      };
    }

    if (typeof runForecast === "function" && !originalRunForecastForForecastApi) {
      originalRunForecastForForecastApi = runForecast;
      runForecast = async function () {
        try {
          const auto = !!document.getElementById("forecastTecAutoFetch")?.checked;
          const src = document.getElementById("tecSourceSelect")?.value || "noaa";
          if (src === "noaa" && auto) {
            await loadForecastTecFromSelectedApi(false);
          }
          return originalRunForecastForForecastApi();
        } catch (e) {
          console.error(e);
          setForecastTecApiStatus("Forecast TEC API fetch / forecast failed: " + e.message);
          if (typeof logInfo === "function") logInfo("Forecast calculation failed: " + e.message);
        }
      };
    }
  }

  function bootAddon() {
    installOverrides();
    installForecastTecApiOverrides();
    addModeOptions();
    ensureGnssUi();
    ensureForecastTecApiUi();
    ensureKpAiUi();
    loadKpAiData(false);
    loadTecArchiveIndex(false).then(() => {
      populateForecastTecArchiveEndSelect();
    }).catch(() => {
      const info = document.getElementById("archiveIndexInfo");
      if (info) info.textContent = "TEC archive index not created. Run GitHub Actions to generate it.";
      populateForecastTecArchiveEndSelect();
    });
  }


  function nearestGridCellForPointSeries(lat, lon) {
    if (!gGrid || !gGrid.latArr || !gGrid.lonArr) return null;
    let bestI = 0, bestJ = 0, bestD = Infinity;
    for (let i = 0; i < gGrid.nLat; i++) {
      const dLat = Math.abs(Number(gGrid.latArr[i]) - lat);
      if (dLat > bestD) continue;
      for (let j = 0; j < gGrid.nLon; j++) {
        let dLon = Math.abs(Number(gGrid.lonArr[j]) - lon);
        dLon = Math.min(dLon, 360 - dLon);
        const d = dLat + dLon * 0.4;
        if (d < bestD) { bestD = d; bestI = i; bestJ = j; }
      }
    }
    return { i: bestI, j: bestJ, lat: Number(gGrid.latArr[bestI]), lon: Number(gGrid.lonArr[bestJ]) };
  }

  function pointTecAtTimeForSeries(t, i, j) {
    const raw = interpolateGridAtTime(t);
    if (!raw) return NaN;

    let grid = raw;
    if (isee10DayBaseForecastActive) {
      grid = raw;
    } else {
      // NOAA BaseTEC and normal NOAA display both use the original
      // engine's source-aware Kp/grid correction in this IIFE.
      grid = applyKpAiCorrectionToGrid(raw, t);
    }

    const v = Number(grid?.[i]?.[j]);
    return isFinite(v) ? v : NaN;
  }

  function pointDopAtTimeForSeries(lat, lon, t) {
    if (!gnssLoaded || !gnssSatList.length) return null;
    const sats = propagatedGnssEcf(t);
    return dopAllAt(lat, lon, sats, getElevationMaskDeg());
  }

  function buildPointDopSeries(lat, lon, opts = {}) {
    const stepMin = Math.max(1, Number(opts.stepMin || 5));
    const metric = String(opts.metric || "pdop");
    if (!gGrid || !gForecastTimes.length) throw new Error("Generate a TEC / forecast heatmap first.");
    if (!gnssLoaded || !gnssSatList.length) throw new Error("Load GNSS TLE / Prepare DOP first.");

    const cell = nearestGridCellForPointSeries(Number(lat), Number(lon));
    if (!cell) throw new Error("Cannot find the grid cell for the selected point.");

    const start = gForecastTimes[0];
    const end = gForecastTimes[gForecastTimes.length - 1];
    if (!(start instanceof Date) || isNaN(start.getTime()) || !(end instanceof Date) || isNaN(end.getTime())) {
      throw new Error("No forecast timeline available.");
    }

    const cfg = (typeof getConfigFromUI === "function") ? getConfigFromUI() : { kL1: 0.162 };
    const kL1 = Number(cfg.kL1 || 0.162);
    const rows = [];
    const maxN = Math.min(2000, Math.floor((end.getTime() - start.getTime()) / (stepMin * 60000)) + 1);

    for (let n = 0; n < maxN; n++) {
      const t = new Date(start.getTime() + n * stepMin * 60000);
      if (t > end) break;
      const d = pointDopAtTimeForSeries(cell.lat, cell.lon, t) || {};
      const tec = pointTecAtTimeForSeries(t, cell.i, cell.j);
      const l1 = isFinite(tec) ? tec * kL1 : NaN;

      const row = {
        time: t.toISOString().replace(".000Z", "Z"),
        time_ms: t.getTime(),
        lat: cell.lat,
        lon: cell.lon,
        selected_lat: Number(lat),
        selected_lon: Number(lon),
        tec,
        l1,
        count: Number(d.count),
        gdop: Number(d.gdop),
        pdop: Number(d.pdop),
        hdop: Number(d.hdop),
        vdop: Number(d.vdop),
        tdop: Number(d.tdop),
      };
      row.gdoptec = isFinite(row.gdop) && isFinite(l1) ? row.gdop * l1 : NaN;
      row.pdoptec = isFinite(row.pdop) && isFinite(l1) ? row.pdop * l1 : NaN;
      row.hdoptec = isFinite(row.hdop) && isFinite(l1) ? row.hdop * l1 : NaN;
      row.vdoptec = isFinite(row.vdop) && isFinite(l1) ? row.vdop * l1 : NaN;
      row.tdoptec = isFinite(row.tdop) && isFinite(l1) ? row.tdop * l1 : NaN;
      row.value = Number(row[metric]);
      rows.push(row);
    }

    return {
      metric,
      step_min: stepMin,
      start_utc: start.toISOString().replace(".000Z", "Z"),
      end_utc: end.toISOString().replace(".000Z", "Z"),
      cell,
      rows,
      gnss_total: gnssSatList.length,
      gnss_active_selected: selectedActiveSats().length,
      elevation_mask_deg: getElevationMaskDeg(),
    };
  }

  function applyGnssPrnHealthMap(healthMap) {
    if (!healthMap || typeof healthMap !== "object") return { applied: 0, inactive: 0 };
    let applied = 0;
    let inactive = 0;
    for (const s of gnssSatList) {
      if (s.constellation !== "gps") continue;
      const prnRaw = (String(s.name || "").match(/PRN\s*([0-9]+)/i) || String(s.displayName || "").match(/PRN\s*([0-9]+)/i) || [])[1];
      if (!prnRaw) continue;
      const prn = String(Number(prnRaw)).padStart(2, "0");
      if (!(prn in healthMap)) continue;
      const ok = Number(healthMap[prn]) === 0;
      s.active = ok;
      s.health = Number(healthMap[prn]);
      applied++;
      if (!ok) inactive++;
    }
    selectionVersion++;
    dopFrameCache.clear();
    renderSatelliteSelection();
    updateGnssQuickStatus();
    if (typeof requestDraw === "function") requestDraw();
    return { applied, inactive };
  }



  async function debugGnssLoadTest() {
    const selected = selectedConstellationsFromUi();
    const out = {
      selected,
      satellite_js_loaded_before: !!window.satellite,
      satellite_js_loaded_after: false,
      sources: [],
      current_loaded_count: gnssSatList.length,
    };
    try {
      await loadScriptOnce(SATELLITE_JS_URL);
      out.satellite_js_loaded_after = !!window.satellite;
    } catch (e) {
      out.satellite_js_error = e.message;
    }

    for (const key of selected) {
      const src = GNSS_SOURCES[key];
      const row = { key, label: src?.label || key, local: null, live: null, parsed_records: 0 };
      for (const mode of ["local", "live"]) {
        const url = mode === "local" ? src?.url : src?.liveUrl;
        if (!url) continue;
        try {
          const res = await fetch(url, { cache: "no-store" });
          const text = res.ok ? await res.text() : "";
          const records = res.ok ? parseTleText(text) : [];
          row[mode] = {
            url,
            ok: res.ok,
            status: res.status,
            bytes: text.length,
            records: records.length,
            first_line: text.split(/\r?\n/).find(Boolean) || "",
          };
          if (!row.parsed_records && records.length) row.parsed_records = records.length;
        } catch (e) {
          row[mode] = { url, ok: false, error: e.message };
        }
      }
      out.sources.push(row);
    }
    out.current_loaded_count = gnssSatList.length;
    return out;
  }


  async function setupNoaaBaseTecDynamicV830() {
    if (!Array.isArray(gNoaaDayFrames) || gNoaaDayFrames.length < 2 ||
        !Array.isArray(gNoaaDayTimes) || gNoaaDayTimes.length < 2) {
      console.warn("v8.30 NOAA BaseTEC setup: NOAA base TEC frames not ready");
      return { ok:false, reason:"NOAA base TEC frames not ready" };
    }

    const forecastTimes = Array.isArray(gForecastTimes)
      ? gForecastTimes
          .map(t => t instanceof Date ? new Date(t.getTime()) : new Date(t))
          .filter(t => !isNaN(t.getTime()))
      : [];

    if (!forecastTimes.length) {
      return { ok:false, reason:"forecast timeline not ready" };
    }

    let baseKpReady = false;
    try {
      if (typeof window.swiftEnsureNoaaBaseKpStateV826 === "function") {
        baseKpReady = !!(await window.swiftEnsureNoaaBaseKpStateV826(false));
      }
    } catch (e) {
      console.warn("v8.30 Base Kp hydrate failed; KpF fallback remains available", e);
    }

    const tecTod = buildGenericNoaaTecTodFromFramesV48(
      gNoaaDayFrames,
      gNoaaDayTimes,
      30
    );
    if (!tecTod?.frames?.length) {
      return { ok:false, reason:"TEC time-of-day grid build failed" };
    }

    const firstMeta = tecTod.frames[0];
    const meta = {
      latArr: firstMeta.latArr,
      lonArr: firstMeta.lonArr,
      nLat: firstMeta.nLat,
      nLon: firstMeta.nLon,
    };

    const frames = [];
    for (const t of forecastTimes) {
      const step = Math.max(1, Number(tecTod.stepMinutes || 30));
      const mins = t.getUTCHours() * 60 + t.getUTCMinutes();
      const idx = Math.max(
        0,
        Math.min(
          tecTod.frames.length - 1,
          Math.round(mins / step) % tecTod.frames.length
        )
      );
      const input = tecTod.frames[idx];
      if (!input?.grid) continue;

      frames.push({
        time: new Date(t.getTime()),
        gridMeta: meta,
        grid: input.grid,
        sourceFile: "NOAA BaseTEC Dynamic Input",
      });
    }

    if (!frames.length) return { ok:false, reason:"dynamic frames empty" };

    window.swiftNoaaBaseTecForecastActiveV830 = true;
    setDisplayedFrames(frames, "NOAA BaseTEC Forecast");
    window.swiftNoaaBaseTecForecastActiveV830 = true;

    selectionVersion++;
    tecInterpCache.clear();
    tecSmoothCache.clear();
    dopFrameCache.clear();

    try {
      dynamicOnSliderChange();
      requestDraw();
      setTimeout(requestDraw, 30);
      setTimeout(requestDraw, 120);
    } catch (e) {
      console.warn("v8.30 redraw warning", e);
    }

    let baseDayUtc = "";
    try {
      baseDayUtc = window.swiftNoaaBaseKpStateV826?.()?.baseDayUtc || "";
    } catch {}

    return {
      ok:true,
      frames:frames.length,
      baseKpReady,
      baseDayUtc,
    };
  }

  function resetHeatmapCacheV830() {
    selectionVersion++;
    tecInterpCache.clear();
    tecSmoothCache.clear();
    dopFrameCache.clear();
    try { requestDraw(); } catch {}
  }

  window.swiftSetupNoaaBaseTecDynamicV830 = setupNoaaBaseTecDynamicV830;
  window.swiftResetHeatmapCacheV830 = resetHeatmapCacheV830;

  window.loadTecArchiveIndex = loadTecArchiveIndex;
  window.loadTecArchiveRange = loadTecArchiveRange;
  window.loadTecArchivePlusCurrentForecast = loadTecArchivePlusCurrentForecast;
  window.loadTecDataDriven3DayForecast = loadTecDataDriven3DayForecast;
  window.loadForecastTecFromSelectedApi = loadForecastTecFromSelectedApi;
  window.loadForecastTecFromNoaaDirectApi30m = loadForecastTecFromNoaaDirectApi30m;
  window.loadForecastTecFromArchiveDataApi30m = loadForecastTecFromArchiveDataApi30m;
  window.setForecastTecApiMode = setForecastTecApiMode;
  window.loadKpAiData = loadKpAiData;
  window.renderKpAiPanel = renderKpAiPanel;
  window.swiftGetKpAiPerformanceData = function (source) {
    return String(source || "noaa").toLowerCase() === "isee"
      ? iseeKpAiPerformance
      : kpAiPerformance;
  };
  window.playArchiveMovie = playArchiveMovie;
  window.stopArchiveMovie = stopArchiveMovie;

  window.loadGpsDopData = loadGpsDopData;
  window.loadGnssDopData = loadGnssDopData;
  window.setSatelliteSelected = setSatelliteSelected;
  window.setSatelliteActive = setSatelliteActive;
  window.setAllSatSelected = setAllSatSelected;
  window.setAllSatActive = setAllSatActive;
  window.renderSatelliteSelection = renderSatelliteSelection;
  window.markGnssSelectionChanged = markSelectionChanged;
  window.swiftDebugGnssLoadTest = debugGnssLoadTest;
  window.swiftBuildPointDopSeries = buildPointDopSeries;
  window.swiftApplyGnssPrnHealthMap = applyGnssPrnHealthMap;

  document.addEventListener("DOMContentLoaded", bootAddon);
})();



/* =========================================================
 * SWIFT-TEC v5.1 Clean Dashboard UI
 * Keeps the existing calculation engine, but replaces the busy sidebar
 * with a compact forecast + AI learning dashboard.
 * ========================================================= */
(function () {
  const AI_BASE = "data/ai/";
  const REGION_LABELS = (() => {
    const latBands = ["Southern latitudes", "Equatorial band", "Northern latitudes"];
    const lonBands = ["180W-120W", "120W-60W", "60W-0", "0-60E", "60E-120E", "120E-180E"];
    const out = [];
    let id = 1;
    for (const lat of latBands) {
      for (const lon of lonBands) out.push({ id: `R${String(id++).padStart(2, "0")}`, label: `${lat} / ${lon}` });
    }
    return out;
  })();

  let cleanAiPerf = null;
  let cleanAiCoeff = null;
  let cleanAiHistory = null;
  let cleanTecIndex = null;

  function ready(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }

  function q(id) { return document.getElementById(id); }
  function pct(v) {
    const n = Number(v);
    return Number.isFinite(n) ? `${(n * 100).toFixed(1)}%` : "--";
  }
  function num(v, d = 2) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(d) : "--";
  }
  function safeArray(x) { return Array.isArray(x) ? x : []; }

  async function fetchJsonSafe(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`${url} HTTP ${res.status}`);
    return await res.json();
  }

  function injectCleanStyle() {
    if (q("swiftCleanDashboardStyle")) return;
    const style = document.createElement("style");
    style.id = "swiftCleanDashboardStyle";
    style.textContent = `
      body.swift-clean-ui .sidebar { width: 460px; min-width: 430px; max-width: 520px; background: linear-gradient(180deg, #08111f 0%, #050816 55%, #03040b 100%); }
      body.swift-clean-ui .sidebar > .card.swift-legacy-hidden { display: none !important; }
      body.swift-clean-ui .main { gap: 10px; }
      body.swift-clean-ui .map-card { min-height: 66vh; }
      body.swift-clean-ui .slider-card { background: rgba(7, 12, 24, 0.96); border-color: #1f355a; }
      body.swift-clean-ui .output-card { display: none; }
      .swift-clean-card { background: rgba(7, 14, 28, 0.98); border: 1px solid #1f355a; border-radius: 14px; padding: 12px; margin-bottom: 10px; box-shadow: 0 12px 30px rgba(0,0,0,.28); }
      .swift-clean-hero { display:flex; justify-content:space-between; gap:10px; align-items:flex-start; }
      .swift-clean-title { font-size: 18px; font-weight: 800; letter-spacing:.04em; }
      .swift-clean-sub { font-size: 10px; color:#a9b8d2; line-height:1.4; margin-top:3px; }
      .swift-clean-pill { display:inline-flex; align-items:center; gap:5px; border:1px solid #2a4774; border-radius:999px; padding:2px 8px; font-size:10px; background:#08152a; color:#d8e7ff; white-space:nowrap; }
      .swift-dot { width:7px; height:7px; border-radius:999px; background:#64748b; display:inline-block; }
      .swift-dot.ok { background:#22c55e; box-shadow:0 0 8px rgba(34,197,94,.55); }
      .swift-dot.warn { background:#f59e0b; box-shadow:0 0 8px rgba(245,158,11,.55); }
      .swift-clean-stats { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:10px; }
      .swift-stat { border:1px solid #1f355a; border-radius:12px; background:#061020; padding:8px; min-height:58px; }
      .swift-stat-label { font-size:10px; color:#9fb0cc; }
      .swift-stat-value { margin-top:3px; font-size:18px; font-weight:800; color:#f8fafc; }
      .swift-stat-note { margin-top:2px; font-size:9px; color:#8090ad; }
      .swift-clean-tabs { display:grid; grid-template-columns:repeat(5, 1fr); gap:5px; margin:10px 0 8px; }
      .swift-clean-tab { border:1px solid #243a60; background:#08152a; color:#c7d6f0; padding:6px 3px; border-radius:10px; font-size:10px; cursor:pointer; }
      .swift-clean-tab.active { background:#1d4ed8; border-color:#60a5fa; color:white; font-weight:700; }
      .swift-clean-panel { display:none; }
      .swift-clean-panel.active { display:block; }
      .swift-clean-row { display:flex; gap:7px; align-items:center; flex-wrap:wrap; margin:6px 0; }
      .swift-clean-row > div { flex:1; min-width:120px; }
      .swift-clean-btn { border-radius:10px; border:1px solid #3b82f6; background:#1d4ed8; color:white; padding:7px 10px; font-size:11px; cursor:pointer; font-weight:650; }
      .swift-clean-btn.secondary { border-color:#334155; background:#0f172a; color:#d7e5ff; }
      .swift-clean-btn.ghost { border-color:#1f355a; background:transparent; color:#bcd0ee; }
      .swift-clean-btn.warn { border-color:#b45309; background:#92400e; }
      .swift-clean-select, .swift-clean-input { width:100%; background:#061020; border:1px solid #2a4774; color:#eaf2ff; border-radius:9px; padding:6px 8px; font-size:11px; }
      .swift-mini-label { font-size:10px; color:#9fb0cc; margin-bottom:3px; }
      .swift-clean-chart { width:100%; height:150px; border:1px solid #1f355a; background:#030712; border-radius:12px; display:block; }
      .swift-region-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; max-height:265px; overflow:auto; padding-right:2px; }
      .swift-region-tile { border:1px solid #1f355a; border-radius:10px; background:#061020; padding:7px; cursor:pointer; }
      .swift-region-tile.active { border-color:#60a5fa; background:#082451; }
      .swift-region-id { font-size:11px; font-weight:800; }
      .swift-region-label { font-size:9px; color:#9fb0cc; margin-top:2px; min-height:22px; }
      .swift-region-hit { font-size:14px; font-weight:800; margin-top:4px; }
      .swift-clean-table { width:100%; border-collapse:collapse; font-size:10px; }
      .swift-clean-table th, .swift-clean-table td { border:1px solid #1f355a; padding:4px 5px; }
      .swift-clean-table th { background:#0b1730; color:#bcd0ee; }
      .swift-clean-status { font-size:10px; color:#a9b8d2; min-height:16px; margin-top:4px; }
      .swift-advanced-open .sidebar > .card.swift-legacy-hidden { display:block !important; opacity:.72; }
      .swift-advanced-open #swiftCleanDashboard { position:sticky; top:0; z-index:30; }
    `;
    document.head.appendChild(style);
  }

  function setHiddenLegacy(hide) {
    const dash = q("swiftCleanDashboard");
    document.querySelectorAll(".sidebar > .card").forEach(card => {
      if (card === dash) return;
      card.classList.toggle("swift-legacy-hidden", hide);
    });
  }

  function setStatus(msg) {
    const el = q("cleanDashboardStatus");
    if (el) el.textContent = msg || "";
    if (typeof window.logInfo === "function") window.logInfo(msg || "");
  }

  function syncForecastSourceToLegacy() {
    const src = q("cleanForecastTecSource")?.value || "archive_data_30m";
    const legacy = q("forecastTecApiSourceSelect");
    if (legacy) legacy.value = src;
    if (typeof window.setForecastTecApiMode === "function") window.setForecastTecApiMode(src);
  }

  function syncAiControlsToLegacy() {
    const enabled = !!q("cleanAiEnabled")?.checked;
    const clip = Number(q("cleanAiClip")?.value || 20);
    const e = q("kpAiCorrectionEnabled");
    const c = q("kpAiCorrectionClip");
    if (e) e.checked = enabled;
    if (c && Number.isFinite(clip)) c.value = String(clip);
    try { window.markGnssSelectionChanged?.(); } catch {}
    try { window.requestDraw?.(); } catch {}
  }

  async function cleanLoadForecastTec() {
    syncForecastSourceToLegacy();
    setStatus("Loading forecast TEC…");
    await window.loadForecastTecFromSelectedApi?.(false);
    setStatus("Forecast TEC loaded. You can now run the forecast.");
  }

  async function cleanRunForecast() {
    syncForecastSourceToLegacy();
    syncAiControlsToLegacy();
    setStatus("Calculating TEC forecast…");
    const auto = q("forecastTecAutoFetch");
    if (auto) auto.checked = true;
    await window.runForecast?.();
    setStatus("Forecast complete. Explore the results using the map and timeline.");
  }

  async function cleanLoadAiData() {
    setStatus("Loading AI training results…");
    const results = await Promise.allSettled([
      fetchJsonSafe(AI_BASE + "kp_performance.json"),
      fetchJsonSafe(AI_BASE + "kp_coefficients.json"),
      fetchJsonSafe(AI_BASE + "kp_learning_history.json"),
      fetchJsonSafe("data/tec/index.json"),
    ]);
    cleanAiPerf = results[0].status === "fulfilled" ? results[0].value : null;
    cleanAiCoeff = results[1].status === "fulfilled" ? results[1].value : null;
    cleanAiHistory = results[2].status === "fulfilled" ? results[2].value : null;
    cleanTecIndex = results[3].status === "fulfilled" ? results[3].value : null;
    try { await window.loadKpAiData?.(false); } catch {}
    updateCleanStats();
    renderCleanLearning();
    setStatus(cleanAiPerf ? "AI training results loaded." : "No AI training results yet. Run Train Kp AI Corrector in Actions.");
  }

  function monthValue() {
    const v = Number(q("cleanAiMonth")?.value || (new Date()).getUTCMonth() + 1);
    return Number.isFinite(v) ? String(Math.max(1, Math.min(12, Math.round(v)))) : String((new Date()).getUTCMonth() + 1);
  }

  function regionRowsForMonth(month) {
    const metrics = cleanAiPerf?.metrics || {};
    return REGION_LABELS.map(r => {
      const m = metrics[r.id]?.[String(month)] || {};
      const coeff = cleanAiCoeff?.coefficients?.[r.id]?.[String(month)] || {};
      return { ...r, metrics: m, coeff };
    });
  }

  function summary() { return cleanAiPerf?.summary || {}; }

  function updateCleanStats() {
    const s = summary();
    const rawHit = Number(s.raw_hit_rate);
    const corrHit = Number(s.corrected_hit_rate);
    const rawRmse = Number(s.raw_rmse);
    const corrRmse = Number(s.corrected_rmse);
    const updated = cleanAiPerf?.updated_utc || cleanAiCoeff?.updated_utc || "--";
    const frames = safeArray(cleanTecIndex?.frames);

    const elHit = q("cleanStatHit");
    if (elHit) elHit.textContent = `${pct(rawHit)} → ${pct(corrHit)}`;
    const elRmse = q("cleanStatRmse");
    if (elRmse) elRmse.textContent = `${num(rawRmse)} → ${num(corrRmse)}`;
    const elData = q("cleanStatData");
    if (elData) elData.textContent = frames.length ? `${frames.length} frames` : "--";
    const elGroups = q("cleanStatGroups");
    if (elGroups) elGroups.textContent = `${s.updated_groups ?? 0} groups`;
    const elAi = q("cleanAiUpdated");
    if (elAi) elAi.textContent = String(updated).replace("T", " ").replace("Z", "Z");
    const dot = q("cleanAiDot");
    if (dot) dot.className = "swift-dot " + (cleanAiPerf ? "ok" : "warn");
    const dataNote = q("cleanStatDataNote");
    if (dataNote && frames.length) dataNote.textContent = `${frames[0].time_utc || "--"} 〜 ${frames[frames.length - 1].time_utc || "--"}`;
  }

  function canvasClear(ctx, w, h) {
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#030712";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(148,163,184,.18)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const y = (h - 28) * i / 4 + 10;
      ctx.beginPath(); ctx.moveTo(34, y); ctx.lineTo(w - 10, y); ctx.stroke();
    }
  }

  function drawLineChart(canvas, rows) {
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, Math.floor(rect.width * dpr));
    const h = Math.max(130, Math.floor(rect.height * dpr));
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d");
    canvasClear(ctx, w, h);
    ctx.font = `${11 * dpr}px system-ui`;
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("Hit rate trend", 12 * dpr, 16 * dpr);
    if (!rows.length) { ctx.fillText("No learning history yet", 12 * dpr, 45 * dpr); return; }
    const plot = { x0: 38 * dpr, y0: 22 * dpr, x1: w - 12 * dpr, y1: h - 22 * dpr };
    const maxY = 1;
    const minY = 0;
    const xAt = i => rows.length === 1 ? (plot.x0 + plot.x1) / 2 : plot.x0 + (plot.x1 - plot.x0) * i / (rows.length - 1);
    const yAt = v => plot.y1 - (plot.y1 - plot.y0) * ((v - minY) / (maxY - minY));
    function line(key, color) {
      ctx.strokeStyle = color; ctx.lineWidth = 2 * dpr; ctx.beginPath();
      rows.forEach((r, i) => { const x = xAt(i), y = yAt(Number(r[key]) || 0); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
      ctx.stroke();
      ctx.fillStyle = color;
      rows.forEach((r, i) => { const x = xAt(i), y = yAt(Number(r[key]) || 0); ctx.beginPath(); ctx.arc(x, y, 2.3 * dpr, 0, Math.PI * 2); ctx.fill(); });
    }
    line("raw_hit_rate", "#64748b");
    line("corrected_hit_rate", "#60a5fa");
    ctx.fillStyle = "#64748b"; ctx.fillText("raw", plot.x0, h - 6 * dpr);
    ctx.fillStyle = "#60a5fa"; ctx.fillText("AI corrected", plot.x0 + 44 * dpr, h - 6 * dpr);
    ctx.fillStyle = "#94a3b8"; ctx.fillText("100%", 4 * dpr, plot.y0 + 3 * dpr); ctx.fillText("0%", 12 * dpr, plot.y1);
  }

  function drawRegionBars(canvas, rows) {
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, Math.floor(rect.width * dpr));
    const h = Math.max(150, Math.floor(rect.height * dpr));
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d");
    canvasClear(ctx, w, h);
    ctx.font = `${10 * dpr}px system-ui`;
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("18 regions hit rate", 12 * dpr, 16 * dpr);
    const plot = { x0: 44 * dpr, y0: 25 * dpr, x1: w - 10 * dpr, y1: h - 12 * dpr };
    const n = rows.length || 18;
    const gap = 2 * dpr;
    const barH = Math.max(3 * dpr, (plot.y1 - plot.y0 - gap * (n - 1)) / n);
    rows.forEach((r, i) => {
      const y = plot.y0 + i * (barH + gap);
      const raw = Number(r.metrics.raw_hit_rate || 0);
      const corr = Number(r.metrics.corrected_hit_rate || 0);
      ctx.fillStyle = "#94a3b8"; ctx.fillText(r.id, 10 * dpr, y + barH * .75);
      ctx.fillStyle = "rgba(100,116,139,.45)"; ctx.fillRect(plot.x0, y, (plot.x1 - plot.x0) * raw, barH);
      ctx.fillStyle = "#3b82f6"; ctx.fillRect(plot.x0, y + barH * .45, (plot.x1 - plot.x0) * corr, barH * .55);
    });
  }

  function renderRegionGrid(rows) {
    const box = q("cleanRegionGrid");
    if (!box) return;
    box.innerHTML = rows.map(r => {
      const hit = Number(r.metrics.corrected_hit_rate || 0);
      const raw = Number(r.metrics.raw_hit_rate || 0);
      const rmse = Number(r.metrics.corrected_rmse);
      const good = hit >= 0.75 ? "ok" : (hit >= 0.55 ? "warn" : "");
      return `<div class="swift-region-tile" data-region="${r.id}" onclick="window.swiftCleanSelectRegion('${r.id}')">
        <div style="display:flex;justify-content:space-between;align-items:center;"><span class="swift-region-id">${r.id}</span><span class="swift-dot ${good}"></span></div>
        <div class="swift-region-label">${r.label}</div>
        <div class="swift-region-hit">${pct(hit)}</div>
        <div class="swift-stat-note">raw ${pct(raw)} / RMSE ${num(rmse)}</div>
      </div>`;
    }).join("");
  }

  function renderRegionDetail(regionId, month) {
    const box = q("cleanRegionDetail");
    if (!box) return;
    const row = regionRowsForMonth(month).find(r => r.id === regionId) || regionRowsForMonth(month)[0];
    if (!row) { box.innerHTML = ""; return; }
    document.querySelectorAll(".swift-region-tile").forEach(x => x.classList.toggle("active", x.dataset.region === row.id));
    const m = row.metrics || {}, k = row.coeff || {};
    box.innerHTML = `<table class="swift-clean-table">
      <tbody>
        <tr><th>Region</th><td>${row.id} / ${row.label}</td></tr>
        <tr><th>Hit</th><td>${pct(m.raw_hit_rate)} → <b>${pct(m.corrected_hit_rate)}</b></td></tr>
        <tr><th>RMSE</th><td>${num(m.raw_rmse)} → <b>${num(m.corrected_rmse)}</b></td></tr>
        <tr><th>Bias</th><td>${num(m.raw_bias)} → <b>${num(m.corrected_bias)}</b></td></tr>
        <tr><th>N</th><td>${m.sample_count || 0}</td></tr>
        <tr><th>k0/k1/k2/k3</th><td class="mono">${num(k.k0,3)} / ${num(k.k1,3)} / ${num(k.k2,3)} / ${num(k.k3,3)}</td></tr>
      </tbody>
    </table>`;
  }

  function renderCleanLearning() {
    const month = monthValue();
    const rows = regionRowsForMonth(month);
    const histRows = safeArray(cleanAiHistory?.runs).slice(-30);
    drawLineChart(q("cleanTrendChart"), histRows);
    drawRegionBars(q("cleanRegionBarChart"), rows);
    renderRegionGrid(rows);
    renderRegionDetail(window.swiftCleanSelectedRegion || "R01", month);
    const updated = q("cleanLearningUpdated");
    if (updated) updated.textContent = cleanAiPerf?.updated_utc ? `updated: ${cleanAiPerf.updated_utc}` : "No AI training data";
  }

  window.swiftCleanSelectRegion = function (rid) {
    window.swiftCleanSelectedRegion = rid;
    renderRegionDetail(rid, monthValue());
  };

  function setTab(name) {
    document.querySelectorAll(".swift-clean-tab").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".swift-clean-panel").forEach(p => p.classList.toggle("active", p.dataset.panel === name));
  }

  function installCleanDashboard() {
    if (q("swiftCleanDashboard")) return;
    injectCleanStyle();
    document.body.classList.add("swift-clean-ui");
    setHiddenLegacy(true);

    const sidebar = document.querySelector(".sidebar");
    if (!sidebar) return;
    const dash = document.createElement("div");
    dash.className = "swift-clean-card";
    dash.id = "swiftCleanDashboard";
    dash.innerHTML = `
      <div class="swift-clean-hero">
        <div>
          <div class="swift-clean-title">SWIFT-TEC AI Forecast</div>
          <div class="swift-clean-sub">NOAA 30-minute TEC / GNSS DOP / Kp Cubic AI Corrector</div>
        </div>
        <span class="swift-clean-pill"><span id="cleanAiDot" class="swift-dot warn"></span><span id="cleanAiUpdated">AI not loaded</span></span>
      </div>
      <div class="swift-clean-stats">
        <div class="swift-stat"><div class="swift-stat-label">Hit rate</div><div id="cleanStatHit" class="swift-stat-value">--</div><div class="swift-stat-note">raw → AI-corrected</div></div>
        <div class="swift-stat"><div class="swift-stat-label">RMSE</div><div id="cleanStatRmse" class="swift-stat-value">--</div><div class="swift-stat-note">raw → AI-corrected</div></div>
        <div class="swift-stat"><div class="swift-stat-label">TEC data</div><div id="cleanStatData" class="swift-stat-value">--</div><div id="cleanStatDataNote" class="swift-stat-note">NOAA archive</div></div>
        <div class="swift-stat"><div class="swift-stat-label">Training update</div><div id="cleanStatGroups" class="swift-stat-value">--</div><div class="swift-stat-note">18 regions by month</div></div>
      </div>
      <div class="swift-clean-tabs">
        <button class="swift-clean-tab active" data-tab="forecast">Forecast</button>
        <button class="swift-clean-tab" data-tab="learning">Hit rate</button>
        <button class="swift-clean-tab" data-tab="region">18 regions</button>
        <button class="swift-clean-tab" data-tab="gnss">GNSS</button>
        <button class="swift-clean-tab" data-tab="advanced">Settings</button>
      </div>
      <div class="swift-clean-panel active" data-panel="forecast">
        <div class="swift-clean-row">
          <div><div class="swift-mini-label">Forecast TEC source</div><select id="cleanForecastTecSource" class="swift-clean-select"><option value="archive_data_30m">Archived data/tec</option><option value="noaa_direct_30m">direct NOAA API</option></select></div>
          <div><div class="swift-mini-label">AI correction</div><label class="swift-clean-pill" style="width:100%;justify-content:center;"><input id="cleanAiEnabled" type="checkbox"> Kp AI ON</label></div>
        </div>
        <div class="swift-clean-row">
          <div><div class="swift-mini-label">Correction limit [TECU]</div><input id="cleanAiClip" class="swift-clean-input" type="number" value="20" min="1" max="60" step="1"></div>
          <div><div class="swift-mini-label">Display mode</div><select id="cleanMapMode" class="swift-clean-select"><option value="tec">TEC</option><option value="gps">GPS L1 error</option><option value="pdoptec">PDOP×TEC</option><option value="hdoptec">HDOP×TEC</option><option value="satcount">Visible satellites</option></select></div>
        </div>
        <div class="swift-clean-row">
          <button class="swift-clean-btn" id="cleanRunForecastBtn">Run forecast</button>
          <button class="swift-clean-btn secondary" id="cleanLoadForecastTecBtn">Fetch TEC input</button>
          <button class="swift-clean-btn secondary" onclick="loadTecArchiveRange()">Show historical TEC</button>
        </div>
        <div class="swift-clean-row">
          <button class="swift-clean-btn ghost" onclick="loadTecDataDriven3DayForecast()">Data-based 3-day forecast</button>
          <button class="swift-clean-btn ghost" onclick="loadTecArchivePlusCurrentForecast()">Combine history + forecast</button>
          <button class="swift-clean-btn ghost" onclick="playArchiveMovie()">▶ Play</button>
          <button class="swift-clean-btn ghost" onclick="stopArchiveMovie()">Stop</button>
        </div>
      </div>
      <div class="swift-clean-panel" data-panel="learning">
        <div class="swift-clean-row">
          <button class="swift-clean-btn" id="cleanReloadAiBtn">Load training results</button>
          <div><div class="swift-mini-label">Month</div><select id="cleanAiMonth" class="swift-clean-select">${Array.from({length:12},(_,i)=>`<option value="${i+1}" ${(i+1)===(new Date()).getUTCMonth()+1?"selected":""}>${["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][i]}</option>`).join("")}</select></div>
        </div>
        <div class="swift-clean-status" id="cleanLearningUpdated">AI training data not loaded</div>
        <canvas id="cleanTrendChart" class="swift-clean-chart"></canvas>
        <div style="height:8px"></div>
        <canvas id="cleanRegionBarChart" class="swift-clean-chart"></canvas>
      </div>
      <div class="swift-clean-panel" data-panel="region">
        <div class="swift-clean-row"><button class="swift-clean-btn secondary" onclick="window.swiftCleanRefreshLearning()">Refresh</button><span class="swift-clean-status">Click a region to view coefficients and accuracy</span></div>
        <div id="cleanRegionGrid" class="swift-region-grid"></div>
        <div style="height:8px"></div>
        <div id="cleanRegionDetail"></div>
      </div>
      <div class="swift-clean-panel" data-panel="gnss">
        <div class="swift-clean-row">
          <button class="swift-clean-btn" onclick="loadGnssDopData()">Load GNSS TLE</button>
          <button class="swift-clean-btn secondary" onclick="setAllSatSelected(true)">Select all satellites</button>
          <button class="swift-clean-btn secondary" onclick="setAllSatSelected(false)">Deselect all</button>
        </div>
        <div class="swift-clean-row">
          <button class="swift-clean-btn ghost" onclick="setAllSatActive(true)">All active</button>
          <button class="swift-clean-btn ghost" onclick="setAllSatActive(false)">All inactive</button>
        </div>
        <div class="swift-clean-status" id="cleanGnssNote">Open the legacy UI from Settings to toggle individual satellites.</div>
      </div>
      <div class="swift-clean-panel" data-panel="advanced">
        <div class="swift-clean-row">
          <button class="swift-clean-btn secondary" id="cleanToggleLegacyBtn">Show legacy UI / advanced settings</button>
          <button class="swift-clean-btn ghost" onclick="loadTecArchiveIndex(true)">indexReload</button>
        </div>
        <div class="swift-clean-status">Open the legacy UI to adjust coefficients, manual Kp and color settings.</div>
      </div>
      <div id="cleanDashboardStatus" class="swift-clean-status">Ready</div>
    `;
    sidebar.insertBefore(dash, sidebar.firstChild);

    dash.querySelectorAll(".swift-clean-tab").forEach(btn => btn.addEventListener("click", () => setTab(btn.dataset.tab)));
    q("cleanLoadForecastTecBtn")?.addEventListener("click", () => cleanLoadForecastTec().catch(e => setStatus("TEC input fetch failed: " + e.message)));
    q("cleanRunForecastBtn")?.addEventListener("click", () => cleanRunForecast().catch(e => setStatus("Forecast failed: " + e.message)));
    q("cleanReloadAiBtn")?.addEventListener("click", () => cleanLoadAiData().catch(e => setStatus("AI loading failed: " + e.message)));
    q("cleanAiMonth")?.addEventListener("change", renderCleanLearning);
    q("cleanAiEnabled")?.addEventListener("change", syncAiControlsToLegacy);
    q("cleanAiClip")?.addEventListener("change", syncAiControlsToLegacy);
    q("cleanMapMode")?.addEventListener("change", () => {
      const sel = q("mapModeSelect");
      if (sel) { sel.value = q("cleanMapMode").value; window.changeMapMode?.(); }
    });
    q("cleanToggleLegacyBtn")?.addEventListener("click", () => {
      const open = !document.body.classList.contains("swift-advanced-open");
      document.body.classList.toggle("swift-advanced-open", open);
      setHiddenLegacy(!open);
      q("cleanToggleLegacyBtn").textContent = open ? "Hide legacy UI / advanced settings" : "Show legacy UI / advanced settings";
    });

    window.swiftCleanRefreshLearning = () => { updateCleanStats(); renderCleanLearning(); };
    cleanLoadAiData().catch(() => { updateCleanStats(); renderCleanLearning(); });
  }

  ready(() => {
    // bootAddonが既存カードを作った後に被せる。
    setTimeout(installCleanDashboard, 150);
    setTimeout(installCleanDashboard, 800);
  });
})();


/* =========================================================
 * SWIFT-TEC v5.3 Accuracy First Grid Dashboard UI
 * Main focus: hit-rate trend for the past two years.
 * Left input area is minimized; legacy controls can be opened only when needed.
 * ========================================================= */
(function () {
  const AI_BASE = "data/ai/";
  const TWO_YEARS_DAYS = 730;

  const REGION_LABELS_V52 = (() => {
    const latBands = [
      { key: "S", label: "Southern latitudes" },
      { key: "E", label: "Equatorial band" },
      { key: "N", label: "Northern latitudes" },
    ];
    const lonBands = ["180W-120W", "120W-60W", "60W-0", "0-60E", "60E-120E", "120E-180E"];
    const out = [];
    let id = 1;
    for (const lat of latBands) {
      for (const lon of lonBands) out.push({ id: `R${String(id++).padStart(2, "0")}`, label: `${lat.label} / ${lon}` });
    }
    return out;
  })();

  let perfV52 = null;
  let coeffV52 = null;
  let histV52 = null;
  let tecIndexV52 = null;
  let selectedRegionV52 = "R01";
  let lastMetricsSourceV52 = null;

  function readyV52(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }

  function q52(id) { return document.getElementById(id); }
  function arr52(x) { return Array.isArray(x) ? x : []; }
  function n52(v) { const x = Number(v); return Number.isFinite(x) ? x : NaN; }
  function clamp52(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function pct52(v, digits = 1) {
    const x = n52(v);
    return Number.isFinite(x) ? `${(x * 100).toFixed(digits)}%` : "--";
  }
  function num52(v, d = 2) {
    const x = n52(v);
    return Number.isFinite(x) ? x.toFixed(d) : "--";
  }
  function dateShort52(s) {
    const d = new Date(s);
    if (isNaN(d.getTime())) return "--";
    return `${String(d.getUTCMonth() + 1).padStart(2, "0")}/${String(d.getUTCDate()).padStart(2, "0")}`;
  }
  function isoDate52(s) {
    const d = new Date(s);
    if (isNaN(d.getTime())) return "--";
    return d.toISOString().slice(0, 10);
  }

  async function fetchJson52(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`${url} HTTP ${res.status}`);
    return await res.json();
  }

  function installStyle52() {
    if (q52("swiftAccuracyStyleV52")) return;
    const st = document.createElement("style");
    st.id = "swiftAccuracyStyleV52";
    st.textContent = `
      body.swift-accuracy-ui {
        background: #050816;
      }
      body.swift-accuracy-ui .page {
        display: grid;
        grid-template-columns: 330px minmax(0, 1fr);
        height: 100vh;
      }
      body.swift-accuracy-ui .sidebar {
        width: auto !important;
        min-width: 0 !important;
        max-width: none !important;
        padding: 10px;
        background: linear-gradient(180deg, #07111f 0%, #050816 55%, #03040b 100%);
        border-right: 1px solid #1e3154;
      }
      body.swift-accuracy-ui .sidebar > .card {
        display: none !important;
      }
      body.swift-accuracy-ui.swift-advanced-open .sidebar > .card {
        display: block !important;
        opacity: .78;
      }
      body.swift-accuracy-ui .sidebar #swiftAccuracySide {
        display: block !important;
      }
      body.swift-accuracy-ui .main {
        min-width: 0;
        gap: 10px;
        padding: 10px;
      }
      body.swift-accuracy-ui .slider-card {
        background: rgba(7, 12, 24, 0.96);
        border-color: #1f355a;
        order: 2;
      }
      body.swift-accuracy-ui .map-card {
        order: 3;
        min-height: 52vh;
      }
      body.swift-accuracy-ui .output-card {
        display: none !important;
      }
      #swiftAccuracyMain {
        order: 1;
      }
      .swift-v52-card {
        background: rgba(7, 14, 28, 0.98);
        border: 1px solid #1f355a;
        border-radius: 16px;
        padding: 12px;
        box-shadow: 0 14px 34px rgba(0,0,0,.30);
      }
      .swift-v52-title {
        font-size: 18px;
        font-weight: 850;
        letter-spacing: .04em;
      }
      .swift-v52-sub {
        font-size: 10px;
        color: #9fb0cc;
        line-height: 1.45;
        margin-top: 3px;
      }
      .swift-v52-status {
        min-height: 18px;
        color: #a9b8d2;
        font-size: 10px;
        margin-top: 6px;
      }
      .swift-v52-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        border: 1px solid #2a4774;
        border-radius: 999px;
        padding: 3px 8px;
        font-size: 10px;
        background: #08152a;
        color: #d8e7ff;
        white-space: nowrap;
      }
      .swift-v52-dot {
        width: 7px; height: 7px;
        border-radius: 999px;
        background: #64748b;
        display: inline-block;
      }
      .swift-v52-dot.ok { background:#22c55e; box-shadow:0 0 8px rgba(34,197,94,.55); }
      .swift-v52-dot.warn { background:#f59e0b; box-shadow:0 0 8px rgba(245,158,11,.55); }
      .swift-v52-controls {
        display: grid;
        gap: 8px;
        margin-top: 10px;
      }
      .swift-v52-label {
        font-size: 10px;
        color: #9fb0cc;
        margin-bottom: 3px;
      }
      .swift-v52-select,
      .swift-v52-input {
        width: 100%;
        background: #061020;
        border: 1px solid #2a4774;
        color: #eaf2ff;
        border-radius: 10px;
        padding: 7px 8px;
        font-size: 11px;
      }
      .swift-v52-row {
        display: flex;
        gap: 7px;
        align-items: center;
        flex-wrap: wrap;
      }
      .swift-v52-row > * { flex: 1; min-width: 0; }
      .swift-v52-btn {
        border-radius: 11px;
        border: 1px solid #3b82f6;
        background: #1d4ed8;
        color: #fff;
        padding: 8px 10px;
        font-size: 11px;
        cursor: pointer;
        font-weight: 700;
      }
      .swift-v52-btn.secondary {
        border-color:#334155;
        background:#0f172a;
        color:#d7e5ff;
      }
      .swift-v52-btn.ghost {
        border-color:#1f355a;
        background:transparent;
        color:#bcd0ee;
      }
      .swift-v52-mini-stats {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 7px;
        margin-top: 10px;
      }
      .swift-v52-mini {
        border:1px solid #1f355a;
        border-radius: 12px;
        background:#061020;
        padding:8px;
        min-height:58px;
      }
      .swift-v52-mini-label { color:#9fb0cc; font-size:9px; }
      .swift-v52-mini-value { color:#f8fafc; font-weight:850; font-size:17px; margin-top:4px; }
      .swift-v52-mini-note { color:#7788a6; font-size:9px; margin-top:2px; }
      .swift-v52-grid-main {
        display: grid;
        grid-template-columns: minmax(0, 1.45fr) minmax(280px, .85fr);
        gap: 10px;
      }
      .swift-v52-chart-head {
        display:flex;
        justify-content:space-between;
        align-items:flex-start;
        gap:8px;
        margin-bottom:8px;
      }
      .swift-v52-head-actions {
        display:flex;
        gap:6px;
        flex-wrap:wrap;
        justify-content:flex-end;
      }
      .swift-v52-chip {
        border:1px solid #1f355a;
        background:#08152a;
        color:#bcd0ee;
        border-radius:999px;
        padding:5px 8px;
        font-size:10px;
        cursor:pointer;
      }
      .swift-v52-chip.active {
        border-color:#60a5fa;
        background:#1d4ed8;
        color:white;
        font-weight:800;
      }
      .swift-v52-canvas-big {
        width: 100%;
        height: 285px;
        border: 1px solid #1f355a;
        background:#030712;
        border-radius: 14px;
        display:block;
      }
      .swift-v52-canvas-small {
        width: 100%;
        height: 190px;
        border: 1px solid #1f355a;
        background:#030712;
        border-radius: 14px;
        display:block;
      }
      .swift-v52-region-list {
        display:grid;
        grid-template-columns: repeat(3, 1fr);
        gap:6px;
        max-height: 260px;
        overflow:auto;
        padding-right:2px;
      }
      .swift-v52-region {
        border:1px solid #1f355a;
        border-radius:10px;
        background:#061020;
        padding:7px;
        cursor:pointer;
      }
      .swift-v52-region.active {
        border-color:#60a5fa;
        background:#082451;
      }
      .swift-v52-region-id { font-weight:850; font-size:11px; }
      .swift-v52-region-label { color:#9fb0cc; font-size:8.5px; margin-top:2px; min-height:20px; }
      .swift-v52-region-hit { font-size:14px; font-weight:850; margin-top:4px; }
      .swift-v52-table {
        width:100%;
        border-collapse:collapse;
        font-size:10px;
        margin-top:8px;
      }
      .swift-v52-table th,.swift-v52-table td {
        border:1px solid #1f355a;
        padding:5px 6px;
      }
      .swift-v52-table th {
        background:#0b1730;
        color:#bcd0ee;
        text-align:left;
      }
      .swift-v52-kpi-row {
        display:grid;
        grid-template-columns: repeat(4, 1fr);
        gap:8px;
        margin-bottom:10px;
      }
      .swift-v52-kpi {
        border:1px solid #1f355a;
        border-radius:13px;
        background:#061020;
        padding:10px;
      }
      .swift-v52-kpi-label { color:#9fb0cc; font-size:10px; }
      .swift-v52-kpi-value { color:#f8fafc; font-size:22px; font-weight:900; margin-top:4px; }
      .swift-v52-kpi-note { color:#7788a6; font-size:9px; margin-top:2px; }
      @media (max-width: 980px) {
        body.swift-accuracy-ui .page { grid-template-columns: 1fr; height:auto; }
        body.swift-accuracy-ui .sidebar { border-right:0; border-bottom:1px solid #1e3154; }
        .swift-v52-grid-main { grid-template-columns: 1fr; }
        .swift-v52-kpi-row { grid-template-columns: 1fr 1fr; }
      }
    `;
    document.head.appendChild(st);
  }

  function setV52Status(msg) {
    const el = q52("swiftV52Status");
    if (el) el.textContent = msg || "";
    try { window.logInfo?.(msg || ""); } catch {}
  }

  function historyRowsV52(days = TWO_YEARS_DAYS) {
    const runs = arr52(histV52?.runs).slice().sort((a, b) => new Date(a.time_utc) - new Date(b.time_utc));
    const now = Date.now();
    const minT = now - days * 86400000;
    return runs.filter(r => {
      const t = new Date(r.time_utc).getTime();
      return Number.isFinite(t) && t >= minT;
    });
  }

  function summaryV52() {
    return perfV52?.summary || {};
  }

  function monthV52() {
    const m = Number(q52("swiftV52Month")?.value || (new Date()).getUTCMonth() + 1);
    return String(clamp52(Math.round(Number.isFinite(m) ? m : 1), 1, 12));
  }

  function regionRowsV52(month) {
    const metrics = perfV52?.metrics || {};
    const coeffs = coeffV52?.coefficients || {};
    return REGION_LABELS_V52.map(r => ({
      ...r,
      metrics: metrics[r.id]?.[String(month)] || {},
      coeff: coeffs[r.id]?.[String(month)] || {},
    }));
  }

  function metricsSourceV52() {
    const v = String(q52("swiftV52MetricsSource")?.value || "noaa").toLowerCase();
    return v === "isee" ? "isee" : "noaa";
  }

  async function setMetricsSourceV52(source) {
    const v = String(source || "noaa").toLowerCase() === "isee" ? "isee" : "noaa";
    const sel = q52("swiftV52MetricsSource");
    if (sel) sel.value = v;
    try { localStorage.setItem("swift_v52_metrics_source", v); } catch {}
    lastMetricsSourceV52 = v;
    await loadV52Data();
  }

  async function loadV52Data() {
    const metricsSource = metricsSourceV52();
    const isIsee = metricsSource === "isee";
    const base = isIsee ? "data/ai/isee_japan/" : AI_BASE;
    const tecIndexUrl = isIsee ? "data/isee_tec/index.json" : "data/tec/index.json";

    setV52Status(isIsee ? "Loading ISEE Japan AI training and observation validation results…" : "Loading NOAA / Global AI training and validation results…");
    const results = await Promise.allSettled([
      fetchJson52(base + "kp_performance.json"),
      fetchJson52(base + "kp_coefficients.json"),
      fetchJson52(base + "kp_learning_history.json"),
      fetchJson52(tecIndexUrl),
    ]);
    perfV52 = results[0].status === "fulfilled" ? results[0].value : null;
    coeffV52 = results[1].status === "fulfilled" ? results[1].value : null;
    histV52 = results[2].status === "fulfilled" ? results[2].value : null;
    tecIndexV52 = results[3].status === "fulfilled" ? results[3].value : null;

    const note = q52("swiftV52HistoryNote");
    if (note) {
      note.textContent = isIsee
        ? "ISEE Japan high-resolution VTEC training results. Validation below shows differences between time-of-day mean forecasts and observed ISEE by Kp."
        : "Training covers all grid cells. Hit rates are summarized across 18 regions for the past two years.";
    }

    try { await window.loadKpAiData?.(false); } catch {}
    renderV52All();
    try { await window.swiftLoadFailureAnalysis?.(true); } catch {}
    setV52Status(perfV52
      ? (isIsee ? "ISEE Japan AI training and observation validation results loaded." : "AI training results loaded.")
      : (isIsee ? "No ISEE Japan AI training results yet. Run the daily ISEE Action." : "No AI training results. Run Train Kp AI Corrector in Actions."));
  }

  function syncV52ForecastControls() {
    const source = q52("swiftV52TecSource")?.value || "archive_data_30m";
    const isIsee = source === "isee_japan_highres";

    // Source switches must never reuse the previous heatmap frame cache.
    // Use the scope-safe engine export.
    try { window.swiftResetHeatmapCacheV830?.(); } catch {}

    const legacyTecSource = q52("tecSourceSelect");
    if (legacyTecSource) legacyTecSource.value = isIsee ? "isee" : "noaa";

    const legacySource = q52("forecastTecApiSourceSelect");
    if (!isIsee && legacySource) legacySource.value = source;
    if (!isIsee) {
      try { window.setForecastTecApiMode?.(source); } catch {}
    }

    const iseeActions = q52("swiftV52IseeActions");
    const iseeNote = q52("swiftV52IseeNote");
    if (iseeActions) iseeActions.style.display = isIsee ? "flex" : "none";
    if (iseeNote) iseeNote.style.display = isIsee ? "block" : "none";

    const enabled = !!q52("swiftV52AiEnabled")?.checked;
    const legacyEnabled = q52("kpAiCorrectionEnabled");
    if (legacyEnabled) legacyEnabled.checked = enabled;

    const clip = q52("swiftV52AiClip")?.value || "20";
    const legacyClip = q52("kpAiCorrectionClip");
    if (legacyClip) legacyClip.value = clip;

    try { localStorage.setItem("swift_v52_tec_source", source); } catch {}

  }

  async function v52LoadTec() {
    syncV52ForecastControls();
    const source = q52("swiftV52TecSource")?.value || "archive_data_30m";
    if (source === "isee_japan_highres") {
      setV52Status("Fetching ISEE Japan High-Res VTEC [TECU]…");
      await window.swiftIseeLoadLatest?.(false);
      setV52Status("ISEE Japan High-Res VTEC [TECU] fetched.");
      return;
    }
    setV52Status("Fetching forecast TEC…");
    await window.loadForecastTecFromSelectedApi?.(false);
    setV52Status("Forecast TEC fetched.");
  }


  function noaaBaseTecInputGridAtV825(tecTod, t) {
    if (!tecTod?.frames?.length || !(t instanceof Date) || isNaN(t.getTime())) return null;
    const step = Math.max(1, Number(tecTod.stepMinutes || 30));
    const mins = t.getUTCHours() * 60 + t.getUTCMinutes();
    const idx = Math.max(0, Math.min(tecTod.frames.length - 1, Math.round(mins / step) % tecTod.frames.length));
    return tecTod.frames[idx] || null;
  }

  async function rebuildNoaaBaseTecForecastV825() {
    // v8.30: the actual setup lives in the original engine IIFE,
    // where all TEC/Kp/grid functions are in scope.
    if (typeof window.swiftSetupNoaaBaseTecDynamicV830 !== "function") {
      console.warn("v8.30 NOAA setup export is unavailable");
      return false;
    }

    const result = await window.swiftSetupNoaaBaseTecDynamicV830();
    if (!result?.ok) {
      console.warn("v8.30 NOAA dynamic setup skipped:", result?.reason || "unknown");
      return false;
    }

    const status = q52("swiftV52Status");
    if (status) {
      status.textContent =
        `NOAA dynamic BaseTEC forecast: ${result.frames} frames / ` +
        `BaseTEC=observed TEC−F(KpB), Forecast=BaseTEC+F(KpF)` +
        ` / KpB=${result.baseKpReady ? "Observed" : "KpF fallback"}` +
        (result.baseDayUtc ? `(${result.baseDayUtc})` : "") +
        ` / heatmap=recalculated every 30 minutes`;
    }

    return true;
  }

  async function v52RunForecast() {
    syncV52ForecastControls();
    const source = q52("swiftV52TecSource")?.value || "archive_data_30m";
    const auto = q52("forecastTecAutoFetch");

    if (source === "isee_japan_highres") {
      window.swiftNoaaBaseTecForecastActiveV830 = false;
      if (auto) auto.checked = false; // NOAA/data TECAutomatic fetchを止める
      const legacyTecSource = q52("tecSourceSelect");
      if (legacyTecSource) legacyTecSource.value = "isee";

      setV52Status("Calculating a 4-day forecast with ISEE time-of-day mean VTEC + forecast Kp + Japan grid-cell AI…");
      await (window.swiftIseeRunMeanForecast || window.swiftIseeRun10DayBaseForecast)?.();
      setV52Status("ISEE Japan time-of-day mean forecast complete. Showing high-resolution VTEC [TECU] for Japan.");
      return;
    } else {
      if (auto) auto.checked = true;
      try { window.swiftClearIsee10DayBaseForecastMode?.(); } catch {}
      setV52Status("Calculating TEC forecast with current AI settings…");
    }

    await window.runForecast?.();

    // v8.25: NOAA must use explicit BaseTEC model.
    // The legacy run above is retained only to prepare forecast times / Kp inputs.
    // Its TEC frames are replaced here by:
    //   BaseTEC = observed TEC - F(KpB)
    //   ForecastTEC = BaseTEC + F(KpF)
    const rebuilt = await rebuildNoaaBaseTecForecastV825();

    if (rebuilt) {
      setV52Status("NOAA dynamic BaseTEC forecast complete. The heatmap is recalculated for each 30-minute time step.");
    } else {
      setV52Status("NOAA forecast complete (BaseTEC reconstruction unavailable due to insufficient data).");
    }
  }

  function drawAxes52(ctx, w, h, plot, yLabel) {
    ctx.strokeStyle = "rgba(148,163,184,.26)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = plot.y1 - (plot.y1 - plot.y0) * i / 4;
      ctx.beginPath();
      ctx.moveTo(plot.x0, y);
      ctx.lineTo(plot.x1, y);
      ctx.stroke();
      ctx.fillStyle = "#73839e";
      ctx.font = `${10 * (window.devicePixelRatio || 1)}px system-ui`;
      const label = yLabel === "pct" ? `${i * 25}%` : "";
      if (label) ctx.fillText(label, 6 * (window.devicePixelRatio || 1), y + 3 * (window.devicePixelRatio || 1));
    }
  }

  function setupCanvas52(canvas, minH = 180) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(360, Math.floor(rect.width * dpr));
    const h = Math.max(minH, Math.floor(rect.height * dpr));
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#030712";
    ctx.fillRect(0, 0, w, h);
    return { ctx, w, h, dpr };
  }

  function drawHitTrendV52() {
    const canvas = q52("swiftV52HitTrend");
    if (!canvas) return;
    const { ctx, w, h, dpr } = setupCanvas52(canvas, 240);
    const span = Number(q52("swiftV52Span")?.value || TWO_YEARS_DAYS);
    const rows = historyRowsV52(span);
    const plot = { x0: 44 * dpr, y0: 26 * dpr, x1: w - 16 * dpr, y1: h - 34 * dpr };
    ctx.fillStyle = "#dbeafe";
    ctx.font = `${13 * dpr}px system-ui`;
    ctx.fillText(`Hit-rate trend (past ${span >= 730 ? "2 years" : span + " days"}）`, 14 * dpr, 17 * dpr);
    drawAxes52(ctx, w, h, plot, "pct");

    if (!rows.length) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = `${13 * dpr}px system-ui`;
      ctx.fillText("No training history yet. Run Train Kp AI Corrector.", plot.x0, (plot.y0 + plot.y1) / 2);
      return;
    }

    const xAt = i => rows.length === 1 ? (plot.x0 + plot.x1) / 2 : plot.x0 + (plot.x1 - plot.x0) * i / (rows.length - 1);
    const yAt = v => plot.y1 - (plot.y1 - plot.y0) * clamp52(Number(v) || 0, 0, 1);

    function line(key, color, width = 2.2) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width * dpr;
      ctx.beginPath();
      rows.forEach((r, i) => {
        const x = xAt(i), y = yAt(r[key]);
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = color;
      const step = Math.max(1, Math.floor(rows.length / 18));
      rows.forEach((r, i) => {
        if (i % step && i !== rows.length - 1) return;
        ctx.beginPath();
        ctx.arc(xAt(i), yAt(r[key]), 2.2 * dpr, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    line("raw_hit_rate", "#64748b", 1.8);
    line("corrected_hit_rate", "#60a5fa", 2.6);

    const latest = rows[rows.length - 1] || {};
    ctx.font = `${11 * dpr}px system-ui`;
    ctx.fillStyle = "#64748b";
    ctx.fillText(`raw ${pct52(latest.raw_hit_rate)}`, plot.x0, h - 13 * dpr);
    ctx.fillStyle = "#60a5fa";
    ctx.fillText(`AI-corrected ${pct52(latest.corrected_hit_rate)}`, plot.x0 + 85 * dpr, h - 13 * dpr);
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(`${isoDate52(rows[0].time_utc)} 〜 ${isoDate52(latest.time_utc)}`, plot.x1 - 155 * dpr, h - 13 * dpr);
  }

  function drawRmseTrendV52() {
    const canvas = q52("swiftV52RmseTrend");
    if (!canvas) return;
    const { ctx, w, h, dpr } = setupCanvas52(canvas, 155);
    const rows = historyRowsV52(Number(q52("swiftV52Span")?.value || TWO_YEARS_DAYS));
    const plot = { x0: 44 * dpr, y0: 24 * dpr, x1: w - 12 * dpr, y1: h - 26 * dpr };
    ctx.fillStyle = "#dbeafe";
    ctx.font = `${12 * dpr}px system-ui`;
    ctx.fillText("RMSE trend", 14 * dpr, 16 * dpr);
    if (!rows.length) {
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("No data", plot.x0, (plot.y0 + plot.y1) / 2);
      return;
    }
    const vals = rows.flatMap(r => [n52(r.raw_rmse), n52(r.corrected_rmse)]).filter(Number.isFinite);
    const maxV = Math.max(1, ...vals) * 1.08;
    for (let i = 0; i <= 4; i++) {
      const y = plot.y1 - (plot.y1 - plot.y0) * i / 4;
      ctx.strokeStyle = "rgba(148,163,184,.20)";
      ctx.beginPath(); ctx.moveTo(plot.x0, y); ctx.lineTo(plot.x1, y); ctx.stroke();
      ctx.fillStyle = "#73839e"; ctx.font = `${9 * dpr}px system-ui`;
      ctx.fillText((maxV * i / 4).toFixed(0), 10 * dpr, y + 3 * dpr);
    }
    const xAt = i => rows.length === 1 ? (plot.x0 + plot.x1) / 2 : plot.x0 + (plot.x1 - plot.x0) * i / (rows.length - 1);
    const yAt = v => plot.y1 - (plot.y1 - plot.y0) * (clamp52(n52(v), 0, maxV) / maxV);
    function line(key, color) {
      ctx.strokeStyle = color; ctx.lineWidth = 2 * dpr; ctx.beginPath();
      rows.forEach((r, i) => { const x = xAt(i), y = yAt(r[key]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
      ctx.stroke();
    }
    line("raw_rmse", "#64748b");
    line("corrected_rmse", "#38bdf8");
  }

  function drawRegionBarsV52() {
    const canvas = q52("swiftV52RegionBars");
    if (!canvas) return;
    const { ctx, w, h, dpr } = setupCanvas52(canvas, 160);
    const rows = regionRowsV52(monthV52());
    const plot = { x0: 42 * dpr, y0: 22 * dpr, x1: w - 12 * dpr, y1: h - 16 * dpr };
    ctx.fillStyle = "#dbeafe";
    ctx.font = `${12 * dpr}px system-ui`;
    ctx.fillText(`${monthV52()}: hit rate across 18 regions`, 12 * dpr, 15 * dpr);
    const gap = 2 * dpr;
    const barH = Math.max(3 * dpr, (plot.y1 - plot.y0 - gap * 17) / 18);
    rows.forEach((r, i) => {
      const y = plot.y0 + i * (barH + gap);
      const raw = clamp52(n52(r.metrics.raw_hit_rate) || 0, 0, 1);
      const corr = clamp52(n52(r.metrics.corrected_hit_rate) || 0, 0, 1);
      ctx.fillStyle = "#94a3b8";
      ctx.font = `${8.5 * dpr}px system-ui`;
      ctx.fillText(r.id, 8 * dpr, y + barH * .8);
      ctx.fillStyle = "rgba(100,116,139,.45)";
      ctx.fillRect(plot.x0, y, (plot.x1 - plot.x0) * raw, barH);
      ctx.fillStyle = "#60a5fa";
      ctx.fillRect(plot.x0, y + barH * .48, (plot.x1 - plot.x0) * corr, Math.max(2 * dpr, barH * .52));
    });
  }

  function renderRegionListV52() {
    const box = q52("swiftV52Regions");
    if (!box) return;
    const rows = regionRowsV52(monthV52());
    box.innerHTML = rows.map(r => {
      const hit = n52(r.metrics.corrected_hit_rate);
      const raw = n52(r.metrics.raw_hit_rate);
      const cls = hit >= .75 ? "ok" : (hit >= .55 ? "warn" : "");
      return `<div class="swift-v52-region ${selectedRegionV52 === r.id ? "active" : ""}" data-region="${r.id}" onclick="window.swiftV52SelectRegion('${r.id}')">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span class="swift-v52-region-id">${r.id}</span><span class="swift-v52-dot ${cls}"></span>
        </div>
        <div class="swift-v52-region-label">${r.label}</div>
        <div class="swift-v52-region-hit">${pct52(hit)}</div>
        <div class="swift-v52-mini-note">raw ${pct52(raw)}</div>
      </div>`;
    }).join("");
  }

  function renderRegionDetailV52() {
    const box = q52("swiftV52RegionDetail");
    if (!box) return;
    const r = regionRowsV52(monthV52()).find(x => x.id === selectedRegionV52) || regionRowsV52(monthV52())[0];
    if (!r) { box.innerHTML = ""; return; }
    const m = r.metrics || {}, k = r.coeff || {};
    box.innerHTML = `
      <table class="swift-v52-table">
        <tbody>
          <tr><th>Region</th><td>${r.id} / ${r.label}</td></tr>
          <tr><th>Hit</th><td>${pct52(m.raw_hit_rate)} → <b>${pct52(m.corrected_hit_rate)}</b></td></tr>
          <tr><th>RMSE</th><td>${num52(m.raw_rmse)} → <b>${num52(m.corrected_rmse)}</b></td></tr>
          <tr><th>Bias</th><td>${num52(m.raw_bias)} → <b>${num52(m.corrected_bias)}</b></td></tr>
          <tr><th>Samples</th><td>${m.sample_count || 0}</td></tr>
          <tr><th>k0/k1/k2/k3</th><td>${num52(k.k0,3)} / ${num52(k.k1,3)} / ${num52(k.k2,3)} / ${num52(k.k3,3)}</td></tr>
        </tbody>
      </table>`;
  }

  function renderKpisV52() {
    const s = summaryV52();
    const rows = historyRowsV52(TWO_YEARS_DAYS);
    const latest = rows[rows.length - 1] || s;
    const set = (id, v) => { const el = q52(id); if (el) el.textContent = v; };
    set("swiftV52KpiHit", `${pct52(latest.raw_hit_rate)} → ${pct52(latest.corrected_hit_rate)}`);
    set("swiftV52KpiRmse", `${num52(latest.raw_rmse)} → ${num52(latest.corrected_rmse)}`);
    set("swiftV52KpiSamples", String(latest.sample_count || s.sample_count || "--"));
    set("swiftV52KpiRuns", String(rows.length || "--"));
    const note = q52("swiftV52HistoryNote");
    if (note) note.textContent = rows.length
      ? `Training history: ${isoDate52(rows[0].time_utc)} 〜 ${isoDate52(rows[rows.length - 1].time_utc)} / up to 2 years / coefficients trained on all grid cells`
      : "No training history";
    const dot = q52("swiftV52AiDot");
    if (dot) dot.className = "swift-v52-dot " + (perfV52 ? "ok" : "warn");

    const frames = arr52(tecIndexV52?.frames);
    const dataEl = q52("swiftV52DataCount");
    if (dataEl) dataEl.textContent = frames.length ? `${frames.length} frames` : "--";
    const dataNote = q52("swiftV52DataNote");
    if (dataNote && frames.length) dataNote.textContent = `${frames[0].time_utc || "--"} 〜 ${frames[frames.length - 1].time_utc || "--"}`;
  }

  function renderRecentRunsV52() {
    const box = q52("swiftV52RecentRuns");
    if (!box) return;
    const rows = historyRowsV52(TWO_YEARS_DAYS).slice(-8).reverse();
    if (!rows.length) {
      box.innerHTML = `<div class="swift-v52-sub">No training history yet.</div>`;
      return;
    }
    box.innerHTML = `<table class="swift-v52-table">
      <thead><tr><th>UTC</th><th>Hit raw→AI</th><th>RMSE raw→AI</th><th>N</th></tr></thead>
      <tbody>${rows.map(r => `<tr>
        <td>${isoDate52(r.time_utc)}</td>
        <td>${pct52(r.raw_hit_rate)} → <b>${pct52(r.corrected_hit_rate)}</b></td>
        <td>${num52(r.raw_rmse)} → <b>${num52(r.corrected_rmse)}</b></td>
        <td>${r.sample_count || 0}</td>
      </tr>`).join("")}</tbody>
    </table>`;
  }

  function renderV52All() {
    renderKpisV52();
    drawHitTrendV52();
    drawRmseTrendV52();
    drawRegionBarsV52();
    renderRegionListV52();
    renderRegionDetailV52();
    renderRecentRunsV52();
  }

  function buildSidebarV52() {
    const sidebar = document.querySelector(".sidebar");
    if (!sidebar) return;
    q52("swiftCleanDashboard")?.remove();
    q52("swiftAccuracySide")?.remove();

    const card = document.createElement("div");
    card.id = "swiftAccuracySide";
    card.className = "swift-v52-card";
    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">
        <div>
          <div class="swift-v52-title">SWIFT-TEC AI</div>
          <div class="swift-v52-sub">TEC forecasting with AI trained on every grid cell</div>
        </div>
        <span class="swift-v52-pill"><span id="swiftV52AiDot" class="swift-v52-dot warn"></span> AI</span>
      </div>

      <div class="swift-v52-mini-stats">
        <div class="swift-v52-mini">
          <div class="swift-v52-mini-label">Latest hit rate: raw → AI</div>
          <div class="swift-v52-mini-value" id="swiftV52KpiHit">--</div>
          <div class="swift-v52-mini-note">Within ±5 TECU</div>
        </div>
        <div class="swift-v52-mini">
          <div class="swift-v52-mini-label">Latest RMSE: raw → AI</div>
          <div class="swift-v52-mini-value" id="swiftV52KpiRmse">--</div>
          <div class="swift-v52-mini-note">Lower is better</div>
        </div>
        <div class="swift-v52-mini">
          <div class="swift-v52-mini-label">Training samples</div>
          <div class="swift-v52-mini-value" id="swiftV52KpiSamples">--</div>
          <div class="swift-v52-mini-note">Latest training run</div>
        </div>
        <div class="swift-v52-mini">
          <div class="swift-v52-mini-label">Training runs in 2 years</div>
          <div class="swift-v52-mini-value" id="swiftV52KpiRuns">--</div>
          <div class="swift-v52-mini-note">Up to 730 days</div>
        </div>
      </div>

      <div class="swift-v52-controls">
        <div>
          <div class="swift-v52-label">Forecast TEC</div>
          <select id="swiftV52TecSource" class="swift-v52-select" onchange="window.swiftV52SyncForecastControls()">
            <option value="archive_data_30m" selected>Archived data API</option>
            <option value="noaa_direct_30m">direct NOAA API</option>
            <option value="isee_japan_highres">🇯🇵 ISEE Japan High-Res VTEC</option>
          </select>
          <div id="swiftV52IseeActions" class="swift-v52-row" style="display:none;margin-top:6px;">
            <button class="swift-v52-btn secondary" onclick="window.swiftIseeLoadLatest?.(false)">Load ISEE</button>
            <button class="swift-v52-btn secondary" onclick="window.swiftIseeLoadLatest?.(true)">🇯🇵 Show Japan</button>
          </div>
          <div id="swiftV52IseeNote" class="swift-v52-sub" style="display:none;margin-top:4px;">
            Japan high-resolution VTEC [TECU] / 30-day archive / time-of-day mean + forecast Kp + Japan grid-cell AI
          </div>
        </div>
        <div class="swift-v52-row">
          <label class="swift-v52-pill" style="justify-content:center;cursor:pointer;">
            <input id="swiftV52AiEnabled" type="checkbox" onchange="window.swiftV52SyncForecastControls()" checked>
            Enable AI Kp correction
          </label>
          <div>
            <div class="swift-v52-label">Correction limit [TECU]</div>
            <input id="swiftV52AiClip" class="swift-v52-input" type="number" value="20" min="0" max="50" step="1" onchange="window.swiftV52SyncForecastControls()">
          </div>
        </div>
        <div class="swift-v52-row">
          <button class="swift-v52-btn secondary" onclick="window.swiftV52LoadData()">Load AI</button>
          <button class="swift-v52-btn secondary" onclick="window.swiftV52LoadTec()">Fetch TEC</button>
        </div>
        <button class="swift-v52-btn" onclick="window.swiftV52RunForecast()">Run forecast</button>
        <div class="swift-v52-row">
          <button class="swift-v52-btn secondary" onclick="window.playArchiveMovie?.()">▶ Play</button>
          <button class="swift-v52-btn secondary" onclick="window.stopArchiveMovie?.()">⏸ Stop</button>
        </div>
        <div class="swift-v52-row">
          <button class="swift-v52-btn ghost" onclick="window.loadGnssDopData?.()">Load GNSS</button>
          <button class="swift-v52-btn ghost" onclick="document.body.classList.toggle('swift-advanced-open')">Advanced settings</button>
        </div>
      </div>

      <div class="swift-v52-mini" style="margin-top:10px;">
        <div class="swift-v52-mini-label">TEC Archive</div>
        <div class="swift-v52-mini-value" id="swiftV52DataCount">--</div>
        <div class="swift-v52-mini-note" id="swiftV52DataNote">--</div>
      </div>
      <div class="swift-v52-status" id="swiftV52Status"></div>
    `;
    sidebar.insertBefore(card, sidebar.firstChild);
  }

  function buildMainV52() {
    const main = document.querySelector(".main");
    if (!main) return;
    q52("swiftAccuracyMain")?.remove();

    const panel = document.createElement("div");
    panel.id = "swiftAccuracyMain";
    panel.className = "swift-v52-card";
    panel.innerHTML = `
      <div class="swift-v52-chart-head">
        <div>
          <div class="swift-v52-title">Accuracy Monitor <span style="font-size:10px;color:#93c5fd;">NOAA / ISEE selector</span></div>
          <div class="swift-v52-sub" id="swiftV52HistoryNote">Training covers all grid cells. Hit rates are summarized across 18 regions for the past two years.</div>
        </div>
        <div class="swift-v52-head-actions">
          <span style="font-size:10px;color:#9fb0cc;align-self:center;">Validation source</span>
          <select id="swiftV52MetricsSource" class="swift-v52-select" style="width:130px;"
                  onchange="window.swiftV52SetMetricsSource(this.value)">
            <option value="noaa" selected>NOAA / Global</option>
            <option value="isee">ISEE Japan</option>
          </select>
          <select id="swiftV52Span" class="swift-v52-select" style="width:118px;" onchange="window.swiftV52RenderAll()">
            <option value="90">90 days</option>
            <option value="365">1 year</option>
            <option value="730" selected>2 years</option>
          </select>
          <select id="swiftV52Month" class="swift-v52-select" style="width:80px;" onchange="window.swiftV52RenderAll()">
            ${Array.from({ length: 12 }, (_, i) => `<option value="${i+1}" ${(i+1)===(new Date()).getUTCMonth()+1 ? "selected" : ""}>${["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][i]}</option>`).join("")}
          </select>
          <button class="swift-v52-btn secondary" style="padding:7px 10px;" onclick="window.swiftV52LoadData()">Refresh</button>
        </div>
      </div>

      <div class="swift-v52-kpi-row">
        <div class="swift-v52-kpi">
          <div class="swift-v52-kpi-label">Latest hit rate: raw → AI</div>
          <div class="swift-v52-kpi-value" id="swiftV52MainHit">--</div>
          <div class="swift-v52-kpi-note">Compare hit rate before and after AI correction</div>
        </div>
        <div class="swift-v52-kpi">
          <div class="swift-v52-kpi-label">Latest RMSE: raw → AI</div>
          <div class="swift-v52-kpi-value" id="swiftV52MainRmse">--</div>
          <div class="swift-v52-kpi-note">Lower is better</div>
        </div>
        <div class="swift-v52-kpi">
          <div class="swift-v52-kpi-label">Training runs in 2 years</div>
          <div class="swift-v52-kpi-value" id="swiftV52MainRuns">--</div>
          <div class="swift-v52-kpi-note">Up to 730 runs</div>
        </div>
        <div class="swift-v52-kpi">
          <div class="swift-v52-kpi-label">Latest sample count</div>
          <div class="swift-v52-kpi-value" id="swiftV52MainSamples">--</div>
          <div class="swift-v52-kpi-note">Data points used for training</div>
        </div>
      </div>

      <div class="swift-v52-grid-main">
        <div>
          <canvas id="swiftV52HitTrend" class="swift-v52-canvas-big"></canvas>
          <div style="margin-top:10px;">
            <canvas id="swiftV52RmseTrend" class="swift-v52-canvas-small"></canvas>
          </div>
        </div>
        <div>
          <canvas id="swiftV52RegionBars" class="swift-v52-canvas-small"></canvas>
          <div style="margin-top:10px;" class="swift-v52-region-list" id="swiftV52Regions"></div>
          <div id="swiftV52RegionDetail"></div>
        </div>
      </div>
      <div id="swiftV52RecentRuns" style="margin-top:10px;"></div>
    `;
    main.insertBefore(panel, main.firstChild);
  }

  function syncMainKpisV52() {
    const rows = historyRowsV52(TWO_YEARS_DAYS);
    const latest = rows[rows.length - 1] || summaryV52();
    const set = (id, val) => { const el = q52(id); if (el) el.textContent = val; };
    set("swiftV52MainHit", `${pct52(latest.raw_hit_rate)} → ${pct52(latest.corrected_hit_rate)}`);
    set("swiftV52MainRmse", `${num52(latest.raw_rmse)} → ${num52(latest.corrected_rmse)}`);
    set("swiftV52MainRuns", String(rows.length || "--"));
    set("swiftV52MainSamples", String(latest.sample_count || "--"));
  }

  const originalRenderV52All = renderV52All;
  renderV52All = function () {
    originalRenderV52All();
    syncMainKpisV52();
  };

  function bootV52() {
    document.body.classList.add("swift-accuracy-ui");
    document.body.classList.remove("swift-advanced-open");
    installStyle52();
    setTimeout(() => {
      q52("swiftCleanDashboard")?.remove();
      buildSidebarV52();
      buildMainV52();
      try {
        const savedSource = localStorage.getItem("swift_v52_tec_source");
        if (savedSource && q52("swiftV52TecSource")) q52("swiftV52TecSource").value = savedSource;

        const savedMetrics = localStorage.getItem("swift_v52_metrics_source");
        if (savedMetrics && q52("swiftV52MetricsSource")) {
          q52("swiftV52MetricsSource").value = savedMetrics === "isee" ? "isee" : "noaa";
        }
      } catch {}
      lastMetricsSourceV52 = metricsSourceV52();
      syncV52ForecastControls();
      loadV52Data().catch(e => {
        console.warn(e);
        renderV52All();
        setV52Status("AI training results unavailable. Run Train Kp AI Corrector.");
      });
      window.addEventListener("resize", () => {
        clearTimeout(window.__swiftV52ResizeTimer);
        window.__swiftV52ResizeTimer = setTimeout(renderV52All, 150);
      });
    }, 550);
  }

  window.swiftV52LoadData = loadV52Data;
  window.swiftV52SetMetricsSource = setMetricsSourceV52;
  window.swiftV52LoadTec = v52LoadTec;
  window.swiftV52RunForecast = v52RunForecast;
  window.swiftRebuildNoaaBaseTecForecastV825 = rebuildNoaaBaseTecForecastV825;
  window.swiftIsNoaaBaseTecForecastActiveV825 = () => !!window.swiftNoaaBaseTecForecastActiveV830;
  window.swiftV52SyncForecastControls = syncV52ForecastControls;
  window.swiftV52RenderAll = renderV52All;
  window.swiftV52SelectRegion = function (rid) {
    selectedRegionV52 = rid;
    renderRegionListV52();
    renderRegionDetailV52();
  };

  readyV52(bootV52);
})();


/* =========================================================
 * SWIFT-TEC v5.4 heatmap visibility fix
 * Keep the accuracy dashboard as the main view, but reserve stable
 * vertical space for the Leaflet heatmap and force a resize redraw.
 * ========================================================= */
(function () {
  function readyV54(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }

  function injectHeatmapFixStyleV54() {
    if (document.getElementById("swiftHeatmapFixStyleV54")) return;
    const style = document.createElement("style");
    style.id = "swiftHeatmapFixStyleV54";
    style.textContent = `
      body.swift-accuracy-ui .page {
        height: 100vh;
        overflow: hidden;
      }

      body.swift-accuracy-ui .main {
        height: 100vh;
        min-height: 0;
        overflow: hidden;
        display: flex;
        flex-direction: column;
      }

      body.swift-accuracy-ui #swiftAccuracyMain {
        order: 1;
        flex: 0 0 40vh;
        max-height: 40vh;
        min-height: 285px;
        overflow: auto;
      }

      body.swift-accuracy-ui .slider-card {
        order: 2;
        flex: 0 0 auto;
      }

      body.swift-accuracy-ui .map-card {
        order: 3;
        flex: 1 1 auto !important;
        min-height: 330px !important;
        display: flex !important;
        overflow: hidden;
      }

      body.swift-accuracy-ui #tecMap {
        display: block !important;
        width: 100% !important;
        height: 100% !important;
        min-height: 330px !important;
      }

      body.swift-accuracy-ui .leaflet-container {
        width: 100% !important;
        height: 100% !important;
      }

      body.swift-accuracy-ui .swift-v52-kpi-row {
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 7px;
        margin-bottom: 8px;
      }

      body.swift-accuracy-ui .swift-v52-kpi {
        padding: 8px;
      }

      body.swift-accuracy-ui .swift-v52-kpi-value {
        font-size: 18px;
      }

      body.swift-accuracy-ui .swift-v52-grid-main {
        grid-template-columns: minmax(0, 1.35fr) minmax(260px, .85fr);
        gap: 8px;
      }

      body.swift-accuracy-ui .swift-v52-canvas-big {
        height: 205px;
      }

      body.swift-accuracy-ui .swift-v52-canvas-small {
        height: 125px;
      }

      body.swift-accuracy-ui .swift-v52-region-list {
        max-height: 145px;
      }

      body.swift-accuracy-ui #swiftV52RecentRuns {
        display: none;
      }

      @media (max-height: 780px) {
        body.swift-accuracy-ui #swiftAccuracyMain {
          flex-basis: 34vh;
          max-height: 34vh;
          min-height: 245px;
        }
        body.swift-accuracy-ui .swift-v52-canvas-big {
          height: 170px;
        }
        body.swift-accuracy-ui .swift-v52-canvas-small {
          height: 105px;
        }
        body.swift-accuracy-ui .map-card {
          min-height: 300px !important;
        }
        body.swift-accuracy-ui #tecMap {
          min-height: 300px !important;
        }
      }

      @media (max-width: 980px) {
        body.swift-accuracy-ui .page {
          height: auto;
          overflow: auto;
        }
        body.swift-accuracy-ui .main {
          height: auto;
          overflow: visible;
        }
        body.swift-accuracy-ui #swiftAccuracyMain {
          flex-basis: auto;
          max-height: none;
        }
        body.swift-accuracy-ui .map-card {
          min-height: 430px !important;
        }
        body.swift-accuracy-ui #tecMap {
          min-height: 430px !important;
        }
      }
    `;
    document.head.appendChild(style);
  }

  function forceLeafletResizeV54() {
    // Leaflet is initialized before/while the new dashboard changes layout.
    // Dispatching resize makes Leaflet recompute the map canvas size.
    for (const delay of [80, 250, 700, 1300]) {
      setTimeout(() => {
        try { window.dispatchEvent(new Event("resize")); } catch {}
        try { window.requestDraw?.(); } catch {}
      }, delay);
    }
  }

  function bootHeatmapFixV54() {
    injectHeatmapFixStyleV54();
    forceLeafletResizeV54();

    const mapCard = document.querySelector(".map-card");
    if (mapCard && "ResizeObserver" in window) {
      const ro = new ResizeObserver(() => forceLeafletResizeV54());
      ro.observe(mapCard);
    }

    document.addEventListener("click", (ev) => {
      const t = ev.target;
      if (t && (t.id === "swiftV52Span" || t.id === "swiftV52Month" || String(t.className || "").includes("swift-v52"))) {
        forceLeafletResizeV54();
      }
    }, true);
  }

  readyV54(bootHeatmapFixV54);
})();


/* =========================================================
 * SWIFT-TEC v5.5 point readout + NOAA 3-Day forecast automation
 * - Shows TEC / ionospheric error / DOP values in the clean left UI when the map is clicked.
 * - Forecast execution downloads NOAA 3-Day Geomagnetic Forecast API first, then runs TEC forecast.
 * ========================================================= */
(function () {
  let oldSwiftV52RunForecast = null;

  function readyV55(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }

  function q55(id) { return document.getElementById(id); }

  function injectStyleV55() {
    if (q55("swiftPointForecastStyleV55")) return;
    const st = document.createElement("style");
    st.id = "swiftPointForecastStyleV55";
    st.textContent = `
      .swift-v55-point-card {
        margin-top: 10px;
        border: 1px solid #1f355a;
        border-radius: 13px;
        background: #061020;
        padding: 9px;
      }
      .swift-v55-point-title {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        font-size: 11px;
        font-weight: 850;
        color: #eaf2ff;
      }
      .swift-v55-point-hint {
        font-size: 9px;
        color: #8ba0c2;
        margin-top: 2px;
      }
      .swift-v55-point-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 6px;
        margin-top: 8px;
      }
      .swift-v55-metric {
        border: 1px solid #1b2f50;
        border-radius: 10px;
        background: #030712;
        padding: 7px;
        min-height: 50px;
      }
      .swift-v55-metric-label {
        font-size: 9px;
        color: #8ea3c4;
      }
      .swift-v55-metric-value {
        margin-top: 3px;
        font-size: 15px;
        font-weight: 900;
        color: #f8fafc;
        line-height: 1.1;
      }
      .swift-v55-point-detail {
        margin-top: 7px;
        white-space: pre-wrap;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 9px;
        color: #b8c7df;
        max-height: 92px;
        overflow: auto;
        border-top: 1px solid #1f355a;
        padding-top: 6px;
      }
      .swift-v55-switch {
        display: flex;
        align-items: center;
        gap: 6px;
        border: 1px solid #1f355a;
        border-radius: 11px;
        background: #08152a;
        color: #dbeafe;
        padding: 7px 8px;
        font-size: 10px;
        cursor: pointer;
      }
      body.swift-accuracy-ui #swiftV55ForecastOption {
        display: block;
      }
    `;
    document.head.appendChild(st);
  }

  function parsePointInfoV55(text) {
    const s = String(text || "");
    const out = {};
    const mClicked = s.match(/Clicked:\s*lat=([-\d.]+),\s*lon=([-\d.]+)/i);
    if (mClicked) {
      out.lat = mClicked[1];
      out.lon = mClicked[2];
    }
    const mGrid = s.match(/Nearest Grid:\s*lat=([-\d.]+),\s*lon=([-\d.]+)/i);
    if (mGrid) {
      out.gridLat = mGrid[1];
      out.gridLon = mGrid[2];
    }
    const mTime = s.match(/Time:\s*([^\n]+)/i);
    if (mTime) out.time = mTime[1].trim();
    const mTec = s.match(/TEC:\s*([-\d.]+|NaN)\s*TECU/i);
    if (mTec) out.tec = mTec[1];
    const mL1 = s.match(/L1 iono error:\s*([-\d.]+)\s*m/i) || s.match(/GPS L1 error:\s*([-\d.]+)\s*m/i);
    if (mL1) out.l1 = mL1[1];
    const mSats = s.match(/Visible GNSS sats:\s*([-\d.]+|--)/i);
    if (mSats) out.sats = mSats[1];
    const mPdop = s.match(/PDOP:\s*([-\d.]+|--)/i);
    if (mPdop) out.pdop = mPdop[1];
    const mPdopL1 = s.match(/PDOP×L1:\s*([-\d.]+|--)\s*m/i);
    if (mPdopL1) out.pdopL1 = mPdopL1[1];
    return out;
  }

  function updatePointPanelV55(text) {
    const rawEl = q55("swiftV55PointRaw");
    if (rawEl) rawEl.textContent = text || "Click the map.";
    const p = parsePointInfoV55(text);
    const set = (id, val) => { const el = q55(id); if (el) el.textContent = val || "--"; };
    set("swiftV55PointTec", p.tec && p.tec !== "NaN" ? `${p.tec} TECU` : "--");
    set("swiftV55PointL1", p.l1 ? `${p.l1} m` : "--");
    set("swiftV55PointPdop", p.pdop || "--");
    set("swiftV55PointPdopL1", p.pdopL1 ? `${p.pdopL1} m` : "--");
    set("swiftV55PointPos", p.lat && p.lon ? `lat ${p.lat}, lon ${p.lon}` : "--");
    set("swiftV55PointTime", p.time || "--");
    set("swiftV55PointSats", p.sats || "--");
  }

  function ensurePointPanelV55() {
    const side = q55("swiftAccuracySide");
    if (!side || q55("swiftV55PointCard")) return;

    const option = document.createElement("div");
    option.id = "swiftV55ForecastOption";
    option.style.marginTop = "8px";
    option.innerHTML = `
      <label class="swift-v55-switch">
        <input id="swiftV55AutoNoaa3DayKp" type="checkbox" checked>
        Automatically fetch NOAA 3-Day Kp when forecasting
      </label>
      <div class="swift-v52-mini-note" style="margin-top:4px;">
        Execution order: fetch TEC input → fetch NOAA 3-Day Forecast → calculate forecast
      </div>
    `;

    const runBtn = [...side.querySelectorAll("button")].find(b => String(b.textContent || "").includes("Run forecast"));
    if (runBtn && runBtn.parentElement) runBtn.insertAdjacentElement("beforebegin", option);
    else side.appendChild(option);

    const card = document.createElement("div");
    card.id = "swiftV55PointCard";
    card.className = "swift-v55-point-card";
    card.innerHTML = `
      <div class="swift-v55-point-title">
        <span>Selected Point Values</span>
        <span class="swift-v52-pill">TEC / Error</span>
      </div>
      <div class="swift-v55-point-hint">Click the map to view values at the nearest grid cell.</div>
      <div class="swift-v55-point-grid">
        <div class="swift-v55-metric">
          <div class="swift-v55-metric-label">TEC</div>
          <div class="swift-v55-metric-value" id="swiftV55PointTec">--</div>
        </div>
        <div class="swift-v55-metric">
          <div class="swift-v55-metric-label">L1 ionospheric error</div>
          <div class="swift-v55-metric-value" id="swiftV55PointL1">--</div>
        </div>
        <div class="swift-v55-metric">
          <div class="swift-v55-metric-label">PDOP</div>
          <div class="swift-v55-metric-value" id="swiftV55PointPdop">--</div>
        </div>
        <div class="swift-v55-metric">
          <div class="swift-v55-metric-label">PDOP × L1 error</div>
          <div class="swift-v55-metric-value" id="swiftV55PointPdopL1">--</div>
        </div>
      </div>
      <div class="swift-v55-point-hint" style="margin-top:7px;">
        <span id="swiftV55PointPos">--</span><br>
        <span id="swiftV55PointTime">--</span><br>
        Visible satellites: <span id="swiftV55PointSats">--</span>
      </div>
      <div class="swift-v55-point-detail" id="swiftV55PointRaw">Click the map.</div>
    `;
    side.appendChild(card);

    const pointInfo = q55("pointInfo");
    if (pointInfo) {
      updatePointPanelV55(pointInfo.textContent || "");
      const mo = new MutationObserver(() => updatePointPanelV55(pointInfo.textContent || ""));
      mo.observe(pointInfo, { childList: true, characterData: true, subtree: true });
    }
  }

  async function fetchNoaa3DayKpIfEnabledV55() {
    const enabled = q55("swiftV55AutoNoaa3DayKp")?.checked !== false;
    if (!enabled) return;
    const status = q55("swiftV52Status") || q55("swiftV55ForecastStatus");
    if (status) status.textContent = "Fetching NOAA 3-Day Kp Forecast API…";
    if (typeof window.fetchNoaa3DayGeomagToTextarea === "function") {
      await window.fetchNoaa3DayGeomagToTextarea();
      if (status) status.textContent = "NOAA 3-Day Kp Forecast fetched. Calculating forecast…";
      return;
    }

    // Fallback: direct text download into the existing textarea.
    const url = "https://services.swpc.noaa.gov/text/3-day-forecast.txt";
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`NOAA 3-Day Forecast HTTP ${res.status}`);
    const txt = await res.text();
    const ta = q55("noaaKpText");
    if (ta) ta.value = txt;
    if (status) status.textContent = "NOAA 3-Day Kp Forecast fetched. Calculating forecast…";
  }

  function patchForecastButtonV55() {
    if (!oldSwiftV52RunForecast && typeof window.swiftV52RunForecast === "function") {
      oldSwiftV52RunForecast = window.swiftV52RunForecast;
    }
    window.swiftV52RunForecast = async function () {
      try {
        if (typeof window.swiftV52SyncForecastControls === "function") window.swiftV52SyncForecastControls();
        await fetchNoaa3DayKpIfEnabledV55();
        if (oldSwiftV52RunForecast) return await oldSwiftV52RunForecast();
        const auto = q55("forecastTecAutoFetch");
        if (auto) auto.checked = true;
        return await window.runForecast?.();
      } catch (e) {
        console.error(e);
        const status = q55("swiftV52Status") || q55("swiftV55ForecastStatus");
        if (status) status.textContent = "Forecast failed: " + e.message;
        try { window.logInfo?.("Forecast failed: " + e.message); } catch {}
      }
    };
  }

  function bootV55() {
    injectStyleV55();
    for (const delay of [700, 1200, 2000]) {
      setTimeout(() => {
        ensurePointPanelV55();
        patchForecastButtonV55();
      }, delay);
    }
  }

  readyV55(bootV55);
})();


/* =========================================================
 * SWIFT-TEC v5.6 dynamic KpB/KpF label fix
 * - KpF is computed from the forecast Kp series by time, not only by slider index.
 * - KpB is fetched from NOAA Planetary K-index when forecasting, so it no longer
 *   silently copies KpF when Base Kp is blank.
 * - Adds a compact Kp status panel to the clean sidebar.
 * ========================================================= */
(function () {
  let originalUpdateKpLabelsV56 = null;
  let originalSwiftV52RunForecastV56 = null;

  function readyV56(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }

  function q56(id) { return document.getElementById(id); }
  function finite56(v) { return Number.isFinite(Number(v)); }
  function fmt56(v, d = 2) { return finite56(v) ? Number(v).toFixed(d) : "--"; }
  function iso56(t) {
    return (t instanceof Date && !isNaN(t.getTime())) ? t.toISOString().replace(".000Z", "Z") : "--";
  }

  function injectStyleV56() {
    if (q56("swiftKpLabelStyleV56")) return;
    const st = document.createElement("style");
    st.id = "swiftKpLabelStyleV56";
    st.textContent = `
      .swift-v56-kp-card {
        margin-top: 10px;
        border: 1px solid #1f355a;
        border-radius: 13px;
        background: #061020;
        padding: 9px;
      }
      .swift-v56-kp-title {
        display:flex;
        justify-content:space-between;
        align-items:center;
        font-size:11px;
        font-weight:850;
        color:#eaf2ff;
      }
      .swift-v56-kp-grid {
        display:grid;
        grid-template-columns:1fr 1fr;
        gap:6px;
        margin-top:8px;
      }
      .swift-v56-kp-metric {
        border:1px solid #1b2f50;
        border-radius:10px;
        background:#030712;
        padding:7px;
      }
      .swift-v56-kp-label {
        font-size:9px;
        color:#8ea3c4;
      }
      .swift-v56-kp-value {
        margin-top:3px;
        font-size:18px;
        font-weight:900;
        color:#f8fafc;
      }
      .swift-v56-kp-note {
        color:#8ba0c2;
        font-size:9px;
        line-height:1.35;
        margin-top:6px;
      }
      .swift-v56-kp-steps {
        margin-top:7px;
        white-space:pre-wrap;
        font-family:ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size:9px;
        color:#b8c7df;
        max-height:70px;
        overflow:auto;
        border-top:1px solid #1f355a;
        padding-top:6px;
      }
    `;
    document.head.appendChild(st);
  }

  function kpFromForecastSeriesAtV56(t) {
    if (!(t instanceof Date) || isNaN(t.getTime()) || !Array.isArray(gKpSeries) || !gKpSeries.length) return NaN;
    // Exact/nearest by time. Kp forecast is 3-hourly, but gKpSeries is expanded to each forecast step.
    let best = null;
    let bestDiff = Infinity;
    for (const r of gKpSeries) {
      if (!r || !(r.t instanceof Date) || isNaN(r.t.getTime())) continue;
      const diff = Math.abs(r.t.getTime() - t.getTime());
      if (diff < bestDiff) {
        bestDiff = diff;
        best = r;
      }
    }
    return finite56(best?.kp) ? Number(best.kp) : NaN;
  }

  function kpBaseAtV56(t) {
    try {
      // ISEE Base10 forecast:
      // show the weighted historical Kp used to build Base10.
      // This is DISPLAY ONLY. Forecast calculation uses the already
      // Kp-removed Base10 grid and does not subtract this Kp again.
      if (isIseeForecastV56()) {
        // ISEE has no BaseTEC / KpB concept, even before forecast execution.
        return NaN;
      }

      const v = todValueAt(gBaseKpTod, t);
      if (finite56(v)) return Number(v);

      // v8.26 display fallback: nearest same-time-of-day Base Kp row.
      if (Array.isArray(gBaseKpSeries) && gBaseKpSeries.length) {
        const targetMin = t.getUTCHours() * 60 + t.getUTCMinutes();
        let best = null;
        let bestDiff = Infinity;
        for (const r of gBaseKpSeries) {
          if (!(r?.t instanceof Date) || isNaN(r.t.getTime()) || !finite56(r.kp)) continue;
          const m = r.t.getUTCHours() * 60 + r.t.getUTCMinutes();
          let d = Math.abs(m - targetMin);
          d = Math.min(d, 1440 - d);
          if (d < bestDiff) { bestDiff = d; best = r; }
        }
        if (best) return Number(best.kp);
      }

      return NaN;
    } catch {
      return NaN;
    }
  }

  function nextKpChangeV56(t) {
    if (!(t instanceof Date) || isNaN(t.getTime()) || !Array.isArray(gKpSeries) || !gKpSeries.length) return null;
    const nowKp = kpFromForecastSeriesAtV56(t);
    const future = gKpSeries
      .filter(r => r?.t instanceof Date && !isNaN(r.t.getTime()) && r.t.getTime() > t.getTime())
      .sort((a, b) => a.t - b.t);
    for (const r of future) {
      if (Math.abs(Number(r.kp) - nowKp) > 0.001) return r;
    }
    return null;
  }

  function updateKpPanelV56(t, kpF, kpB) {
    const set = (id, val) => { const el = q56(id); if (el) el.textContent = val; };
    const isIsee = isIseeForecastV56();
    set("swiftV56KpF", fmt56(kpF));
    set("swiftV56KpB", isIsee ? "None" : fmt56(kpB));
    const kpBLabel = q56("swiftV56KpB")?.closest(".swift-v56-kp-metric")?.querySelector(".swift-v56-kp-label");
    if (kpBLabel) kpBLabel.textContent = isIsee ? "KpB（not used for ISEE）" : "KpB Base";
    const hasForecastTimeline = Array.isArray(gForecastTimes) &&
      gForecastTimes[currentStepIndex] instanceof Date &&
      !isNaN(gForecastTimes[currentStepIndex].getTime());
    set(
      "swiftV56KpTime",
      `${iso56(t)}${(!isIsee && !hasForecastTimeline) ? "（Base day / current UTC time slot）" : ""}`
    );

    const srcEl = q56("swiftV56KpBSource");
    if (srcEl) {
      srcEl.textContent = isIsee
        ? "KpB source: not used for ISEE"
        : `KpB source: ${noaaBaseKpStateV826.source || "--"}` +
          (noaaBaseKpStateV826.baseDayUtc ? ` / ${noaaBaseKpStateV826.baseDayUtc}` : "");
    }

    const next = nextKpChangeV56(t);
    set("swiftV56KpNext", next ? `${iso56(next.t)} / KpF=${fmt56(next.kp)}` : "--");
    const diff = (!isIsee && finite56(kpF) && finite56(kpB)) ? Number(kpF) - Number(kpB) : NaN;
    set("swiftV56KpDiff", isIsee ? "None" : (finite56(diff) ? `${diff >= 0 ? "+" : ""}${diff.toFixed(2)}` : "--"));

    const steps = q56("swiftV56KpSteps");
    if (steps && Array.isArray(gKpSeries) && gKpSeries.length) {
      const rows = gKpSeries
        .filter(r => r?.t instanceof Date && !isNaN(r.t.getTime()) && Math.abs(r.t.getTime() - t.getTime()) <= 9 * 3600000)
        .filter((r, idx, a) => {
          if (idx === 0) return true;
          const prev = a[idx - 1];
          return Math.floor(prev.t.getTime() / (3 * 3600000)) !== Math.floor(r.t.getTime() / (3 * 3600000));
        })
        .slice(0, 8)
        .map(r => `${iso56(r.t).slice(11, 16)}  KpF=${fmt56(r.kp)}`);
      steps.textContent = rows.length ? rows.join("\n") : "Kp forecast series not ready";
    }
  }

  function kpDisplayTimeV828() {
    // 1) Forecast/replay time takes priority once available.
    const ft = Array.isArray(gForecastTimes) ? gForecastTimes[currentStepIndex] : null;
    if (ft instanceof Date && !isNaN(ft.getTime())) return ft;

    // 2) Before forecast execution, show NOAA KpB at the current UTC
    //    time-of-day on the cached Base day.
    //    Example: cache day=2026-08-18 and now=05:06Z -> 2026-08-18T05:06Z.
    if (!isIseeForecastV56()) {
      const day = String(noaaBaseKpStateV826.baseDayUtc || "");
      const m = day.match(/^(\d{4})-(\d{2})-(\d{2})$/);
      if (m) {
        const now = new Date();
        const t = new Date(Date.UTC(
          Number(m[1]), Number(m[2]) - 1, Number(m[3]),
          now.getUTCHours(), now.getUTCMinutes(), 0, 0
        ));
        if (!isNaN(t.getTime())) return t;
      }

      // If metadata is missing but rows are loaded, anchor to that Base row date.
      if (Array.isArray(gBaseKpSeries) && gBaseKpSeries.length) {
        const r = gBaseKpSeries.find(x => x?.t instanceof Date && !isNaN(x.t.getTime()));
        if (r) {
          const now = new Date();
          const t = new Date(Date.UTC(
            r.t.getUTCFullYear(), r.t.getUTCMonth(), r.t.getUTCDate(),
            now.getUTCHours(), now.getUTCMinutes(), 0, 0
          ));
          if (!isNaN(t.getTime())) return t;
        }
      }
    }

    return null;
  }

  function patchedUpdateKpLabelsV56() {
    const t = kpDisplayTimeV828();

    // Even before a forecast timeline exists, NOAA KpB must still be visible.
    if (!(t instanceof Date) || isNaN(t.getTime())) {
      if (isIseeForecastV56()) {
        const el = q56("kpNowLabel");
        if (el) el.textContent = "KpF=-- / KpB=None";
        updateKpPanelV56(new Date(), NaN, NaN);
        return;
      }
      if (originalUpdateKpLabelsV56) return originalUpdateKpLabelsV56();
      return;
    }

    const hasForecastKp = Array.isArray(gKpSeries) && gKpSeries.length > 0;
    const kpF = hasForecastKp ? kpFromForecastSeriesAtV56(t) : NaN;
    const kpB = kpBaseAtV56(t);

    const el = q56("kpNowLabel");
    if (el) {
      el.textContent = isIseeForecastV56()
        ? `KpF=${fmt56(kpF)} / KpB=None`
        : `KpF=${fmt56(kpF)} / KpB=${fmt56(kpB)}`;
    }

    updateKpPanelV56(t, kpF, kpB);
  }

  function isIseeForecastV56() {
    const compact = String(q56("swiftV52TecSource")?.value || "");
    if (compact) return compact === "isee_japan_highres";
    return String(q56("tecSourceSelect")?.value || "").toLowerCase() === "isee";
  }

  let noaaBaseKpStateV826 = {
    loaded: false,
    source: "",
    baseDayUtc: "",
    rowCount: 0,
    error: "",
  };

  function parseBaseKpRowsV826(input) {
    // Accept:
    // - SWPC array rows: [["2026-08-18T00:00:00Z",4], ...]
    // - local cache object: {rows:[...]}
    // - existing textarea JSON string
    let obj = input;
    if (typeof obj === "string") {
      try { obj = JSON.parse(obj); } catch { return []; }
    }
    if (obj && !Array.isArray(obj) && Array.isArray(obj.rows)) obj = obj.rows;

    try {
      if (typeof parseNoaaPlanetaryKIndexJson === "function") {
        const parsed = parseNoaaPlanetaryKIndexJson(obj);
        if (Array.isArray(parsed) && parsed.length) return parsed;
      }
    } catch {}

    if (!Array.isArray(obj)) return [];
    const out = [];
    for (const r of obj) {
      if (!Array.isArray(r) || r.length < 2) continue;
      const t = new Date(String(r[0] || "").replace(" ", "T"));
      const kp = Number(r[1]);
      if (!isNaN(t.getTime()) && isFinite(kp)) out.push({ t, kp });
    }
    out.sort((a,b)=>a.t-b.t);
    return out;
  }

  function installBaseKpStateV826(rows, meta = {}) {
    if (!Array.isArray(rows) || !rows.length) return false;

    // This is the key v8.26 fix:
    // populate the actual model state, not only the hidden textarea.
    gBaseKpSeries = rows.map(r => ({
      t: r.t instanceof Date ? new Date(r.t.getTime()) : new Date(r.t),
      kp: Number(r.kp),
    })).filter(r => !isNaN(r.t.getTime()) && isFinite(r.kp));

    if (!gBaseKpSeries.length) return false;

    gBaseKpTod = buildTodSeriesFromTimeSeries(gBaseKpSeries, "kp", 30);

    const ta = q56("baseKpJson");
    if (ta) {
      ta.value = JSON.stringify(gBaseKpSeries.map(r => [r.t.toISOString(), r.kp]));
    }

    noaaBaseKpStateV826 = {
      loaded: true,
      source: String(meta.source || "unknown"),
      baseDayUtc: String(meta.base_day_utc || meta.baseDayUtc || ""),
      rowCount: gBaseKpSeries.length,
      error: "",
    };

    return true;
  }

  function hasUsableBaseKpTodV826() {
    try {
      if (!gBaseKpTod || !Array.isArray(gBaseKpTod.values) || !gBaseKpTod.values.length) return false;
      return gBaseKpTod.values.some(v => Number.isFinite(Number(v)));
    } catch {
      return false;
    }
  }

  async function ensureNoaaBaseKpStateV826(force = false) {
    if (isIseeForecastV56()) return false;

    // Even if the hidden textarea is already populated, rebuild model state.
    // This matters after switching ISEE -> NOAA, because ISEE may have changed
    // the legacy gBaseKpTod compatibility state.
    if (!force) {
      const ta = q56("baseKpJson");
      const parsedTextarea = parseBaseKpRowsV826(ta?.value || "");
      if (parsedTextarea.length && installBaseKpStateV826(parsedTextarea, {
        source: "baseKpJson",
      })) {
        return true;
      }

      if (hasUsableBaseKpTodV826() && Array.isArray(gBaseKpSeries) && gBaseKpSeries.length) {
        return true;
      }
    }

    // Primary path: GitHub Pages same-origin file generated by v8.23 workflow.
    try {
      const url = `data/ai/noaa_base_kp.json?_=${Date.now()}`;
      const res = await fetch(url, {
        cache: "no-store",
        credentials: "same-origin",
        headers: { "Accept": "application/json" },
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const doc = await res.json();
      const rows = parseBaseKpRowsV826(doc);
      if (!rows.length) throw new Error("rows=0");

      if (!installBaseKpStateV826(rows, {
        source: doc.source || "data/ai/noaa_base_kp.json",
        base_day_utc: doc.base_day_utc || "",
      })) {
        throw new Error("Base Kp state install failed");
      }

      return true;
    } catch (e) {
      noaaBaseKpStateV826.error = String(e?.message || e);
      console.warn("v8.26 local Base Kp state load failed:", e);
    }

    // Secondary path: existing index.html fetch helper.
    try {
      if (typeof window.fetchNoaaPlanetaryKIndex1DayToBase === "function") {
        await window.fetchNoaaPlanetaryKIndex1DayToBase();
        const ta = q56("baseKpJson");
        const rows = parseBaseKpRowsV826(ta?.value || "");
        if (rows.length && installBaseKpStateV826(rows, {
          source: "fetchNoaaPlanetaryKIndex1DayToBase",
        })) {
          return true;
        }
      }
    } catch (e) {
      noaaBaseKpStateV826.error = String(e?.message || e);
      console.warn("v8.26 NOAA API Base Kp fallback failed:", e);
    }

    return false;
  }

  function hasValidBaseKpV56() {
    const ta = q56("baseKpJson");
    const raw = String(ta?.value || "").trim();
    if (raw.length <= 8) return false;
    try {
      if (typeof parseNoaaPlanetaryKIndexJson === "function") {
        const rows = parseNoaaPlanetaryKIndexJson(raw);
        return Array.isArray(rows) && rows.length > 0;
      }
    } catch {}
    return raw.startsWith("[");
  }

  async function fetchBaseKpIfBlankV56() {
    // v8.26:
    // Always hydrate gBaseKpSeries + gBaseKpTod for NOAA.
    // The old code could successfully fill baseKpJson while leaving the model
    // state empty/stale, which caused KpB to display "--" and BaseTEC to use
    // the neutral fallback.
    if (isIseeForecastV56()) return true;

    const status = q56("swiftV52Status");
    if (status) status.textContent = "Loading NOAA Base Kp into the model…";

    const ok = await ensureNoaaBaseKpStateV826(false);
    if (ok) {
      if (status) {
        const day = noaaBaseKpStateV826.baseDayUtc ? ` / Base day=${noaaBaseKpStateV826.baseDayUtc}` : "";
        status.textContent = `NOAA Base Kp loaded: ${noaaBaseKpStateV826.rowCount} points${day}`;
      }
      return true;
    }

    if (status) status.textContent = "Warning: Base Kp unavailable. Continuing NOAA forecast with KpF as fallback.";
    return false;
  }

  function installKpPanelV56() {
    const side = q56("swiftAccuracySide");
    if (!side || q56("swiftV56KpCard")) return;
    const card = document.createElement("div");
    card.id = "swiftV56KpCard";
    card.className = "swift-v56-kp-card";
    card.innerHTML = `
      <div class="swift-v56-kp-title">
        <span>Current Kp Values</span>
        <span class="swift-v52-pill">KpF / KpB</span>
      </div>
      <div class="swift-v56-kp-grid">
        <div class="swift-v56-kp-metric">
          <div class="swift-v56-kp-label">KpF forecast</div>
          <div class="swift-v56-kp-value" id="swiftV56KpF">--</div>
        </div>
        <div class="swift-v56-kp-metric">
          <div class="swift-v56-kp-label">KpB Base</div>
          <div class="swift-v56-kp-value" id="swiftV56KpB">--</div>
        </div>
        <div class="swift-v56-kp-metric">
          <div class="swift-v56-kp-label">Difference: KpF − KpB</div>
          <div class="swift-v56-kp-value" id="swiftV56KpDiff">--</div>
        </div>
        <div class="swift-v56-kp-metric">
          <div class="swift-v56-kp-label">Next KpF change</div>
          <div class="swift-v56-kp-value" style="font-size:12px;" id="swiftV56KpNext">--</div>
        </div>
      </div>
      <div class="swift-v56-kp-note">
        KpF is from NOAA 3-Day Forecast; KpB is observed Kp for Base extraction. KpF updates every 3 hours, or every six 30-minute timeline steps.
      </div>
      <div class="swift-v56-kp-note" id="swiftV56KpBSource">KpB source: --</div>
      <div class="swift-v56-kp-note">Time: <span id="swiftV56KpTime">--</span></div>
      <div class="swift-v56-kp-steps" id="swiftV56KpSteps">Available after running a forecast</div>
    `;
    const point = q56("swiftV55PointCard");
    if (point) point.insertAdjacentElement("beforebegin", card);
    else side.appendChild(card);
  }

  function installKpLabelPatchV56() {
    if (!originalUpdateKpLabelsV56 && typeof updateKpLabels === "function") {
      originalUpdateKpLabelsV56 = updateKpLabels;
      updateKpLabels = patchedUpdateKpLabelsV56;
    }

    if (!originalSwiftV52RunForecastV56 && typeof window.swiftV52RunForecast === "function") {
      originalSwiftV52RunForecastV56 = window.swiftV52RunForecast;
      window.swiftV52RunForecast = async function () {
        // ISEE: no Base Kp.
        // NOAA: try to get observed Base Kp, but do not stop the forecast if it fails.
        if (!isIseeForecastV56()) {
          try {
            await fetchBaseKpIfBlankV56();
          } catch (e) {
            console.warn("NOAA Base Kp prefetch failed; continuing with fallback:", e);
          }
        }

        const result = await originalSwiftV52RunForecastV56();
        setTimeout(patchedUpdateKpLabelsV56, 80);
        return result;
      };
    }
  }

  async function hydrateBaseKpUiV827(force = false) {
    try {
      if (isIseeForecastV56()) {
        patchedUpdateKpLabelsV56();
        return false;
      }

      const ok = await ensureNoaaBaseKpStateV826(force);
      if (ok) {
        patchedUpdateKpLabelsV56();
        const steps = q56("swiftV56KpSteps");
        if (steps && (!Array.isArray(gKpSeries) || !gKpSeries.length)) {
          steps.textContent = "KpB loaded / KpF available after running a forecast";
        }
      } else {
        const src = q56("swiftV56KpBSource");
        if (src) src.textContent = `KpB source: Loading failed / ${noaaBaseKpStateV826.error || "--"}`;
      }
      return ok;
    } catch (e) {
      console.warn("v8.27 Base Kp UI hydrate failed:", e);
      return false;
    }
  }

  function bindBaseKpAutoLoadV827() {
    const src = q56("swiftV52TecSource");
    if (src && !src.dataset.v827BaseKpBound) {
      src.dataset.v827BaseKpBound = "1";
      src.addEventListener("change", async () => {
        if (isIseeForecastV56()) {
          patchedUpdateKpLabelsV56();
        } else {
          await hydrateBaseKpUiV827(true);
        }
      });
    }
  }

  function bootV56() {
    injectStyleV56();
    for (const delay of [500, 1000, 1800]) {
      setTimeout(async () => {
        installKpPanelV56();
        installKpLabelPatchV56();
        bindBaseKpAutoLoadV827();

        // v8.27: NOAA KpB must appear immediately, not only after pressing forecast.
        if (!isIseeForecastV56()) {
          await hydrateBaseKpUiV827(false);
        } else {
          try { patchedUpdateKpLabelsV56(); } catch {}
        }
      }, delay);
    }
  }

  window.swiftV56UpdateKpLabels = patchedUpdateKpLabelsV56;
  window.swiftEnsureNoaaBaseKpStateV826 = ensureNoaaBaseKpStateV826;
  window.swiftNoaaBaseKpStateV826 = () => ({...noaaBaseKpStateV826});
  window.swiftHydrateBaseKpUiV827 = hydrateBaseKpUiV827;
  window.swiftKpDisplayTimeV828 = kpDisplayTimeV828;
  readyV56(bootV56);
})();


/* =========================================================
 * SWIFT-TEC v5.7 model-rule note
 * ========================================================= */
(function () {
  function readyV57(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q57(id) { return document.getElementById(id); }

  function updateModelRuleTextV825() {
    const el = q57("swiftV57ModelRuleText");
    if (!el) return;
    const isIsee = String(document.getElementById("swiftV52TecSource")?.value || "") === "isee_japan_highres";
    el.innerHTML = isIsee
      ? "ISEE: <b>No BaseTEC / no KpB</b><br>Forecast VTEC = time-of-day mean VTEC + F(KpF)"
      : "NOAA: <b>BaseTEC = observed TEC − F(KpB)</b><br>ForecastTEC = BaseTEC + F(KpF)";
  }

  function bootV57() {
    setTimeout(() => {
      const side = q57("swiftAccuracySide");
      if (!side || q57("swiftV57ModelRuleNote")) return;
      const note = document.createElement("div");
      note.id = "swiftV57ModelRuleNote";
      note.className = "swift-v56-kp-card";
      note.innerHTML = `
        <div class="swift-v56-kp-title">
          <span>AI Model Rules</span>
          <span class="swift-v52-pill">v5.7</span>
        </div>
        <div class="swift-v56-kp-note" id="swiftV57ModelRuleText">
          NOAA: BaseTEC = observed TEC − F(KpB)<br>
          NOAA: ForecastTEC = BaseTEC + F(KpF)<br>
          ISEE: No BaseTEC / time-of-day mean VTEC + F(KpF)
        </div>
      `;
      const kpCard = q57("swiftV56KpCard");
      if (kpCard) kpCard.insertAdjacentElement("afterend", note);
      else side.appendChild(note);

      updateModelRuleTextV825();
      const src = document.getElementById("swiftV52TecSource");
      if (src && !src.dataset.v825RuleBound) {
        src.dataset.v825RuleBound = "1";
        src.addEventListener("change", updateModelRuleTextV825);
      }
    }, 1400);
  }
  readyV57(bootV57);
})();


/* =========================================================
 * SWIFT-TEC v5.8 heatmap fullscreen button
 * UI-only patch.
 * ========================================================= */
(function () {
  function readyV58(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }

  function q58(id) { return document.getElementById(id); }

  function injectFullscreenStyleV58() {
    if (q58("swiftFullscreenStyleV58")) return;
    const style = document.createElement("style");
    style.id = "swiftFullscreenStyleV58";
    style.textContent = `
      .map-card {
        position: relative;
      }

      #swiftHeatmapFullscreenBtn {
        position: absolute;
        top: 12px;
        right: 12px;
        z-index: 1200;
        border: 1px solid rgba(96,165,250,.85);
        background: rgba(7, 14, 28, .92);
        color: #eaf2ff;
        border-radius: 12px;
        padding: 8px 11px;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: .02em;
        cursor: pointer;
        box-shadow: 0 10px 24px rgba(0,0,0,.35);
        backdrop-filter: blur(6px);
      }

      #swiftHeatmapFullscreenBtn:hover {
        background: rgba(29, 78, 216, .95);
        border-color: #93c5fd;
      }

      #swiftHeatmapFullscreenBtn .swift-fs-icon {
        font-size: 14px;
        margin-right: 4px;
      }

      .map-card:fullscreen {
        background: #020617;
        padding: 10px;
        display: flex !important;
        flex-direction: column;
      }

      .map-card:fullscreen #tecMap {
        min-height: 0 !important;
        height: 100% !important;
        flex: 1 1 auto !important;
        border-radius: 12px;
      }

      .map-card:fullscreen #swiftHeatmapFullscreenBtn {
        top: 18px;
        right: 18px;
      }

      .map-card.swift-fs-fallback {
        position: fixed !important;
        inset: 0 !important;
        z-index: 99999 !important;
        background: #020617 !important;
        padding: 10px !important;
        margin: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        display: flex !important;
        min-height: 100vh !important;
        border-radius: 0 !important;
      }

      .map-card.swift-fs-fallback #tecMap {
        width: 100% !important;
        height: 100% !important;
        min-height: 0 !important;
        flex: 1 1 auto !important;
      }

      body.swift-fs-lock {
        overflow: hidden !important;
      }
    `;
    document.head.appendChild(style);
  }

  function forceMapResizeV58() {
    for (const delay of [60, 180, 420, 900]) {
      setTimeout(() => {
        try { window.dispatchEvent(new Event("resize")); } catch {}
        try { window.requestDraw?.(); } catch {}
      }, delay);
    }
  }

  async function toggleHeatmapFullscreenV58() {
    const mapCard = document.querySelector(".map-card");
    if (!mapCard) return;

    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
        return;
      }
      if (mapCard.requestFullscreen) {
        await mapCard.requestFullscreen();
        return;
      }
    } catch (e) {
      console.warn("Fullscreen API failed; using fallback.", e);
    }

    // Fallback for browsers/settings where Fullscreen API is blocked.
    mapCard.classList.toggle("swift-fs-fallback");
    document.body.classList.toggle("swift-fs-lock", mapCard.classList.contains("swift-fs-fallback"));
    updateButtonLabelV58();
    forceMapResizeV58();
  }

  function updateButtonLabelV58() {
    const btn = q58("swiftHeatmapFullscreenBtn");
    if (!btn) return;
    const fallback = document.querySelector(".map-card")?.classList.contains("swift-fs-fallback");
    const on = !!document.fullscreenElement || fallback;
    btn.innerHTML = on
      ? '<span class="swift-fs-icon">↙</span> Normal view'
      : '<span class="swift-fs-icon">⛶</span> Fullscreen';
  }

  function ensureFullscreenButtonV58() {
    const mapCard = document.querySelector(".map-card");
    if (!mapCard || q58("swiftHeatmapFullscreenBtn")) return;

    const btn = document.createElement("button");
    btn.id = "swiftHeatmapFullscreenBtn";
    btn.type = "button";
    btn.innerHTML = '<span class="swift-fs-icon">⛶</span> Fullscreen';
    btn.title = "Show heatmap fullscreen";
    btn.addEventListener("click", toggleHeatmapFullscreenV58);
    mapCard.appendChild(btn);

    document.addEventListener("fullscreenchange", () => {
      updateButtonLabelV58();
      forceMapResizeV58();
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        const mc = document.querySelector(".map-card");
        if (mc?.classList.contains("swift-fs-fallback")) {
          mc.classList.remove("swift-fs-fallback");
          document.body.classList.remove("swift-fs-lock");
          updateButtonLabelV58();
          forceMapResizeV58();
        }
      }
    });

    forceMapResizeV58();
  }

  function bootV58() {
    injectFullscreenStyleV58();
    for (const delay of [300, 900, 1600]) {
      setTimeout(ensureFullscreenButtonV58, delay);
    }
  }

  window.swiftToggleHeatmapFullscreen = toggleHeatmapFullscreenV58;
  readyV58(bootV58);
})();


/* =========================================================
 * SWIFT-TEC v5.9 fullscreen button visibility fix
 * The v5.8 button could be hidden behind the huge UTC overlay because
 * #timeOverlay uses z-index:9999. This patch pins the button inside
 * #tecMap with a higher z-index and lower position.
 * ========================================================= */
(function () {
  function readyV59(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }

  function q59(id) { return document.getElementById(id); }

  function injectStyleV59() {
    if (q59("swiftFullscreenVisibleStyleV59")) return;
    const style = document.createElement("style");
    style.id = "swiftFullscreenVisibleStyleV59";
    style.textContent = `
      #tecMap {
        position: relative !important;
      }

      #swiftHeatmapFullscreenBtn {
        position: absolute !important;
        top: 92px !important;
        right: 18px !important;
        z-index: 10080 !important;
        display: inline-flex !important;
        align-items: center;
        gap: 4px;
        border: 1px solid rgba(96,165,250,.95) !important;
        background: rgba(7, 14, 28, .94) !important;
        color: #eaf2ff !important;
        border-radius: 12px !important;
        padding: 9px 12px !important;
        font-size: 12px !important;
        font-weight: 850 !important;
        letter-spacing: .02em;
        cursor: pointer !important;
        box-shadow: 0 10px 24px rgba(0,0,0,.42);
        backdrop-filter: blur(6px);
        pointer-events: auto !important;
      }

      #swiftHeatmapFullscreenBtn:hover {
        background: rgba(29, 78, 216, .97) !important;
        border-color: #bfdbfe !important;
      }

      #swiftHeatmapFullscreenBtn .swift-fs-icon {
        font-size: 15px;
        line-height: 1;
      }

      #tecMap:fullscreen {
        background: #020617;
        padding: 10px;
      }

      #tecMap:fullscreen #swiftHeatmapFullscreenBtn {
        top: 92px !important;
        right: 22px !important;
      }

      #tecMap.swift-fs-fallback {
        position: fixed !important;
        inset: 0 !important;
        z-index: 99999 !important;
        background: #020617 !important;
        padding: 10px !important;
        margin: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        min-height: 100vh !important;
        border-radius: 0 !important;
      }

      body.swift-fs-lock {
        overflow: hidden !important;
      }

      @media (max-width: 1100px) {
        #swiftHeatmapFullscreenBtn {
          top: 74px !important;
          right: 14px !important;
          padding: 8px 10px !important;
        }
      }
    `;
    document.head.appendChild(style);
  }

  function forceResizeV59() {
    for (const delay of [50, 160, 360, 800]) {
      setTimeout(() => {
        try { window.dispatchEvent(new Event("resize")); } catch {}
        try { window.requestDraw?.(); } catch {}
      }, delay);
    }
  }

  async function toggleV59() {
    const map = q59("tecMap");
    if (!map) return;

    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
        return;
      }
      if (map.requestFullscreen) {
        await map.requestFullscreen();
        return;
      }
    } catch (e) {
      console.warn("Fullscreen API failed; using fallback", e);
    }

    map.classList.toggle("swift-fs-fallback");
    document.body.classList.toggle("swift-fs-lock", map.classList.contains("swift-fs-fallback"));
    updateLabelV59();
    forceResizeV59();
  }

  function updateLabelV59() {
    const btn = q59("swiftHeatmapFullscreenBtn");
    if (!btn) return;
    const fallback = q59("tecMap")?.classList.contains("swift-fs-fallback");
    const on = !!document.fullscreenElement || fallback;
    btn.innerHTML = on
      ? '<span class="swift-fs-icon">↙</span> Normal view'
      : '<span class="swift-fs-icon">⛶</span> Fullscreen';
  }

  function ensureButtonV59() {
    const map = q59("tecMap");
    if (!map) return;

    let btn = q59("swiftHeatmapFullscreenBtn");
    if (!btn) {
      btn = document.createElement("button");
      btn.id = "swiftHeatmapFullscreenBtn";
      btn.type = "button";
      btn.title = "Show heatmap fullscreen";
      btn.innerHTML = '<span class="swift-fs-icon">⛶</span> Fullscreen';
      map.appendChild(btn);
    }

    btn.onclick = toggleV59;
    document.addEventListener("fullscreenchange", () => {
      updateLabelV59();
      forceResizeV59();
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        const mapEl = q59("tecMap");
        if (mapEl?.classList.contains("swift-fs-fallback")) {
          mapEl.classList.remove("swift-fs-fallback");
          document.body.classList.remove("swift-fs-lock");
          updateLabelV59();
          forceResizeV59();
        }
      }
    });

    updateLabelV59();
    forceResizeV59();
  }

  function bootV59() {
    injectStyleV59();
    for (const delay of [200, 700, 1400]) {
      setTimeout(ensureButtonV59, delay);
    }
  }

  window.swiftToggleHeatmapFullscreen = toggleV59;
  readyV59(bootV59);
})();


/* =========================================================
 * SWIFT-TEC v6.0 always-visible fullscreen button
 * Adds a second button in the slider controls row, so the fullscreen
 * control is visible even if the map overlay button is hidden by layout.
 * ========================================================= */
(function () {
  function readyV60(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q60(id) { return document.getElementById(id); }

  function injectStyleV60() {
    if (q60("swiftAlwaysFullscreenStyleV60")) return;
    const style = document.createElement("style");
    style.id = "swiftAlwaysFullscreenStyleV60";
    style.textContent = `
      #swiftHeatmapFullscreenTopBtn {
        display: inline-flex !important;
        align-items: center;
        gap: 4px;
        min-height: 24px;
        border-radius: 8px !important;
        padding: 4px 10px !important;
        box-shadow: 0 0 0 1px rgba(96,165,250,.28), 0 6px 14px rgba(0,0,0,.25);
        cursor: pointer !important;
      }
      #swiftHeatmapFullscreenTopBtn:hover {
        background: #2563eb !important;
      }
      #swiftHeatmapFullscreenBtn {
        top: 110px !important;
        right: 20px !important;
        z-index: 11000 !important;
      }
      #tecMap.swift-fs-fallback,
      .map-card.swift-fs-fallback {
        position: fixed !important;
        inset: 0 !important;
        z-index: 99999 !important;
        width: 100vw !important;
        height: 100vh !important;
        min-height: 100vh !important;
        background: #020617 !important;
        padding: 10px !important;
        margin: 0 !important;
      }
      body.swift-fs-lock {
        overflow: hidden !important;
      }
    `;
    document.head.appendChild(style);
  }

  function forceResizeV60() {
    for (const delay of [60, 180, 420, 900]) {
      setTimeout(() => {
        try { window.dispatchEvent(new Event("resize")); } catch {}
        try { window.requestDraw?.(); } catch {}
      }, delay);
    }
  }

  async function toggleV60() {
    const target = document.getElementById("tecMap") || document.querySelector(".map-card");
    if (!target) return;

    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
        return;
      }
      if (target.requestFullscreen) {
        await target.requestFullscreen();
        return;
      }
    } catch (e) {
      console.warn("Fullscreen API failed; using fallback", e);
    }

    target.classList.toggle("swift-fs-fallback");
    document.body.classList.toggle("swift-fs-lock", target.classList.contains("swift-fs-fallback"));
    updateLabelsV60();
    forceResizeV60();
  }

  function updateLabelsV60() {
    const target = document.getElementById("tecMap") || document.querySelector(".map-card");
    const on = !!document.fullscreenElement || !!target?.classList.contains("swift-fs-fallback");
    const labels = on
      ? { top: "↙ Normal view", map: '<span class="swift-fs-icon">↙</span> Normal view' }
      : { top: "⛶ Heatmap fullscreen", map: '<span class="swift-fs-icon">⛶</span> Fullscreen' };
    const topBtn = q60("swiftHeatmapFullscreenTopBtn");
    if (topBtn) topBtn.textContent = labels.top;
    const mapBtn = q60("swiftHeatmapFullscreenBtn");
    if (mapBtn) mapBtn.innerHTML = labels.map;
  }

  function ensureTopButtonV60() {
    let topBtn = q60("swiftHeatmapFullscreenTopBtn");
    if (!topBtn) {
      const sliderRows = document.querySelectorAll(".slider-card .row.small, .slider-card .slider-row");
      const row = sliderRows[sliderRows.length - 1] || document.querySelector(".slider-card");
      if (!row) return;
      topBtn = document.createElement("button");
      topBtn.id = "swiftHeatmapFullscreenTopBtn";
      topBtn.type = "button";
      topBtn.textContent = "⛶ Heatmap fullscreen";
      topBtn.style.fontWeight = "900";
      topBtn.style.borderColor = "#60a5fa";
      topBtn.style.background = "#1d4ed8";
      topBtn.style.color = "white";
      row.insertBefore(topBtn, row.firstChild);
    }
    topBtn.onclick = toggleV60;

    const mapBtn = q60("swiftHeatmapFullscreenBtn");
    if (mapBtn) mapBtn.onclick = toggleV60;

    document.addEventListener("fullscreenchange", () => {
      updateLabelsV60();
      forceResizeV60();
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        const target = document.getElementById("tecMap") || document.querySelector(".map-card");
        if (target?.classList.contains("swift-fs-fallback")) {
          target.classList.remove("swift-fs-fallback");
          document.body.classList.remove("swift-fs-lock");
          updateLabelsV60();
          forceResizeV60();
        }
      }
    });
    updateLabelsV60();
  }

  function bootV60() {
    injectStyleV60();
    for (const delay of [100, 400, 1000, 1800]) {
      setTimeout(ensureTopButtonV60, delay);
    }
  }

  window.swiftToggleHeatmapFullscreen = toggleV60;
  readyV60(bootV60);
})();


/* =========================================================
 * SWIFT-TEC v6.1 forced fullscreen heatmap
 * Does not depend on browser Fullscreen API. It fixes .map-card to the viewport.
 * This avoids cases where requestFullscreen is blocked or appears to do nothing.
 * ========================================================= */
(function () {
  function readyV61(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }

  function q61(id) { return document.getElementById(id); }

  function injectStyleV61() {
    if (q61("swiftForcedFullscreenStyleV61")) return;
    const style = document.createElement("style");
    style.id = "swiftForcedFullscreenStyleV61";
    style.textContent = `
      body.swift-map-fs-on {
        overflow: hidden !important;
      }

      body.swift-map-fs-on .map-card {
        position: fixed !important;
        inset: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        min-height: 100vh !important;
        z-index: 2147483000 !important;
        margin: 0 !important;
        padding: 10px !important;
        border-radius: 0 !important;
        background: #020617 !important;
        display: flex !important;
        flex-direction: column !important;
        box-shadow: none !important;
      }

      body.swift-map-fs-on #tecMap {
        width: 100% !important;
        height: 100% !important;
        min-height: 0 !important;
        flex: 1 1 auto !important;
        border-radius: 12px !important;
        overflow: hidden !important;
      }

      body.swift-map-fs-on .leaflet-container {
        width: 100% !important;
        height: 100% !important;
      }

      body.swift-map-fs-on #swiftHeatmapFullscreenBtn {
        display: inline-flex !important;
        position: absolute !important;
        top: 18px !important;
        right: 18px !important;
        z-index: 2147483640 !important;
        background: rgba(185, 28, 28, .95) !important;
        border: 1px solid #fecaca !important;
        color: white !important;
      }

      #swiftHeatmapFullscreenTopBtn {
        display: inline-flex !important;
        align-items: center !important;
        gap: 4px !important;
        min-height: 24px !important;
        border-radius: 8px !important;
        padding: 4px 10px !important;
        border-color: #60a5fa !important;
        background: #1d4ed8 !important;
        color: white !important;
        font-weight: 900 !important;
        cursor: pointer !important;
      }

      #swiftHeatmapFullscreenTopBtn:hover {
        background: #2563eb !important;
      }

      #swiftHeatmapFullscreenBtn {
        position: absolute !important;
        top: 110px !important;
        right: 20px !important;
        z-index: 11000 !important;
        display: inline-flex !important;
        align-items: center !important;
        gap: 4px !important;
        border-radius: 10px !important;
        padding: 8px 11px !important;
        border: 1px solid #60a5fa !important;
        background: rgba(7,14,28,.94) !important;
        color: #eaf2ff !important;
        font-weight: 850 !important;
        cursor: pointer !important;
      }
    `;
    document.head.appendChild(style);
  }

  function forceMapResizeV61() {
    for (const delay of [0, 80, 180, 360, 700, 1200]) {
      setTimeout(() => {
        try { window.dispatchEvent(new Event("resize")); } catch {}
        try { window.requestDraw?.(); } catch {}
      }, delay);
    }
  }

  function updateLabelsV61() {
    const on = document.body.classList.contains("swift-map-fs-on");
    const top = q61("swiftHeatmapFullscreenTopBtn");
    if (top) top.textContent = on ? "↙ Exit fullscreen" : "⛶ Heatmap fullscreen";
    const map = q61("swiftHeatmapFullscreenBtn");
    if (map) map.innerHTML = on
      ? '<span class="swift-fs-icon">↙</span> Normal view'
      : '<span class="swift-fs-icon">⛶</span> Fullscreen';
  }

  function toggleForcedFullscreenV61() {
    document.body.classList.toggle("swift-map-fs-on");
    updateLabelsV61();
    forceMapResizeV61();
  }

  function ensureButtonsV61() {
    const sliderCard = document.querySelector(".slider-card");
    let topBtn = q61("swiftHeatmapFullscreenTopBtn");
    if (!topBtn && sliderCard) {
      const row = sliderCard.querySelector(".row.small") || sliderCard.querySelector(".slider-row") || sliderCard;
      topBtn = document.createElement("button");
      topBtn.id = "swiftHeatmapFullscreenTopBtn";
      topBtn.type = "button";
      topBtn.textContent = "⛶ Heatmap fullscreen";
      row.insertBefore(topBtn, row.firstChild);
    }
    if (topBtn) {
      topBtn.onclick = toggleForcedFullscreenV61;
      topBtn.disabled = false;
    }

    const tecMap = q61("tecMap");
    let mapBtn = q61("swiftHeatmapFullscreenBtn");
    if (!mapBtn && tecMap) {
      mapBtn = document.createElement("button");
      mapBtn.id = "swiftHeatmapFullscreenBtn";
      mapBtn.type = "button";
      mapBtn.innerHTML = '<span class="swift-fs-icon">⛶</span> Fullscreen';
      tecMap.appendChild(mapBtn);
    }
    if (mapBtn) {
      mapBtn.onclick = toggleForcedFullscreenV61;
      mapBtn.disabled = false;
    }

    updateLabelsV61();
  }

  function bootV61() {
    injectStyleV61();
    for (const delay of [50, 250, 700, 1400, 2400]) {
      setTimeout(ensureButtonsV61, delay);
    }

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && document.body.classList.contains("swift-map-fs-on")) {
        document.body.classList.remove("swift-map-fs-on");
        updateLabelsV61();
        forceMapResizeV61();
      }
    });
  }

  window.swiftForceHeatmapFullscreen = toggleForcedFullscreenV61;
  window.swiftToggleHeatmapFullscreen = toggleForcedFullscreenV61;
  readyV61(bootV61);
})();


/* =========================================================
 * SWIFT-TEC v8.16 source-aware forecast verification UI
 * NOAA: existing kp_performance.json
 * ISEE: forecast_verification.json using actual ISEE observations.
 * ========================================================= */
(function () {
  let failPerfV62 = null;
  let failSourceV62 = "";
  let failErrorV62 = "";

  function readyV62(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q62(id) { return document.getElementById(id); }
  function pct62(v) {
    const n = Number(v);
    return Number.isFinite(n) ? `${(n * 100).toFixed(1)}%` : "--";
  }
  function num62(v, d = 2) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(d) : "--";
  }
  function isIseeV62() {
    // v8.17: accuracy/verification display is independent from forecast TEC source.
    return String(q62("swiftV52MetricsSource")?.value || "noaa").toLowerCase() === "isee";
  }
  function verificationSwitchHtmlV824() {
    const isIsee = isIseeV62();
    return `<div class="swift-v62-source-switch">
      <span class="swift-v62-switch-label">Validation source</span>
      <button class="swift-v62-switch-btn ${!isIsee ? "active" : ""}"
              onclick="window.swiftSetVerificationSourceV824('noaa')">NOAA / Global</button>
      <button class="swift-v62-switch-btn ${isIsee ? "active" : ""}"
              onclick="window.swiftSetVerificationSourceV824('isee')">ISEE Japan</button>
    </div>`;
  }

  async function setVerificationSourceV824(source) {
    const v = String(source || "noaa").toLowerCase() === "isee" ? "isee" : "noaa";

    // Keep the original v8.17 selector in sync if it exists.
    const sel = q62("swiftV52MetricsSource");
    if (sel) sel.value = v;

    try { localStorage.setItem("swift_v52_metrics_source", v); } catch {}

    // Refresh the top accuracy dashboard when available.
    try {
      if (typeof window.swiftV52SetMetricsSource === "function") {
        await window.swiftV52SetMetricsSource(v);
        return;
      }
    } catch (e) {
      console.warn("metrics source switch failed; falling back to verification-only reload", e);
    }

    // Fallback: at least refresh this verification panel.
    failSourceV62 = "";
    await loadFailPerfV62(true);
  }

  function sourceInfoV62() {
    return isIseeV62()
      ? {
          key:"isee",
          url:"data/ai/isee_japan/forecast_verification.json",
          label:"ISEE Japan",
          sub:"Compare time-of-day mean + Kp-corrected forecasts with subsequently observed ISEE VTEC",
        }
      : {
          key:"global",
          url:"data/ai/kp_performance.json",
          label:"NOAA / Global",
          sub:"Inspect hit rates by TEC error threshold and Kp band to identify conditions with forecast errors",
        };
  }

  function injectStyleV62() {
    if (q62("swiftFailAnalysisStyleV62")) return;
    const st = document.createElement("style");
    st.id = "swiftFailAnalysisStyleV62";
    st.textContent = `
      .swift-v62-card {
        background: rgba(7, 14, 28, .98);
        border: 1px solid #1f355a;
        border-radius: 14px;
        padding: 10px;
        margin-top: 10px;
      }
      .swift-v62-title { font-size:13px;font-weight:900;color:#eaf2ff;margin-bottom:2px; }
      .swift-v62-sub { font-size:10px;color:#9fb0cc;margin-bottom:8px;line-height:1.45; }
      .swift-v62-source {
        display:inline-flex;align-items:center;gap:5px;border:1px solid #315a93;
        background:#081b37;border-radius:999px;padding:3px 8px;font-size:10px;color:#dbeafe;
      }
      .swift-v62-source-switch {
        display:flex;gap:6px;align-items:center;flex-wrap:wrap;
        margin:7px 0 8px;padding:6px;border:1px solid #1f355a;
        border-radius:11px;background:#061020;
      }
      .swift-v62-switch-label { font-size:10px;color:#9fb0cc;margin-right:2px; }
      .swift-v62-switch-btn {
        border-radius:999px;border:1px solid #334155;background:#0f172a;color:#cbd5e1;
        padding:5px 9px;font-size:10px;font-weight:850;cursor:pointer;
      }
      .swift-v62-switch-btn.active {
        border-color:#60a5fa;background:#1d4ed8;color:#fff;
        box-shadow:0 0 0 1px rgba(96,165,250,.18) inset;
      }
      .swift-v62-actions { display:flex; gap:6px; align-items:center; flex-wrap:wrap; margin:6px 0 8px; }
      .swift-v62-btn {
        border-radius:9px;border:1px solid #3b82f6;background:#1d4ed8;color:#fff;
        padding:6px 9px;font-size:10px;font-weight:800;cursor:pointer;
      }
      .swift-v62-btn.secondary { background:#0f172a;border-color:#334155; }
      .swift-v62-error { color:#fecaca;font-size:10px;line-height:1.45; }
      .swift-v62-kpis {
        display:grid;grid-template-columns:repeat(4,1fr);gap:7px;margin:8px 0 10px;
      }
      .swift-v62-kpi {
        border:1px solid #1f355a;border-radius:11px;background:#061020;padding:8px;
      }
      .swift-v62-kpi-label { color:#9fb0cc;font-size:9px; }
      .swift-v62-kpi-value { color:#f8fafc;font-weight:850;font-size:17px;margin-top:3px; }
      .swift-v62-grid {
        display:grid;grid-template-columns:minmax(300px,.9fr) minmax(420px,1.1fr);gap:10px;
      }
      .swift-v62-table { width:100%;border-collapse:collapse;font-size:10px; }
      .swift-v62-table th,.swift-v62-table td {
        border:1px solid #1f355a;padding:5px 6px;text-align:right;
      }
      .swift-v62-table th:first-child,.swift-v62-table td:first-child { text-align:left; }
      .swift-v62-table th { background:#0b1730;color:#bcd0ee; }
      .swift-v62-bad { color:#fecaca;font-weight:850; }
      .swift-v62-good { color:#bbf7d0;font-weight:850; }
      .swift-v62-barbox {
        width:100%;height:9px;background:#020617;border:1px solid #1f355a;border-radius:99px;overflow:hidden;
      }
      .swift-v62-bar { height:100%;background:#60a5fa;border-radius:99px; }
      .swift-v62-kp-row {
        display:grid;grid-template-columns:42px 1fr 56px 72px 72px;
        gap:5px;align-items:center;font-size:9.5px;color:#dbeafe;margin:5px 0;
      }
      .swift-v62-recent { max-height:210px;overflow:auto;margin-top:8px; }
      @media (max-width:980px) {
        .swift-v62-grid{grid-template-columns:1fr}
        .swift-v62-kpis{grid-template-columns:1fr 1fr}
        .swift-v62-kp-row{grid-template-columns:42px 1fr 50px 60px 64px}
        .swift-v62-kp-row .ncol{display:none}
      }
    `;
    document.head.appendChild(st);
  }

  async function fetchJsonRetryV62(url, tries = 3) {
    let lastErr = null;
    for (let i = 0; i < tries; i++) {
      try {
        const abs = new URL(url, window.location.href);
        abs.searchParams.set("_swift", `${Date.now()}_${i}`);
        const res = await fetch(abs.href, {
          cache:"no-store",
          credentials:"same-origin",
          headers:{ "Accept":"application/json" },
        });
        if (!res.ok) throw new Error(`HTTP ${res.status} ${abs.pathname}`);
        return await res.json();
      } catch (e) {
        lastErr = e;
        if (i + 1 < tries) await new Promise(r => setTimeout(r, 250 * (i + 1)));
      }
    }
    throw lastErr || new Error("JSON load failed");
  }

  async function loadFailPerfV62(force = false) {
    const info = sourceInfoV62();
    if (!force && failPerfV62 && failSourceV62 === info.key) {
      renderFailPanelV62();
      return failPerfV62;
    }

    failPerfV62 = null;
    failErrorV62 = "";
    failSourceV62 = info.key;
    renderFailPanelV62();

    try {
      failPerfV62 = await fetchJsonRetryV62(info.url, 3);
    } catch (e) {
      // NOAA performance is also loaded by the main Kp-AI loader.
      // Reuse it if the page/data deployment had a transient fetch failure.
      if (info.key === "global") {
        try {
          const cached = window.swiftGetKpAiPerformanceData?.("noaa");
          if (cached && typeof cached === "object") {
            failPerfV62 = cached;
          }
        } catch {}
      }

      if (!failPerfV62) {
        failErrorV62 = String(e?.message || e || "Loading failed");
        console.warn("forecast verification load failed", info.url, e);
      }
    }

    renderFailPanelV62();
    return failPerfV62;
  }

  function renderSummaryKpisV62() {
    const s = failPerfV62?.summary || {};
    const bias = Number(s.corrected_bias ?? s.bias);
    const mae = Number(s.corrected_mae ?? s.mae);
    const rmse = Number(s.corrected_rmse ?? s.rmse);
    const hit = Number(s.corrected_hit_rate ?? s.hit_rate);
    const n = Number(s.sample_count || 0);
    return `<div class="swift-v62-kpis">
      <div class="swift-v62-kpi"><div class="swift-v62-kpi-label">Observed−Forecast Bias</div><div class="swift-v62-kpi-value">${num62(bias)} TECU</div></div>
      <div class="swift-v62-kpi"><div class="swift-v62-kpi-label">MAE</div><div class="swift-v62-kpi-value">${num62(mae)} TECU</div></div>
      <div class="swift-v62-kpi"><div class="swift-v62-kpi-label">RMSE</div><div class="swift-v62-kpi-value">${num62(rmse)} TECU</div></div>
      <div class="swift-v62-kpi"><div class="swift-v62-kpi-label">±5 TECU Hit / N</div><div class="swift-v62-kpi-value">${pct62(hit)} / ${n || 0}</div></div>
    </div>`;
  }

  function renderThresholdTableV62() {
    const th = failPerfV62?.thresholds || failPerfV62?.summary?.thresholds || {};
    const keys = ["5","10","15","20"];
    return `<table class="swift-v62-table">
      <thead><tr><th>Threshold</th><th>Mean only</th><th>After Kp correction</th><th>Improvement</th><th>RMSE</th><th>N</th></tr></thead>
      <tbody>${keys.map(k => {
        const r=th[k]||{};
        const raw=Number(r.raw_hit_rate), corr=Number(r.corrected_hit_rate);
        const imp=Number.isFinite(raw)&&Number.isFinite(corr)?corr-raw:NaN;
        const cls=Number.isFinite(imp)&&imp<0?"swift-v62-bad":"swift-v62-good";
        return `<tr>
          <td>±${k} TECU</td><td>${pct62(raw)}</td><td><b>${pct62(corr)}</b></td>
          <td class="${cls}">${Number.isFinite(imp)?(imp>=0?"+":"")+(imp*100).toFixed(1)+"pt":"--"}</td>
          <td>${num62(r.corrected_rmse)}</td><td>${r.sample_count||0}</td>
        </tr>`;
      }).join("")}</tbody>
    </table>`;
  }

  function renderKpHitRateV62() {
    // v8.20:
    // Long-term Kp hit rate uses the lightweight 365-day N/Hit archive.
    // Bias/MAE/RMSE below continue to use the normal short-window kp_bins.
    const bins = failPerfV62?.kp_bins_1y_hit || failPerfV62?.kp_bins || {};
    const arc = failPerfV62?.kp_hit_archive || {};
    const keys=["0-2","2-3","3-4","4-5","5-6","6-7","7+"];

    const rows=keys.map(k=>{
      const r=bins[k]||{};
      const t=r.thresholds?.["5"]||r;
      return {
        k,
        hit:Number(t.corrected_hit_rate),
        raw:Number(t.raw_hit_rate),
        n:Number(t.sample_count ?? r.sample_count ?? 0),
      };
    });

    const days=Number(arc.window_days||365);
    const totalN=Number(arc.sample_count||rows.reduce((a,r)=>a+(r.n||0),0));
    const first=arc.first_date_utc||"";
    const last=arc.last_date_utc||"";
    const range=(first&&last)?` / ${first}〜${last}`:"";

    return `<div>
      <div class="swift-v62-sub">
        Hit rate within ±5 TECU by KpF. Past ${days} days; all valid grid-cell cases stored as N/Hit counts${range} / Total N=${totalN||0}.
      </div>
      ${rows.map(r=>`<div class="swift-v62-kp-row">
        <div>Kp ${r.k}</div>
        <div class="swift-v62-barbox"><div class="swift-v62-bar" style="width:${Math.max(0,Math.min(100,(r.hit||0)*100)).toFixed(1)}%"></div></div>
        <div>${pct62(r.hit)}</div>
        <div>raw ${pct62(r.raw)}</div>
        <div>N=${r.n}</div>
      </div>`).join("")}
    </div>`;
  }

  function renderKpErrorV62() {
    const bins=failPerfV62?.kp_bins||{};
    const keys=["0-2","2-3","3-4","4-5","5-6","6-7","7+"];
    const rows=keys.map(k=>{
      const r=bins[k]||{};
      const t=r.thresholds?.["5"]||r;
      return {
        k,
        bias:Number(r.corrected_bias ?? t.corrected_bias),
        mae:Number(r.corrected_mae ?? t.corrected_mae),
        rmse:Number(r.corrected_rmse ?? t.corrected_rmse),
        n:Number(r.sample_count ?? t.sample_count ?? 0),
      };
    });

    return `<table class="swift-v62-table">
      <thead><tr><th>KpF</th><th>Bias</th><th>MAE</th><th>RMSE</th><th>N</th></tr></thead>
      <tbody>${rows.map(r=>`<tr>
        <td>Kp ${r.k}</td>
        <td>${num62(r.bias)}</td>
        <td>${num62(r.mae)}</td>
        <td>${num62(r.rmse)}</td>
        <td>${r.n}</td>
      </tr>`).join("")}</tbody>
    </table>`;
  }

  function worstKpTextV62() {
    const bins=failPerfV62?.kp_bins||{};
    let worst=null;
    for (const [k,r] of Object.entries(bins)) {
      const t=r.thresholds?.["5"]||r;
      const n=Number(t.sample_count ?? r.sample_count ?? 0);
      const hit=Number(t.corrected_hit_rate);
      if (n<=0 || !Number.isFinite(hit)) continue;
      if (!worst || hit<worst.hit) {
        worst={k,hit,n,rmse:Number(t.corrected_rmse ?? r.corrected_rmse)};
      }
    }
    if (!worst) return "Insufficient hit-rate data by Kp band.";
    return `Kp band with the lowest current hit rate: Kp ${worst.k} / Hit ${pct62(worst.hit)} / RMSE ${num62(worst.rmse)} / N=${worst.n}`;
  }

  function renderRecentV62() {
    if (!isIseeV62()) return "";
    const rows = Array.isArray(failPerfV62?.recent) ? failPerfV62.recent.slice(-12).reverse() : [];
    if (!rows.length) return "";
    return `<div style="margin-top:10px;">
      <div class="swift-v62-title">Recent Differences from Observed ISEE</div>
      <div class="swift-v62-recent">
        <table class="swift-v62-table">
          <thead><tr><th>UTC</th><th>Kp</th><th>Observed mean</th><th>Forecast mean</th><th>Bias</th><th>MAE</th><th>RMSE</th></tr></thead>
          <tbody>${rows.map(r=>`<tr>
            <td>${String(r.time_utc||"").replace("T"," ").slice(0,16)}</td>
            <td>${num62(r.kp,1)}</td>
            <td>${num62(r.observed_mean_tecu)}</td>
            <td>${num62(r.forecast_mean_tecu)}</td>
            <td>${num62(r.bias_tecu)}</td>
            <td>${num62(r.mae_tecu)}</td>
            <td>${num62(r.rmse_tecu)}</td>
          </tr>`).join("")}</tbody>
        </table>
      </div>
    </div>`;
  }

  function worstKpTextV62() {
    const bins=failPerfV62?.kp_bins||{};
    let worst=null;
    for (const [k,r] of Object.entries(bins)) {
      const n=Number(r.sample_count ?? r.thresholds?.["5"]?.sample_count ?? 0);
      const rmse=Number(r.corrected_rmse ?? r.thresholds?.["5"]?.corrected_rmse);
      if (n<=0 || !Number.isFinite(rmse)) continue;
      if (!worst || rmse>worst.rmse) worst={k,n,rmse,bias:r.corrected_bias};
    }
    if (!worst) return "Insufficient observation validation data by Kp band.";
    return `Kp band with the highest current RMSE: Kp ${worst.k} / RMSE ${num62(worst.rmse)} TECU / Bias ${num62(worst.bias)} / N=${worst.n}`;
  }

  function ensureFailPanelV62() {
    const main=q62("swiftAccuracyMain");
    if (!main || q62("swiftFailureAnalysisV62")) return null;
    const panel=document.createElement("div");
    panel.id="swiftFailureAnalysisV62";
    panel.className="swift-v62-card";
    main.appendChild(panel);
    return panel;
  }

  function renderFailPanelV62() {
    const panel=ensureFailPanelV62();
    if (!panel) return;
    const info=sourceInfoV62();

    if (!failPerfV62) {
      panel.innerHTML=`<div class="swift-v62-title">Observation Differences / Forecast Errors by Kp <span class="swift-v62-source">${info.label}</span></div>
        <div class="swift-v62-sub">${info.sub}</div>
        ${verificationSwitchHtmlV824()}
        <div class="swift-v62-actions">
          <button class="swift-v62-btn secondary" onclick="window.swiftLoadFailureAnalysis(true)">Reload</button>
          <button class="swift-v62-btn" onclick="window.swiftExportAccuracyExcelV821()">Export validation to Excel</button>
        </div>
        <div class="swift-v62-error">
          Loading failed${failErrorV62 ? `: ${failErrorV62}` : ""}<br>
          ${isIseeV62()
            ? "If ISEE validation JSON is missing, run Update ISEE Japan VTEC and AI."
            : "A temporary Pages deployment delay may cause this message. Try reloading."}
        </div>`;
      return;
    }

    const s=failPerfV62.summary||{};
    const latest = s.latest_isee_time_utc ? ` / Latest ISEE=${s.latest_isee_time_utc}` : "";
    const note = failPerfV62.verification_note ? `<div class="swift-v62-sub">${failPerfV62.verification_note}</div>` : "";

    panel.innerHTML=`<div class="swift-v62-title">Observation Differences / Forecast Errors by Kp <span class="swift-v62-source">${info.label}</span></div>
      <div class="swift-v62-sub">${info.sub}${latest}</div>
      ${verificationSwitchHtmlV824()}
      <div class="swift-v62-actions">
        <button class="swift-v62-btn secondary" onclick="window.swiftLoadFailureAnalysis(true)">Reload</button>
        <button class="swift-v62-btn" onclick="window.swiftExportAccuracyExcelV821()">Export NOAA + ISEE validation to Excel</button>
      </div>
      ${renderSummaryKpisV62()}
      <div class="swift-v62-grid">
        <div>
          <div class="swift-v62-title">Hit Rate by Error Threshold</div>
          ${renderThresholdTableV62()}
        </div>
        <div>
          <div class="swift-v62-title">Hit Rate by Kp (past year / all cases / ±5 TECU)</div>
          ${renderKpHitRateV62()}
          <div class="swift-v62-sub" style="margin-top:8px;">${worstKpTextV62()}</div>
        </div>
      </div>
      <div style="margin-top:10px;">
        <div class="swift-v62-title">Forecast Error by Kp</div>
        <div class="swift-v62-sub">Bias / MAE / RMSE supplement the hit rates shown above.</div>
        ${renderKpErrorV62()}
      </div>
      ${renderRecentV62()}
      ${note}`;
  }


  function loadSheetJsV821() {
    return new Promise((resolve, reject) => {
      if (window.XLSX) return resolve();
      const urls = [
        "https://cdn.jsdelivr.net/npm/xlsx@0.18.5/dist/xlsx.full.min.js",
        "https://unpkg.com/xlsx@0.18.5/dist/xlsx.full.min.js",
      ];
      let i = 0;
      const next = () => {
        if (window.XLSX) return resolve();
        if (i >= urls.length) return reject(new Error("SheetJS failed to load."));
        const s = document.createElement("script");
        s.src = urls[i++];
        s.async = true;
        s.onload = () => window.XLSX ? resolve() : next();
        s.onerror = next;
        document.head.appendChild(s);
      };
      next();
    });
  }

  function aggregateHitArchiveV821(archive) {
    const keys=["0-2","2-3","3-4","4-5","5-6","6-7","7+"];
    const totals=Object.fromEntries(keys.map(k=>[k,{n:0,r:0,c:0}]));
    for (const d of (archive?.days || [])) {
      for (const k of keys) {
        const x=d?.b?.[k] || {};
        totals[k].n += Number(x.n || 0);
        totals[k].r += Number(x.r || 0);
        totals[k].c += Number(x.c || 0);
      }
    }
    return Object.fromEntries(keys.map(k=>{
      const x=totals[k], n=x.n;
      return [k,{
        kp_bin:k,
        sample_count:n,
        raw_hit_count:x.r,
        corrected_hit_count:x.c,
        raw_hit_rate:n?x.r/n:null,
        corrected_hit_rate:n?x.c/n:null,
        threshold_tecu:Number(archive?.threshold_tecu || 5),
      }];
    }));
  }

  function hitBinsV821(doc, archive) {
    if (doc?.kp_bins_1y_hit && Object.keys(doc.kp_bins_1y_hit).length) return doc.kp_bins_1y_hit;
    if (archive?.days?.length) return aggregateHitArchiveV821(archive);
    return doc?.kp_bins || {};
  }

  function kpHitRowsV821(doc, archive) {
    const bins=hitBinsV821(doc, archive);
    const keys=["0-2","2-3","3-4","4-5","5-6","6-7","7+"];
    return keys.map(k=>{
      const r=bins?.[k] || {};
      const t=r?.thresholds?.["5"] || r;
      const raw=Number(t.raw_hit_rate);
      const corr=Number(t.corrected_hit_rate);
      return {
        Kp_bin:k,
        threshold_TECU:Number(t.threshold_tecu ?? r.threshold_tecu ?? 5),
        raw_hit_rate_pct:Number.isFinite(raw)?raw*100:"",
        corrected_hit_rate_pct:Number.isFinite(corr)?corr*100:"",
        improvement_pt:Number.isFinite(raw)&&Number.isFinite(corr)?(corr-raw)*100:"",
        sample_count:Number(t.sample_count ?? r.sample_count ?? 0),
        raw_hit_count:Number(t.raw_hit_count ?? r.raw_hit_count ?? 0),
        corrected_hit_count:Number(t.corrected_hit_count ?? r.corrected_hit_count ?? 0),
      };
    });
  }

  function kpErrorRowsV821(doc) {
    const bins=doc?.kp_bins || {};
    const keys=["0-2","2-3","3-4","4-5","5-6","6-7","7+"];
    return keys.map(k=>{
      const r=bins?.[k] || {};
      const t=r?.thresholds?.["5"] || r;
      return {
        Kp_bin:k,
        Bias_TECU:Number.isFinite(Number(r.corrected_bias ?? t.corrected_bias))?Number(r.corrected_bias ?? t.corrected_bias):"",
        MAE_TECU:Number.isFinite(Number(r.corrected_mae ?? t.corrected_mae))?Number(r.corrected_mae ?? t.corrected_mae):"",
        RMSE_TECU:Number.isFinite(Number(r.corrected_rmse ?? t.corrected_rmse))?Number(r.corrected_rmse ?? t.corrected_rmse):"",
        sample_count:Number(r.sample_count ?? t.sample_count ?? 0),
      };
    });
  }

  function thresholdRowsV821(doc) {
    const th=doc?.thresholds || doc?.summary?.thresholds || {};
    return ["5","10","15","20"].map(k=>{
      const r=th?.[k] || {};
      const raw=Number(r.raw_hit_rate), corr=Number(r.corrected_hit_rate);
      return {
        threshold_TECU:Number(k),
        raw_hit_rate_pct:Number.isFinite(raw)?raw*100:"",
        corrected_hit_rate_pct:Number.isFinite(corr)?corr*100:"",
        improvement_pt:Number.isFinite(raw)&&Number.isFinite(corr)?(corr-raw)*100:"",
        Bias_TECU:Number.isFinite(Number(r.corrected_bias))?Number(r.corrected_bias):"",
        MAE_TECU:Number.isFinite(Number(r.corrected_mae))?Number(r.corrected_mae):"",
        RMSE_TECU:Number.isFinite(Number(r.corrected_rmse))?Number(r.corrected_rmse):"",
        sample_count:Number(r.sample_count || 0),
      };
    });
  }

  function summaryRowsV821(doc, sourceName) {
    const s=doc?.summary || {};
    const arc=doc?.kp_hit_archive || {};
    return [
      ["source", sourceName],
      ["updated_utc", doc?.updated_utc || ""],
      ["model_rule", doc?.model_rule || doc?.forecast_model || ""],
      ["verification_note", doc?.verification_note || ""],
      ["Bias_TECU", Number.isFinite(Number(s.corrected_bias ?? s.bias))?Number(s.corrected_bias ?? s.bias):""],
      ["MAE_TECU", Number.isFinite(Number(s.corrected_mae ?? s.mae))?Number(s.corrected_mae ?? s.mae):""],
      ["RMSE_TECU", Number.isFinite(Number(s.corrected_rmse ?? s.rmse))?Number(s.corrected_rmse ?? s.rmse):""],
      ["sample_count", Number(s.sample_count || 0)],
      ["1y_hit_window_days", Number(arc.window_days || 365)],
      ["1y_hit_first_date", arc.first_date_utc || ""],
      ["1y_hit_last_date", arc.last_date_utc || ""],
      ["1y_hit_sample_count", Number(arc.sample_count || 0)],
    ];
  }

  function dailyHitRowsV821(archive) {
    const out=[];
    const keys=["0-2","2-3","3-4","4-5","5-6","6-7","7+"];
    for (const d of (archive?.days || [])) {
      for (const k of keys) {
        const x=d?.b?.[k] || {};
        const n=Number(x.n || 0), r=Number(x.r || 0), c=Number(x.c || 0);
        if (!n) continue;
        out.push({
          date_utc:d.d || "",
          Kp_bin:k,
          sample_count:n,
          raw_hit_count:r,
          corrected_hit_count:c,
          raw_hit_rate_pct:n?r/n*100:"",
          corrected_hit_rate_pct:n?c/n*100:"",
        });
      }
    }
    return out;
  }

  function recentRowsV821(doc) {
    return (doc?.recent || []).map(r=>({
      time_utc:r.time_utc || "",
      Kp:Number.isFinite(Number(r.kp))?Number(r.kp):"",
      observed_mean_TECU:Number.isFinite(Number(r.observed_mean_tecu))?Number(r.observed_mean_tecu):"",
      forecast_mean_TECU:Number.isFinite(Number(r.forecast_mean_tecu))?Number(r.forecast_mean_tecu):"",
      Bias_TECU:Number.isFinite(Number(r.bias_tecu))?Number(r.bias_tecu):"",
      MAE_TECU:Number.isFinite(Number(r.mae_tecu))?Number(r.mae_tecu):"",
      RMSE_TECU:Number.isFinite(Number(r.rmse_tecu))?Number(r.rmse_tecu):"",
      history_days:Number(r.history_days || 0),
      sample_count:Number(r.sample_count || 0),
    }));
  }

  function appendSheetV821(wb, name, data, aoa=false) {
    const safe=String(name).slice(0,31);
    const ws=aoa ? XLSX.utils.aoa_to_sheet(data) : XLSX.utils.json_to_sheet(data);
    XLSX.utils.book_append_sheet(wb, ws, safe);
  }

  async function optionalJsonV821(url) {
    try { return await fetchJsonRetryV62(url, 2); }
    catch { return null; }
  }

  async function exportAccuracyExcelV821() {
    try {
      await loadSheetJsV821();

      const [
        noaaPerf,noaaArchive,
        iseeVerify,iseeArchive
      ] = await Promise.all([
        optionalJsonV821("data/ai/kp_performance.json"),
        optionalJsonV821("data/ai/kp_hit_archive_1y.json"),
        optionalJsonV821("data/ai/isee_japan/forecast_verification.json"),
        optionalJsonV821("data/ai/isee_japan/kp_hit_archive_1y.json"),
      ]);

      if (!noaaPerf && !iseeVerify) {
        throw new Error("Could not fetch either NOAA or ISEE validation data.");
      }

      const wb=XLSX.utils.book_new();
      appendSheetV821(wb,"Info",[
        ["item","value"],
        ["generated_utc",new Date().toISOString()],
        ["NOAA_available",!!noaaPerf],
        ["NOAA_1y_hit_archive",!!noaaArchive],
        ["ISEE_available",!!iseeVerify],
        ["ISEE_1y_hit_archive",!!iseeArchive],
        ["note","Kp Hit sheets use the lightweight 365-day N/Hit archive when available. Error sheets use recent detailed verification."],
      ],true);

      if (noaaPerf) {
        appendSheetV821(wb,"Summary_NOAA",summaryRowsV821(noaaPerf,"NOAA / Global"),true);
        appendSheetV821(wb,"Threshold_NOAA",thresholdRowsV821(noaaPerf));
        appendSheetV821(wb,"Kp_Hit_NOAA",kpHitRowsV821(noaaPerf,noaaArchive));
        appendSheetV821(wb,"Kp_Error_NOAA",kpErrorRowsV821(noaaPerf));
        if (noaaArchive?.days?.length) {
          appendSheetV821(wb,"Kp_Hit_Daily_NOAA",dailyHitRowsV821(noaaArchive));
        }
      }

      if (iseeVerify) {
        appendSheetV821(wb,"Summary_ISEE",summaryRowsV821(iseeVerify,"ISEE Japan"),true);
        appendSheetV821(wb,"Threshold_ISEE",thresholdRowsV821(iseeVerify));
        appendSheetV821(wb,"Kp_Hit_ISEE",kpHitRowsV821(iseeVerify,iseeArchive));
        appendSheetV821(wb,"Kp_Error_ISEE",kpErrorRowsV821(iseeVerify));
        const recent=recentRowsV821(iseeVerify);
        if (recent.length) appendSheetV821(wb,"ISEE_Recent",recent);
        if (iseeArchive?.days?.length) {
          appendSheetV821(wb,"Kp_Hit_Daily_ISEE",dailyHitRowsV821(iseeArchive));
        }
      }

      // Side-by-side comparison sheet, useful for making an Excel chart.
      const nh=kpHitRowsV821(noaaPerf||{},noaaArchive);
      const ih=kpHitRowsV821(iseeVerify||{},iseeArchive);
      const compare=["0-2","2-3","3-4","4-5","5-6","6-7","7+"].map((k,i)=>({
        Kp_bin:k,
        NOAA_hit_rate_pct:nh[i]?.corrected_hit_rate_pct ?? "",
        ISEE_hit_rate_pct:ih[i]?.corrected_hit_rate_pct ?? "",
        NOAA_N:nh[i]?.sample_count ?? 0,
        ISEE_N:ih[i]?.sample_count ?? 0,
      }));
      appendSheetV821(wb,"Kp_Hit_Compare",compare);

      const dt=new Date().toISOString().slice(0,10).replaceAll("-","");
      XLSX.writeFile(wb,`swifttec_accuracy_NOAA_ISEE_${dt}.xlsx`);
    } catch (e) {
      console.error(e);
      alert("Validation Excel export failed: "+e.message);
    }
  }

  window.swiftExportAccuracyExcelV821 = exportAccuracyExcelV821;

  function ensureTopMetricsSelectorV824() {
    if (q62("swiftV52MetricsSource")) return;
    const head = document.querySelector(".swift-v52-head-actions");
    if (!head) return;

    const wrap = document.createElement("span");
    wrap.innerHTML = `
      <span style="font-size:10px;color:#9fb0cc;margin-right:4px;">Validation source</span>
      <select id="swiftV52MetricsSource" class="swift-v52-select" style="width:130px;">
        <option value="noaa">NOAA / Global</option>
        <option value="isee">ISEE Japan</option>
      </select>`;
    head.prepend(wrap);

    const sel = q62("swiftV52MetricsSource");
    try {
      sel.value = localStorage.getItem("swift_v52_metrics_source") === "isee" ? "isee" : "noaa";
    } catch {
      sel.value = "noaa";
    }
    sel.addEventListener("change", () => setVerificationSourceV824(sel.value));
  }

  function bootV62() {
    injectStyleV62();
    ensureTopMetricsSelectorV824();
    for (const delay of [800,1500,2600]) {
      setTimeout(()=>{
        ensureTopMetricsSelectorV824();
        ensureFailPanelV62();
        loadFailPerfV62(false);
      },delay);
    }
  }

  window.swiftLoadFailureAnalysis = loadFailPerfV62;
  window.swiftSetVerificationSourceV824 = setVerificationSourceV824;
  readyV62(bootV62);
})();


/* =========================================================
 * SWIFT-TEC v6.3 map focus controls
 * Keeps timeline slider and playback controls visible in map-focus mode.
 * ========================================================= */
(function () {
  function readyV63(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q63(id) { return document.getElementById(id); }

  function forceResizeV63() {
    for (const delay of [0, 80, 180, 360, 800]) {
      setTimeout(() => {
        try { window.dispatchEvent(new Event("resize")); } catch {}
        try { window.requestDraw?.(); } catch {}
      }, delay);
    }
  }

  function updateFocusButtonV63() {
    const on = document.documentElement.classList.contains("swift-map-focus");
    const b = q63("swiftMapFocusButton");
    if (b) {
      b.textContent = on ? "↙ Normal view" : "⛶ Expand map";
      b.onclick = on ? window.swiftExitMapFocusMode : window.swiftEnterMapFocusMode;
    }
  }

  function patchFocusFunctionsV63() {
    const oldEnter = window.swiftEnterMapFocusMode;
    const oldExit = window.swiftExitMapFocusMode;
    const oldToggle = window.swiftToggleMapFocusMode;

    window.swiftEnterMapFocusMode = function () {
      if (typeof oldEnter === "function") oldEnter();
      else document.documentElement.classList.add("swift-map-focus");
      updateFocusButtonV63();
      forceResizeV63();
    };

    window.swiftExitMapFocusMode = function () {
      if (typeof oldExit === "function") oldExit();
      else document.documentElement.classList.remove("swift-map-focus");
      updateFocusButtonV63();
      forceResizeV63();
    };

    window.swiftToggleMapFocusMode = function () {
      if (typeof oldToggle === "function") oldToggle();
      else document.documentElement.classList.toggle("swift-map-focus");
      updateFocusButtonV63();
      forceResizeV63();
    };
  }

  function bootV63() {
    patchFocusFunctionsV63();
    updateFocusButtonV63();

    const slider = q63("timeSlider");
    if (slider) {
      slider.addEventListener("input", () => {
        if (document.documentElement.classList.contains("swift-map-focus")) forceResizeV63();
      });
    }

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        setTimeout(updateFocusButtonV63, 0);
      }
    });
  }

  readyV63(bootV63);
})();


/* =========================================================
 * SWIFT-TEC v6.4 persistent timeline dock + GNSS load helper
 * - Shows a floating timeline dock when forecast heatmap exists or map focus is on.
 * - Timeline dock keeps slider/play/stop/speed usable even if the original slider-card is hidden.
 * - GNSS load uses local data/gnss first, then CelesTrak live fallback in the core loader.
 * ========================================================= */
(function () {
  function readyV64(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }

  function q64(id) { return document.getElementById(id); }

  function injectStyleV64() {
    if (q64("swiftTimelineDockStyleV64")) return;
    const st = document.createElement("style");
    st.id = "swiftTimelineDockStyleV64";
    st.textContent = `
      #swiftTimelineDockV64 {
        position: fixed;
        left: 50%;
        bottom: 12px;
        transform: translateX(-50%);
        width: min(1180px, calc(100vw - 28px));
        z-index: 2147483642;
        display: none;
        flex-direction: column;
        gap: 6px;
        padding: 8px 10px;
        border: 1px solid rgba(96,165,250,.90);
        border-radius: 14px;
        background: rgba(3, 7, 18, .95);
        color: #eaf2ff;
        box-shadow: 0 18px 44px rgba(0,0,0,.58);
        backdrop-filter: blur(9px);
        font-size: 11px;
      }
      #swiftTimelineDockV64.swift-show {
        display: flex !important;
      }
      .swift-v64-timeline-row {
        display: flex;
        align-items: center;
        gap: 8px;
        min-width: 0;
        flex-wrap: nowrap;
      }
      #swiftTimelineSliderV64 {
        flex: 1 1 auto;
        min-width: 280px;
        accent-color: #60a5fa;
      }
      #swiftTimelineDockV64 button,
      #swiftTimelineDockV64 select {
        min-height: 24px;
        border-radius: 8px;
        border: 1px solid #334155;
        background: #0f172a;
        color: #dbeafe;
        padding: 3px 8px;
        font-size: 11px;
      }
      #swiftTimelineDockV64 button {
        cursor: pointer;
        font-weight: 750;
      }
      #swiftTimelineDockV64 button.primary {
        background: #1d4ed8;
        border-color: #60a5fa;
        color: #fff;
      }
      #swiftTimelineDockV64 button.danger {
        background: #7f1d1d;
        border-color: #fecaca;
        color: #fff;
      }
      .swift-v64-label {
        white-space: nowrap;
        color: #c8d8f2;
      }
      .swift-v64-muted {
        color: #8ba0c2;
        font-size: 10px;
      }
      html.swift-map-focus #swiftTimelineDockV64 {
        display: flex !important;
      }
      html.swift-map-focus .slider-card {
        display: none !important;
      }
      html.swift-map-focus .map-card {
        padding-bottom: 78px !important;
      }
      #swiftGnssLoadStatusV64 {
        margin-top: 6px;
        font-size: 10px;
        color: #9fb0cc;
        line-height: 1.35;
      }
      @media (max-width: 760px) {
        #swiftTimelineDockV64 {
          width: calc(100vw - 16px);
          bottom: 8px;
          padding: 7px;
          max-height: 180px;
          overflow: auto;
        }
        .swift-v64-timeline-row {
          flex-wrap: wrap;
        }
        #swiftTimelineSliderV64 {
          min-width: 160px;
        }
      }
    `;
    document.head.appendChild(st);
  }

  function forceResizeV64() {
    for (const delay of [0, 80, 180, 360, 800]) {
      setTimeout(() => {
        try { window.dispatchEvent(new Event("resize")); } catch {}
        try { window.requestDraw?.(); } catch {}
      }, delay);
    }
  }

  function hasForecastV64() {
    const slider = q64("timeSlider");
    const max = Number(slider?.max || 0);
    const utc = String(q64("utcLabel")?.textContent || "");
    if (max > 0 && utc && !utc.includes("--")) return true;
    try {
      if (typeof gForecastTimes !== "undefined" && Array.isArray(gForecastTimes) && gForecastTimes.length > 0) return true;
    } catch {}
    return false;
  }

  function nativeSliderVisibleV64() {
    const card = document.querySelector(".slider-card");
    if (!card) return false;
    const r = card.getBoundingClientRect();
    const style = getComputedStyle(card);
    if (style.display === "none" || style.visibility === "hidden" || Number(style.opacity) === 0) return false;
    return r.width > 50 && r.height > 20 && r.bottom > 0 && r.top < window.innerHeight;
  }

  function ensureDockV64() {
    if (q64("swiftTimelineDockV64")) return q64("swiftTimelineDockV64");
    const dock = document.createElement("div");
    dock.id = "swiftTimelineDockV64";
    dock.innerHTML = `
      <div class="swift-v64-timeline-row">
        <button class="danger" type="button" id="swiftV64ExitFocusBtn">↙ Normal view</button>
        <span class="swift-v64-label">Time</span>
        <input id="swiftTimelineSliderV64" type="range" min="0" max="192" value="0">
        <span id="swiftTimelineFrameV64" class="swift-v64-label">frame --</span>
        <span id="swiftTimelineUtcV64" class="swift-v64-label">UTC: --</span>
        <span id="swiftTimelineKpV64" class="swift-v64-label">KpF=-- / KpB=--</span>
      </div>
      <div class="swift-v64-timeline-row">
        <button class="primary" type="button" id="swiftV64PlayBtn">▶ Play</button>
        <button type="button" id="swiftV64StopBtn">⏸ Stop</button>
        <span class="swift-v64-muted">Speed</span>
        <select id="swiftV64SpeedSelect">
          <option value="1">x1</option>
          <option value="2">x2</option>
          <option value="4">x4</option>
        </select>
        <span class="swift-v64-muted">Display</span>
        <select id="swiftV64MapModeSelect"></select>
        <button type="button" id="swiftV64HideDockBtn">Hide bottom bar</button>
      </div>
    `;
    document.body.appendChild(dock);

    q64("swiftTimelineSliderV64").addEventListener("input", () => {
      const native = q64("timeSlider");
      const v = q64("swiftTimelineSliderV64").value;
      if (native) {
        native.value = v;
        try { window.onSliderChange?.(); } catch {}
      }
      syncDockV64(true);
      forceResizeV64();
    });

    q64("swiftV64PlayBtn").onclick = () => {
      try { window.playArchiveMovie?.(); } catch {}
      showDockV64(true, true);
    };
    q64("swiftV64StopBtn").onclick = () => {
      try { window.stopArchiveMovie?.(); } catch {}
      showDockV64(true, true);
    };
    q64("swiftV64ExitFocusBtn").onclick = () => {
      try { window.swiftExitMapFocusMode?.(); } catch {}
      document.documentElement.classList.remove("swift-map-focus");
      showDockV64(hasForecastV64() && !nativeSliderVisibleV64(), true);
      forceResizeV64();
    };
    q64("swiftV64HideDockBtn").onclick = () => {
      dock.dataset.userHidden = "1";
      if (!document.documentElement.classList.contains("swift-map-focus")) showDockV64(false, true);
    };
    q64("swiftV64SpeedSelect").onchange = () => {
      const native = q64("movieSpeedSelect");
      if (native) native.value = q64("swiftV64SpeedSelect").value;
    };
    q64("swiftV64MapModeSelect").onchange = () => {
      const native = q64("mapModeSelect");
      if (native) {
        native.value = q64("swiftV64MapModeSelect").value;
        try { window.changeMapMode?.(); } catch {}
      }
      forceResizeV64();
    };

    return dock;
  }

  function populateMapModeV64() {
    const native = q64("mapModeSelect");
    const mini = q64("swiftV64MapModeSelect");
    if (!native || !mini || mini.options.length) return;
    for (const opt of native.options) {
      const o = document.createElement("option");
      o.value = opt.value;
      o.textContent = opt.textContent;
      mini.appendChild(o);
    }
  }

  function syncDockV64(keepUserValue = false) {
    ensureDockV64();
    populateMapModeV64();

    const nativeSlider = q64("timeSlider");
    const miniSlider = q64("swiftTimelineSliderV64");
    if (nativeSlider && miniSlider) {
      miniSlider.min = nativeSlider.min || "0";
      miniSlider.max = nativeSlider.max || "192";
      if (!keepUserValue) miniSlider.value = nativeSlider.value || "0";
    }

    const frame = q64("swiftTimelineFrameV64");
    if (frame && nativeSlider) frame.textContent = `frame ${nativeSlider.value || "0"} / ${nativeSlider.max || "--"}`;

    const utc = q64("swiftTimelineUtcV64");
    if (utc) utc.textContent = q64("utcLabel")?.textContent || "UTC: --";

    const kp = q64("swiftTimelineKpV64");
    if (kp) kp.textContent = q64("kpNowLabel")?.textContent || "KpF=-- / KpB=--";

    const nativeSpeed = q64("movieSpeedSelect");
    const miniSpeed = q64("swiftV64SpeedSelect");
    if (nativeSpeed && miniSpeed) miniSpeed.value = nativeSpeed.value || "1";

    const nativeMode = q64("mapModeSelect");
    const miniMode = q64("swiftV64MapModeSelect");
    if (nativeMode && miniMode) miniMode.value = nativeMode.value || "tec";
  }

  function showDockV64(show, force = false) {
    const dock = ensureDockV64();
    if (!force && dock.dataset.userHidden === "1" && !document.documentElement.classList.contains("swift-map-focus")) return;
    dock.classList.toggle("swift-show", !!show);
    if (show) syncDockV64();
  }

  function autoVisibilityV64() {
    const focus = document.documentElement.classList.contains("swift-map-focus");
    const forecast = hasForecastV64();
    const nativeVisible = nativeSliderVisibleV64();

    if (focus) {
      showDockV64(true, true);
      return;
    }

    if (forecast && !nativeVisible) {
      showDockV64(true);
    } else {
      showDockV64(false, true);
    }
  }

  function patchFocusFunctionsV64() {
    const oldEnter = window.swiftEnterMapFocusMode;
    const oldExit = window.swiftExitMapFocusMode;

    window.swiftEnterMapFocusMode = function () {
      if (typeof oldEnter === "function") oldEnter();
      else document.documentElement.classList.add("swift-map-focus");
      showDockV64(true, true);
      forceResizeV64();
    };

    window.swiftExitMapFocusMode = function () {
      if (typeof oldExit === "function") oldExit();
      else document.documentElement.classList.remove("swift-map-focus");
      autoVisibilityV64();
      forceResizeV64();
    };
  }

  function patchGnssButtonStatusV64() {
    const side = document.getElementById("swiftAccuracySide");
    if (!side || document.getElementById("swiftGnssLoadStatusV64")) return;
    const s = document.createElement("div");
    s.id = "swiftGnssLoadStatusV64";
    s.textContent = "GNSS: local data/gnss → CelesTrak live fallback";
    side.appendChild(s);
  }

  function bootV64() {
    injectStyleV64();
    ensureDockV64();
    patchFocusFunctionsV64();
    patchGnssButtonStatusV64();

    const slider = q64("timeSlider");
    if (slider) slider.addEventListener("input", () => setTimeout(syncDockV64, 0));

    // After forecast execution, the native slider may be pushed outside visible area.
    // Poll lightly so the dock appears exactly when needed.
    setInterval(() => {
      syncDockV64();
      autoVisibilityV64();
    }, 900);

    for (const delay of [300, 1000, 2000]) {
      setTimeout(() => {
        syncDockV64();
        autoVisibilityV64();
        patchGnssButtonStatusV64();
      }, delay);
    }
  }

  window.swiftShowTimelineDock = () => showDockV64(true, true);
  readyV64(bootV64);
})();


/* =========================================================
 * SWIFT-TEC v6.5 selected point 5-minute DOP graph
 * Adds selectable DOP / TECxDOP time series for clicked lat/lon.
 * Also adds a GPS Yuma almanac health loader where available.
 * ========================================================= */
(function () {
  let selectedPointV65 = null;
  let lastSeriesV65 = null;

  const METRICS_V65 = {
    count: "Visible satellites",
    gdop: "GDOP",
    pdop: "PDOP",
    hdop: "HDOP",
    vdop: "VDOP",
    tdop: "TDOP",
    tec: "TEC [TECU]",
    l1: "L1 ionospheric error [m]",
    gdoptec: "GDOP × L1 error [m]",
    pdoptec: "PDOP × L1 error [m]",
    hdoptec: "HDOP × L1 error [m]",
    vdoptec: "VDOP × L1 error [m]",
    tdoptec: "TDOP × L1 error [m]",
  };

  function readyV65(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q65(id) { return document.getElementById(id); }
  function num65(v, d = 2) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(d) : "--";
  }
  function parseLatLonFromPointInfoV65(text) {
    const m = String(text || "").match(/Clicked:\s*lat=([-\d.]+),\s*lon=([-\d.]+)/i);
    if (!m) return null;
    return { lat: Number(m[1]), lon: Number(m[2]) };
  }

  function injectStyleV65() {
    if (q65("swiftPointDopGraphStyleV65")) return;
    const st = document.createElement("style");
    st.id = "swiftPointDopGraphStyleV65";
    st.textContent = `
      .swift-v65-card {
        margin-top: 10px;
        border: 1px solid #1f355a;
        border-radius: 14px;
        background: rgba(7, 14, 28, .98);
        padding: 10px;
      }
      .swift-v65-title {
        color: #eaf2ff;
        font-size: 13px;
        font-weight: 900;
      }
      .swift-v65-sub {
        color: #9fb0cc;
        font-size: 10px;
        line-height: 1.35;
        margin-top: 3px;
      }
      .swift-v65-row {
        display: flex;
        align-items: center;
        gap: 7px;
        flex-wrap: wrap;
        margin-top: 8px;
      }
      .swift-v65-row > * {
        min-width: 0;
      }
      .swift-v65-select,
      .swift-v65-input {
        background: #061020;
        border: 1px solid #2a4774;
        color: #eaf2ff;
        border-radius: 9px;
        padding: 6px 8px;
        font-size: 11px;
      }
      .swift-v65-btn {
        border-radius: 9px;
        border: 1px solid #3b82f6;
        background: #1d4ed8;
        color: white;
        padding: 6px 9px;
        font-size: 11px;
        font-weight: 750;
        cursor: pointer;
      }
      .swift-v65-btn.secondary {
        border-color: #334155;
        background: #0f172a;
      }
      #swiftPointDopCanvasV65 {
        width: 100%;
        height: 185px;
        border: 1px solid #1f355a;
        border-radius: 12px;
        background: #030712;
        display: block;
        margin-top: 8px;
      }
      .swift-v65-kpi {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 6px;
        margin-top: 8px;
      }
      .swift-v65-mini {
        border: 1px solid #1f355a;
        border-radius: 10px;
        background: #061020;
        padding: 7px;
      }
      .swift-v65-mini-label {
        color: #8ba0c2;
        font-size: 9px;
      }
      .swift-v65-mini-value {
        color: #f8fafc;
        font-size: 14px;
        font-weight: 900;
        margin-top: 3px;
      }
    `;
    document.head.appendChild(st);
  }

  function ensurePanelV65() {
    const side = q65("swiftAccuracySide") || document.querySelector(".sidebar");
    if (!side || q65("swiftPointDopPanelV65")) return;

    const panel = document.createElement("div");
    panel.id = "swiftPointDopPanelV65";
    panel.className = "swift-v65-card";
    panel.innerHTML = `
      <div class="swift-v65-title">Selected Point: 5-Minute DOP Chart</div>
      <div class="swift-v65-sub">
        Click a location on the map to plot DOP / TEC × DOP time series at 5-minute intervals.
      </div>
      <div class="swift-v65-row">
        <select id="swiftPointDopMetricV65" class="swift-v65-select">
          ${Object.entries(METRICS_V65).map(([k, v]) => `<option value="${k}" ${k === "pdoptec" ? "selected" : ""}>${v}</option>`).join("")}
        </select>
        <select id="swiftPointDopStepV65" class="swift-v65-select">
          <option value="5" selected>5 min</option>
          <option value="10">10 min</option>
          <option value="15">15 min</option>
          <option value="30">30 min</option>
        </select>
        <button class="swift-v65-btn" onclick="window.swiftRenderPointDopGraphV65()">Refresh chart</button>\n        <button class="swift-v65-btn secondary" onclick="window.swiftExportPointDopExcelV66 && window.swiftExportPointDopExcelV66()">Export Excel</button>
      </div>
      <div class="swift-v65-sub" id="swiftPointDopSelectedV65">Point: not selected. Click the map.</div>
      <canvas id="swiftPointDopCanvasV65"></canvas>
      <div class="swift-v65-kpi">
        <div class="swift-v65-mini"><div class="swift-v65-mini-label">Minimum</div><div class="swift-v65-mini-value" id="swiftPointDopMinV65">--</div></div>
        <div class="swift-v65-mini"><div class="swift-v65-mini-label">Mean</div><div class="swift-v65-mini-value" id="swiftPointDopAvgV65">--</div></div>
        <div class="swift-v65-mini"><div class="swift-v65-mini-label">Maximum</div><div class="swift-v65-mini-value" id="swiftPointDopMaxV65">--</div></div>
      </div>
      <div class="swift-v65-row">
        <button class="swift-v65-btn secondary" onclick="window.swiftLoadGpsYumaHealthV65()">Load GPS almanac health</button>
      </div>
      <div class="swift-v65-sub" id="swiftAlmanacStatusV65">
        Almanac health is applied when GPS Yuma is available. TLE groups load from local files with a CelesTrak fallback.
      </div>
    `;
    side.appendChild(panel);

    const metric = q65("swiftPointDopMetricV65");
    const step = q65("swiftPointDopStepV65");
    if (metric) metric.addEventListener("change", () => window.swiftRenderPointDopGraphV65?.());
    if (step) step.addEventListener("change", () => window.swiftRenderPointDopGraphV65?.());
  }

  function drawSeriesV65(series) {
    const canvas = q65("swiftPointDopCanvasV65");
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width * dpr));
    const h = Math.max(150, Math.floor(rect.height * dpr));
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#030712";
    ctx.fillRect(0, 0, w, h);

    const rows = series?.rows || [];
    const vals = rows.map(r => Number(r.value)).filter(Number.isFinite);
    const metricLabel = METRICS_V65[series?.metric] || series?.metric || "metric";

    ctx.font = `${12 * dpr}px system-ui`;
    ctx.fillStyle = "#dbeafe";
    ctx.fillText(metricLabel + ` / ${series?.step_min || 5}-minute intervals`, 12 * dpr, 18 * dpr);

    if (!vals.length) {
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("No data. Generate a forecast, load GNSS, then click the map.", 14 * dpr, 55 * dpr);
      return;
    }

    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
    q65("swiftPointDopMinV65").textContent = num65(min);
    q65("swiftPointDopAvgV65").textContent = num65(avg);
    q65("swiftPointDopMaxV65").textContent = num65(max);

    const pad = { l: 42 * dpr, r: 12 * dpr, t: 28 * dpr, b: 24 * dpr };
    const x0 = pad.l, x1 = w - pad.r, y0 = pad.t, y1 = h - pad.b;
    const yMin = Math.min(0, min);
    const yMax = max === yMin ? yMin + 1 : max * 1.08;

    ctx.strokeStyle = "rgba(148,163,184,.22)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = y1 - (y1 - y0) * i / 4;
      ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
      ctx.fillStyle = "#73839e";
      ctx.font = `${9 * dpr}px system-ui`;
      ctx.fillText(num65(yMin + (yMax - yMin) * i / 4, 1), 5 * dpr, y + 3 * dpr);
    }

    const xAt = i => rows.length === 1 ? (x0 + x1) / 2 : x0 + (x1 - x0) * i / (rows.length - 1);
    const yAt = v => y1 - (y1 - y0) * ((v - yMin) / Math.max(1e-9, yMax - yMin));

    ctx.strokeStyle = "#60a5fa";
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    let started = false;
    rows.forEach((r, i) => {
      const v = Number(r.value);
      if (!Number.isFinite(v)) return;
      const x = xAt(i), y = yAt(v);
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = `${9 * dpr}px system-ui`;
    const first = rows[0]?.time || "--";
    const last = rows[rows.length - 1]?.time || "--";
    ctx.fillText(first.slice(11, 16), x0, h - 7 * dpr);
    ctx.fillText(last.slice(11, 16), x1 - 38 * dpr, h - 7 * dpr);
  }

  function renderPointDopGraphV65() {
    ensurePanelV65();
    const status = q65("swiftPointDopSelectedV65");
    if (!selectedPointV65) {
      if (status) status.textContent = "Point: not selected. Click the map.";
      drawSeriesV65({ rows: [] });
      return;
    }

    try {
      const metric = q65("swiftPointDopMetricV65")?.value || "pdoptec";
      const stepMin = Number(q65("swiftPointDopStepV65")?.value || 5);
      const series = window.swiftBuildPointDopSeries?.(selectedPointV65.lat, selectedPointV65.lon, { metric, stepMin });
      lastSeriesV65 = series;
      window.swiftPointDopLastSeriesV65 = series;
      if (status) {
        status.textContent = `Point: click lat=${selectedPointV65.lat.toFixed(3)}, lon=${selectedPointV65.lon.toFixed(3)} / grid lat=${num65(series.cell.lat)}, lon=${num65(series.cell.lon)} / GNSS in use=${series.gnss_active_selected}`;
      }
      drawSeriesV65(series);
    } catch (e) {
      console.error(e);
      if (status) status.textContent = "Chart generation failed: " + e.message;
      drawSeriesV65({ rows: [] });
    }
  }

  function observePointInfoV65() {
    const pre = q65("pointInfo");
    if (!pre) return;
    const update = () => {
      const p = parseLatLonFromPointInfoV65(pre.textContent || "");
      if (p && Number.isFinite(p.lat) && Number.isFinite(p.lon)) {
        selectedPointV65 = p;
        const el = q65("swiftPointDopSelectedV65");
        if (el) el.textContent = `Point: lat=${p.lat.toFixed(3)}, lon=${p.lon.toFixed(3)} / Click Refresh chart`;
        // Light auto refresh only if a previous graph exists.
        if (lastSeriesV65) setTimeout(renderPointDopGraphV65, 0);
      }
    };
    update();
    const mo = new MutationObserver(update);
    mo.observe(pre, { childList: true, characterData: true, subtree: true });
  }

  function parseYumaHealthV65(text) {
    const map = {};
    const blocks = String(text || "").split(/\n\s*\n/);
    for (const b of blocks) {
      const id = (b.match(/(?:ID|PRN)\s*:\s*(\d+)/i) || [])[1];
      const health = (b.match(/Health\s*:\s*([0-9]+)/i) || [])[1];
      if (id && health != null) map[String(Number(id)).padStart(2, "0")] = Number(health);
    }
    return map;
  }

  async function loadGpsYumaHealthV65() {
    const el = q65("swiftAlmanacStatusV65");
    if (el) el.textContent = "Fetching GPS Yuma almanac health…";
    const urls = [
      "https://celestrak.org/GPS/almanac/Yuma/current.al3",
      "https://celestrak.org/GPS/almanac/Yuma/current.txt",
      "https://celestrak.org/GPS/almanac/Yuma/current.alm"
    ];
    let text = null;
    let used = null;
    for (const url of urls) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (res.ok) {
          text = await res.text();
          used = url;
          break;
        }
      } catch {}
    }
    if (!text) {
      if (el) el.textContent = "GPS almanac health fetch failed. Cannot access the current CelesTrak Yuma URL.";
      return;
    }
    const map = parseYumaHealthV65(text);
    const n = Object.keys(map).length;
    if (!n) {
      if (el) el.textContent = "GPS almanac fetched, but health values could not be parsed.";
      return;
    }
    const result = window.swiftApplyGnssPrnHealthMap?.(map) || { applied: 0, inactive: 0 };
    if (el) el.textContent = `GPS almanac health applied: PRN=${n}, Applied=${result.applied}, inactive=${result.inactive} / ${used}`;
    setTimeout(renderPointDopGraphV65, 0);
  }

  function bootV65() {
    injectStyleV65();
    for (const delay of [600, 1200, 2200]) {
      setTimeout(() => {
        ensurePanelV65();
        observePointInfoV65();
      }, delay);
    }
  }

  window.swiftRenderPointDopGraphV65 = renderPointDopGraphV65;
  window.swiftLoadGpsYumaHealthV65 = loadGpsYumaHealthV65;
  readyV65(bootV65);
})();


/* =========================================================
 * SWIFT-TEC v6.6 GNSS visible panel + saved almanac + Excel export
 * ========================================================= */
(function () {
  const GNSS_KEYS_V66 = [
    ["gps", "GPS"],
    ["qzss", "QZSS"],
    ["galileo", "Galileo"],
    ["glonass", "GLONASS"],
    ["beidou", "BeiDou"],
  ];

  function readyV66(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q66(id) { return document.getElementById(id); }

  function injectStyleV66() {
    if (q66("swiftGnssVisibleStyleV66")) return;
    const st = document.createElement("style");
    st.id = "swiftGnssVisibleStyleV66";
    st.textContent = `
      .swift-v66-card {
        margin-top: 10px;
        border: 1px solid #1f355a;
        border-radius: 14px;
        background: rgba(7, 14, 28, .98);
        padding: 10px;
      }
      .swift-v66-title {
        color: #eaf2ff;
        font-size: 13px;
        font-weight: 900;
      }
      .swift-v66-sub {
        color: #9fb0cc;
        font-size: 10px;
        line-height: 1.38;
        margin-top: 3px;
      }
      .swift-v66-row {
        display: flex;
        align-items: center;
        gap: 7px;
        flex-wrap: wrap;
        margin-top: 8px;
      }
      .swift-v66-btn {
        border-radius: 9px;
        border: 1px solid #3b82f6;
        background: #1d4ed8;
        color: white;
        padding: 6px 9px;
        font-size: 11px;
        font-weight: 750;
        cursor: pointer;
      }
      .swift-v66-btn.secondary {
        border-color: #334155;
        background: #0f172a;
      }
      .swift-v66-btn.warn {
        border-color: #f59e0b;
        background: #92400e;
      }
      .swift-v66-check {
        display: inline-flex;
        gap: 4px;
        align-items: center;
        border: 1px solid #1f355a;
        background: #061020;
        color: #dbeafe;
        border-radius: 999px;
        padding: 4px 8px;
        font-size: 10px;
      }
      #swiftGnssVisibleListV66 {
        max-height: 210px;
        overflow: auto;
        margin-top: 8px;
        border: 1px solid #1f355a;
        border-radius: 10px;
        padding: 5px;
        background: #020617;
      }
      #swiftGnssVisibleListV66 table {
        width: 100%;
      }
      #swiftGnssVisibleListV66 th,
      #swiftGnssVisibleListV66 td {
        font-size: 9px;
        padding: 3px 4px;
      }
      #swiftGnssVisibleStatusV66 {
        color: #c8d8f2;
        font-size: 10px;
        margin-top: 6px;
        line-height: 1.35;
      }
    `;
    document.head.appendChild(st);
  }

  function ensureVisibleGnssPanelV66() {
    const side = q66("swiftAccuracySide") || document.querySelector(".sidebar");
    if (!side || q66("swiftGnssVisiblePanelV66")) return;

    const panel = document.createElement("div");
    panel.id = "swiftGnssVisiblePanelV66";
    panel.className = "swift-v66-card";
    panel.innerHTML = `
      <div class="swift-v66-title">GNSS / DOP Satellite Panel</div>
      <div class="swift-v66-sub">
        TLEs use <b>satellite.js: twoline2satrec + propagate</b> for SGP4 propagation.
        This panel exposes the GNSS controls hidden by the newer UI.
      </div>
      <div class="swift-v66-row" id="swiftGnssConstBoxV66">
        ${GNSS_KEYS_V66.map(([k, label]) => `
          <label class="swift-v66-check"><input id="gnssConstV66_${k}" type="checkbox" ${k === "gps" || k === "qzss" ? "checked" : ""}>${label}</label>
        `).join("")}
      </div>
      <div class="swift-v66-row">
        <button class="swift-v66-btn" id="swiftGnssLoadBtnV66">Load GNSS TLE / Prepare DOP</button>
        <button class="swift-v66-btn secondary" onclick="window.setAllSatSelected && window.setAllSatSelected(true)">Select all satellites</button>
        <button class="swift-v66-btn secondary" onclick="window.setAllSatSelected && window.setAllSatSelected(false)">Deselect all satellites</button>
        <button class="swift-v66-btn secondary" onclick="window.setAllSatActive && window.setAllSatActive(true)">All active</button>
        <button class="swift-v66-btn secondary" onclick="window.setAllSatActive && window.setAllSatActive(false)">All inactive</button>
      </div>
      <div class="swift-v66-row">
        <button class="swift-v66-btn warn" id="swiftApplySavedAlmanacBtnV66">Apply saved almanac health</button>
        <button class="swift-v66-btn secondary" onclick="window.swiftLoadGpsYumaHealthV65 && window.swiftLoadGpsYumaHealthV65()">Fetch live Yuma health</button>
      </div>
      <div id="swiftGnssVisibleStatusV66">GNSS not loaded</div>
      <div id="swiftGnssVisibleListV66"></div>
    `;
    side.appendChild(panel);

    q66("swiftGnssLoadBtnV66").onclick = async () => {
      const st = q66("swiftGnssVisibleStatusV66");
      if (st) st.textContent = "Loading GNSS TLE…";
      try {
        await window.loadGnssDopData?.();
        await applySavedAlmanacHealthV66(false);
      } finally {
        relocateSatelliteListV66();
        updateVisibleGnssStatusV66();
      }
    };
    q66("swiftApplySavedAlmanacBtnV66").onclick = () => applySavedAlmanacHealthV66(true);

    for (const [k] of GNSS_KEYS_V66) {
      q66(`gnssConstV66_${k}`)?.addEventListener("change", () => updateVisibleGnssStatusV66());
    }
  }

  function relocateSatelliteListV66() {
    const holder = q66("swiftGnssVisibleListV66");
    if (!holder) return;
    let list = q66("satelliteSelectionList");
    if (!list) {
      list = document.createElement("div");
      list.id = "satelliteSelectionList";
      list.innerHTML = '<div class="small">Not loaded. Click Load GNSS TLE.</div>';
    }
    if (list.parentElement !== holder) holder.appendChild(list);

    let quick = q66("gnssQuickStatus");
    if (!quick) {
      quick = document.createElement("div");
      quick.id = "gnssQuickStatus";
      quick.className = "small";
    }
    const st = q66("swiftGnssVisibleStatusV66");
    if (st && quick.parentElement !== st) st.appendChild(quick);
  }

  function updateVisibleGnssStatusV66(extra = "") {
    const st = q66("swiftGnssVisibleStatusV66");
    if (!st) return;
    const quick = q66("gnssQuickStatus")?.textContent || "";
    const chosen = GNSS_KEYS_V66
      .filter(([k]) => q66(`gnssConstV66_${k}`)?.checked)
      .map(([, label]) => label)
      .join(", ");
    st.textContent = `Selected: ${chosen || "None"} / ${quick || "Not loaded"}${extra ? " / " + extra : ""}`;
  }

  async function applySavedAlmanacHealthV66(showMissing) {
    const st = q66("swiftGnssVisibleStatusV66");
    try {
      const res = await fetch("data/gnss/gps_almanac_health.json", { cache: "no-store" });
      if (!res.ok) {
        if (showMissing && st) st.textContent = "No saved almanac health. Run the Daily GNSS Almanac workflow first.";
        return;
      }
      const doc = await res.json();
      const map = doc.health_by_prn || doc.health || {};
      const result = window.swiftApplyGnssPrnHealthMap?.(map) || { applied: 0, inactive: 0 };
      relocateSatelliteListV66();
      updateVisibleGnssStatusV66(`Almanac ${doc.updated_utc || ""} / applied=${result.applied}, inactive=${result.inactive}`);
    } catch (e) {
      if (st) st.textContent = "Failed to apply saved almanac health: " + e.message;
    }
  }

  function loadSheetJsV66() {
    return new Promise((resolve, reject) => {
      if (window.XLSX) return resolve();
      const s = document.createElement("script");
      s.src = "https://cdn.jsdelivr.net/npm/xlsx@0.18.5/dist/xlsx.full.min.js";
      s.async = true;
      s.onload = () => resolve();
      s.onerror = () => reject(new Error("SheetJS failed to load."));
      document.head.appendChild(s);
    });
  }

  function finiteOrBlank(v) {
    const n = Number(v);
    return Number.isFinite(n) ? n : "";
  }

  async function exportPointDopExcelV66() {
    // If graph was not updated yet, try to build it once.
    if (!window.swiftPointDopLastSeriesV65 && window.swiftRenderPointDopGraphV65) {
      window.swiftRenderPointDopGraphV65();
      await new Promise(r => setTimeout(r, 150));
    }
    const series = window.swiftPointDopLastSeriesV65;
    if (!series || !Array.isArray(series.rows) || !series.rows.length) {
      alert("No chart data to export. Click the map, then click Refresh chart.");
      return;
    }

    await loadSheetJsV66();

    const rows = series.rows.map(r => ({
      time_utc: r.time,
      selected_lat: finiteOrBlank(r.selected_lat),
      selected_lon: finiteOrBlank(r.selected_lon),
      grid_lat: finiteOrBlank(r.lat),
      grid_lon: finiteOrBlank(r.lon),
      tec_tecu: finiteOrBlank(r.tec),
      l1_error_m: finiteOrBlank(r.l1),
      visible_sat_count: finiteOrBlank(r.count),
      gdop: finiteOrBlank(r.gdop),
      pdop: finiteOrBlank(r.pdop),
      hdop: finiteOrBlank(r.hdop),
      vdop: finiteOrBlank(r.vdop),
      tdop: finiteOrBlank(r.tdop),
      gdop_x_l1_m: finiteOrBlank(r.gdoptec),
      pdop_x_l1_m: finiteOrBlank(r.pdoptec),
      hdop_x_l1_m: finiteOrBlank(r.hdoptec),
      vdop_x_l1_m: finiteOrBlank(r.vdoptec),
      tdop_x_l1_m: finiteOrBlank(r.tdoptec),
    }));

    const vals = series.rows.map(r => Number(r.value)).filter(Number.isFinite);
    const summary = [
      ["metric", series.metric],
      ["step_min", series.step_min],
      ["start_utc", series.start_utc],
      ["end_utc", series.end_utc],
      ["selected_lat", series.rows[0]?.selected_lat],
      ["selected_lon", series.rows[0]?.selected_lon],
      ["grid_lat", series.cell?.lat],
      ["grid_lon", series.cell?.lon],
      ["gnss_total", series.gnss_total],
      ["gnss_active_selected", series.gnss_active_selected],
      ["elevation_mask_deg", series.elevation_mask_deg],
      ["min", vals.length ? Math.min(...vals) : ""],
      ["avg", vals.length ? vals.reduce((a,b)=>a+b,0)/vals.length : ""],
      ["max", vals.length ? Math.max(...vals) : ""],
    ];

    const wb = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(wb, XLSX.utils.aoa_to_sheet(summary), "Summary");
    XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(rows), "Point 5min Series");

    const lat = Number(series.rows[0]?.selected_lat || 0).toFixed(2);
    const lon = Number(series.rows[0]?.selected_lon || 0).toFixed(2);
    const fname = `swifttec_point_dop_${series.metric || "metric"}_${lat}_${lon}.xlsx`;
    XLSX.writeFile(wb, fname);
  }

  function patchV65PanelExportButton() {
    const panel = q66("swiftPointDopPanelV65");
    if (!panel || q66("swiftPointDopExcelBtnV66")) return;
    const row = panel.querySelector(".swift-v65-row");
    if (!row) return;
    const btn = document.createElement("button");
    btn.id = "swiftPointDopExcelBtnV66";
    btn.className = "swift-v65-btn secondary";
    btn.type = "button";
    btn.textContent = "Export Excel";
    btn.onclick = exportPointDopExcelV66;
    row.appendChild(btn);
  }

  function patchGnssLoadWrapperV66() {
    if (window.__swiftGnssLoadWrappedV66) return;
    const old = window.loadGnssDopData;
    if (typeof old !== "function") return;
    window.__swiftGnssLoadWrappedV66 = true;
    window.loadGnssDopData = async function () {
      const out = await old.apply(this, arguments);
      relocateSatelliteListV66();
      await applySavedAlmanacHealthV66(false);
      updateVisibleGnssStatusV66();
      return out;
    };
  }

  function bootV66() {
    injectStyleV66();
    for (const delay of [300, 900, 1600, 2600]) {
      setTimeout(() => {
        ensureVisibleGnssPanelV66();
        relocateSatelliteListV66();
        patchV65PanelExportButton();
        patchGnssLoadWrapperV66();
        updateVisibleGnssStatusV66();
      }, delay);
    }
  }

  window.swiftExportPointDopExcelV66 = exportPointDopExcelV66;
  window.swiftApplySavedAlmanacHealthV66 = applySavedAlmanacHealthV66;
  readyV66(bootV66);
})();


/* =========================================================
 * SWIFT-TEC v6.7 robust GNSS loader diagnostics
 * Adds read test and improves status when TLE exists but UI does not reflect it.
 * ========================================================= */
(function () {
  function readyV67(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q67(id) { return document.getElementById(id); }

  function injectStyleV67() {
    if (q67("swiftGnssDebugStyleV67")) return;
    const st = document.createElement("style");
    st.id = "swiftGnssDebugStyleV67";
    st.textContent = `
      #swiftGnssDebugBoxV67 {
        margin-top: 8px;
        border: 1px solid #1f355a;
        border-radius: 10px;
        background: #020617;
        padding: 6px;
        max-height: 210px;
        overflow: auto;
        color: #c8d8f2;
        font-size: 9px;
        white-space: pre-wrap;
        line-height: 1.35;
      }
      .swift-v67-ok { color: #86efac; font-weight: 800; }
      .swift-v67-ng { color: #fecaca; font-weight: 800; }
    `;
    document.head.appendChild(st);
  }

  function ensureDebugUiV67() {
    const panel = q67("swiftGnssVisiblePanelV66");
    if (!panel || q67("swiftGnssReadTestBtnV67")) return;

    const row = document.createElement("div");
    row.className = "swift-v66-row";
    row.innerHTML = `
      <button class="swift-v66-btn secondary" id="swiftGnssReadTestBtnV67">Test TLE loading</button>
      <button class="swift-v66-btn secondary" id="swiftGnssForceListBtnV67">Refresh satellite list</button>
    `;
    const status = q67("swiftGnssVisibleStatusV66");
    panel.insertBefore(row, status || panel.lastChild);

    const box = document.createElement("div");
    box.id = "swiftGnssDebugBoxV67";
    box.textContent = "Click Test TLE loading to inspect local/live sources, satellite.js and parsed counts.";
    panel.appendChild(box);

    q67("swiftGnssReadTestBtnV67").onclick = runDebugV67;
    q67("swiftGnssForceListBtnV67").onclick = () => {
      try { window.renderSatelliteSelection?.(); } catch {}
      relocateListV67();
      setDebugV67("Satellite list refreshed.");
    };
  }

  function relocateListV67() {
    const holder = q67("swiftGnssVisibleListV66");
    const list = q67("satelliteSelectionList");
    if (holder && list && list.parentElement !== holder) holder.appendChild(list);
  }

  function setDebugV67(text) {
    const box = q67("swiftGnssDebugBoxV67");
    if (box) box.textContent = text;
  }

  function formatDebugV67(d) {
    const lines = [];
    lines.push(`selected: ${Array.isArray(d.selected) ? d.selected.join(", ") : "--"}`);
    lines.push(`satellite.js before: ${d.satellite_js_loaded_before ? "OK" : "NG"}`);
    lines.push(`satellite.js after:  ${d.satellite_js_loaded_after ? "OK" : "NG"}`);
    if (d.satellite_js_error) lines.push(`satellite.js error: ${d.satellite_js_error}`);
    lines.push(`current loaded count: ${d.current_loaded_count}`);
    for (const s of d.sources || []) {
      lines.push("");
      lines.push(`[${s.label}] parsed=${s.parsed_records}`);
      for (const mode of ["local", "live"]) {
        const r = s[mode];
        if (!r) continue;
        if (r.ok) {
          lines.push(`  ${mode}: OK status=${r.status} bytes=${r.bytes} records=${r.records}`);
          if (r.first_line) lines.push(`       first=${r.first_line.slice(0, 80)}`);
        } else {
          lines.push(`  ${mode}: NG ${r.status || ""} ${r.error || ""}`);
        }
      }
    }
    if (!d.sources?.length) lines.push("No GNSS constellation selected. Select GPS or another constellation.");
    return lines.join("\n");
  }

  async function runDebugV67() {
    setDebugV67("Testing TLE loading…");
    try {
      const d = await window.swiftDebugGnssLoadTest?.();
      if (!d) {
        setDebugV67("swiftDebugGnssLoadTest not found. JavaScript may be outdated. Press Ctrl+F5.");
        return;
      }
      setDebugV67(formatDebugV67(d));
    } catch (e) {
      setDebugV67("TLE loading test failed: " + e.message);
    }
  }

  function patchLoadButtonV67() {
    const btn = q67("swiftGnssLoadBtnV66");
    if (!btn || btn.dataset.v67Patched) return;
    btn.dataset.v67Patched = "1";
    const old = btn.onclick;
    btn.onclick = async () => {
      setDebugV67("Loading GNSS… satellite.js → local/live TLE → parse → prepare SGP4");
      try {
        if (typeof old === "function") await old();
        else await window.loadGnssDopData?.();
      } catch (e) {
        setDebugV67("GNSS loading error: " + e.message);
      }
      setTimeout(async () => {
        relocateListV67();
        try {
          const d = await window.swiftDebugGnssLoadTest?.();
          if (d) setDebugV67(formatDebugV67(d));
        } catch {}
      }, 350);
    };
  }

  function bootV67() {
    injectStyleV67();
    for (const delay of [600, 1200, 2200, 3600]) {
      setTimeout(() => {
        ensureDebugUiV67();
        patchLoadButtonV67();
        relocateListV67();
      }, delay);
    }
  }

  window.swiftRunGnssDebugV67 = runDebugV67;
  readyV67(bootV67);
})();


/* =========================================================
 * SWIFT-TEC v6.8 heatmap color palette selector
 * UI-only: keeps scale limits, changes palette colors.
 * ========================================================= */
(function () {
  const PALETTES_V68 = {
    classic: {
      label: "Classic (legacy)",
      colors: null,
    },
    turbo: {
      label: "Turbo",
      colors: ["#30123b", "#4665d9", "#37a8fa", "#1ae4b6", "#72fe5f", "#d1e834", "#fe9b2d", "#e43d30", "#7a0403"],
    },
    viridis: {
      label: "Viridis",
      colors: ["#440154", "#46327e", "#365c8d", "#277f8e", "#1fa187", "#4ac16d", "#a0da39", "#fde725"],
    },
    plasma: {
      label: "Plasma",
      colors: ["#0d0887", "#5b02a3", "#9a179b", "#cb4679", "#ed7953", "#fb9f3a", "#fdca26", "#f0f921"],
    },
    blueRed: {
      label: "Blue → White → Red",
      colors: ["#1d4ed8", "#38bdf8", "#ffffff", "#facc15", "#dc2626"],
    },
    greenRed: {
      label: "Green → Yellow → Red",
      colors: ["#16a34a", "#bef264", "#facc15", "#f97316", "#dc2626"],
    },
    gray: {
      label: "Gray scale",
      colors: ["#020617", "#334155", "#94a3b8", "#e5e7eb", "#ffffff"],
    },
    night: {
      label: "Night high contrast",
      colors: ["#000014", "#16213e", "#0f9b8e", "#f4d35e", "#ee4266", "#ffffff"],
    },
    monoBlue: {
      label: "Mono blue",
      colors: ["#020617", "#0f172a", "#1e3a8a", "#2563eb", "#38bdf8", "#e0f2fe"],
    },
    purpleGold: {
      label: "Purple → Gold",
      colors: ["#1e103d", "#4c1d95", "#7e22ce", "#c084fc", "#fde68a", "#f59e0b"],
    },
  };

  let originalValueToColorV68 = null;

  function readyV68(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q68(id) { return document.getElementById(id); }

  function hexToRgbV68(hex) {
    let h = String(hex || "").replace("#", "").trim();
    if (h.length === 3) h = h.split("").map(c => c + c).join("");
    const n = parseInt(h, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function rgbToHexV68(r, g, b) {
    const h = n => Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, "0");
    return `#${h(r)}${h(g)}${h(b)}`;
  }

  function lerpV68(a, b, t) { return a + (b - a) * t; }

  function samplePaletteV68(colors, t) {
    if (!colors || !colors.length) return "#ffffff";
    if (colors.length === 1) return colors[0];
    const x = Math.max(0, Math.min(1, t)) * (colors.length - 1);
    const i0 = Math.floor(x);
    const i1 = Math.min(colors.length - 1, i0 + 1);
    const f = x - i0;
    const a = hexToRgbV68(colors[i0]);
    const b = hexToRgbV68(colors[i1]);
    return rgbToHexV68(
      lerpV68(a[0], b[0], f),
      lerpV68(a[1], b[1], f),
      lerpV68(a[2], b[2], f)
    );
  }

  function getPaletteNameV68() {
    return q68("swiftHeatmapPaletteSelectV68")?.value || localStorage.getItem("swiftHeatmapPaletteV68") || "classic";
  }

  function getReverseV68() {
    const el = q68("swiftHeatmapPaletteReverseV68");
    if (el) return !!el.checked;
    return localStorage.getItem("swiftHeatmapPaletteReverseV68") === "1";
  }

  function buildScaleWithPaletteV68(scale) {
    const sorted = (scale || []).slice().sort((a, b) => Number(a.limit) - Number(b.limit));
    if (!sorted.length) return scale;

    const name = getPaletteNameV68();
    const p = PALETTES_V68[name] || PALETTES_V68.classic;
    if (!p.colors) return sorted;

    const reverse = getReverseV68();
    const colors = reverse ? p.colors.slice().reverse() : p.colors.slice();
    const n = sorted.length;

    return sorted.map((item, idx) => ({
      limit: item.limit,
      color: samplePaletteV68(colors, n <= 1 ? 0 : idx / (n - 1)),
    }));
  }

  function patchValueToColorV68() {
    if (originalValueToColorV68) return;
    if (typeof valueToColor !== "function") return;

    originalValueToColorV68 = valueToColor;
    valueToColor = function (v, scale) {
      try {
        return originalValueToColorV68(v, buildScaleWithPaletteV68(scale));
      } catch (e) {
        return originalValueToColorV68(v, scale);
      }
    };
    window.valueToColor = valueToColor;
  }

  function injectStyleV68() {
    if (q68("swiftHeatmapPaletteStyleV68")) return;
    const st = document.createElement("style");
    st.id = "swiftHeatmapPaletteStyleV68";
    st.textContent = `
      .swift-v68-card {
        margin-top: 10px;
        border: 1px solid #1f355a;
        border-radius: 14px;
        background: rgba(7, 14, 28, .98);
        padding: 10px;
      }
      .swift-v68-title {
        color: #eaf2ff;
        font-size: 13px;
        font-weight: 900;
      }
      .swift-v68-sub {
        color: #9fb0cc;
        font-size: 10px;
        line-height: 1.38;
        margin-top: 3px;
      }
      .swift-v68-row {
        display: flex;
        gap: 7px;
        align-items: center;
        flex-wrap: wrap;
        margin-top: 8px;
      }
      .swift-v68-select {
        background: #061020;
        border: 1px solid #2a4774;
        color: #eaf2ff;
        border-radius: 9px;
        padding: 6px 8px;
        font-size: 11px;
        min-width: 170px;
      }
      .swift-v68-check {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        color: #dbeafe;
        font-size: 10px;
      }
      .swift-v68-preview {
        display: flex;
        width: 100%;
        height: 14px;
        border: 1px solid #1f355a;
        border-radius: 999px;
        overflow: hidden;
        background: #020617;
      }
      .swift-v68-preview span {
        flex: 1 1 auto;
      }
    `;
    document.head.appendChild(st);
  }

  function updatePreviewV68() {
    const box = q68("swiftHeatmapPalettePreviewV68");
    if (!box) return;
    const name = getPaletteNameV68();
    const p = PALETTES_V68[name] || PALETTES_V68.classic;
    const reverse = getReverseV68();
    const colors = p.colors ? (reverse ? p.colors.slice().reverse() : p.colors.slice()) : ["#2f55ff", "#46d9ff", "#fff176", "#ff2f2f"];
    box.innerHTML = colors.map(c => `<span style="background:${c}"></span>`).join("");
  }

  function refreshMapV68() {
    try { if (typeof updateLegend === "function") updateLegend(); } catch {}
    try { if (typeof requestDraw === "function") requestDraw(); } catch {}
    setTimeout(() => {
      try { if (typeof updateLegend === "function") updateLegend(); } catch {}
      try { if (typeof requestDraw === "function") requestDraw(); } catch {}
    }, 120);
  }

  function onChangeV68() {
    const sel = q68("swiftHeatmapPaletteSelectV68");
    const rev = q68("swiftHeatmapPaletteReverseV68");
    if (sel) localStorage.setItem("swiftHeatmapPaletteV68", sel.value);
    if (rev) localStorage.setItem("swiftHeatmapPaletteReverseV68", rev.checked ? "1" : "0");
    updatePreviewV68();
    refreshMapV68();
  }

  function ensurePaletteUiV68() {
    const side = q68("swiftAccuracySide") || document.querySelector(".sidebar");
    if (!side || q68("swiftHeatmapPalettePanelV68")) return;

    const panel = document.createElement("div");
    panel.id = "swiftHeatmapPalettePanelV68";
    panel.className = "swift-v68-card";
    panel.innerHTML = `
      <div class="swift-v68-title">Heatmap Colors</div>
      <div class="swift-v68-sub">Change colors for TEC / DOP / TEC × DOP. Thresholds and calculated values stay unchanged.</div>
      <div class="swift-v68-row">
        <select id="swiftHeatmapPaletteSelectV68" class="swift-v68-select">
          ${Object.entries(PALETTES_V68).map(([k, p]) => `<option value="${k}">${p.label}</option>`).join("")}
        </select>
        <label class="swift-v68-check"><input id="swiftHeatmapPaletteReverseV68" type="checkbox"> Reverse</label>
      </div>
      <div class="swift-v68-row">
        <div id="swiftHeatmapPalettePreviewV68" class="swift-v68-preview"></div>
      </div>
    `;

    const after = q68("swiftGnssVisiblePanelV66") || q68("swiftPointDopPanelV65") || q68("swiftV57ModelRuleNote");
    if (after && after.parentElement) after.insertAdjacentElement("afterend", panel);
    else side.appendChild(panel);

    const saved = localStorage.getItem("swiftHeatmapPaletteV68") || "classic";
    const rev = localStorage.getItem("swiftHeatmapPaletteReverseV68") === "1";
    const sel = q68("swiftHeatmapPaletteSelectV68");
    if (sel && PALETTES_V68[saved]) sel.value = saved;
    const cb = q68("swiftHeatmapPaletteReverseV68");
    if (cb) cb.checked = rev;

    sel?.addEventListener("change", onChangeV68);
    cb?.addEventListener("change", onChangeV68);
    updatePreviewV68();
  }

  function addDockPaletteV68() {
    const dock = q68("swiftTimelineDockV64");
    if (!dock || q68("swiftDockPaletteSelectV68")) return;
    const row = dock.querySelector(".swift-v64-timeline-row:last-child") || dock;
    const label = document.createElement("span");
    label.className = "swift-v64-muted";
    label.textContent = "Color";
    const sel = document.createElement("select");
    sel.id = "swiftDockPaletteSelectV68";
    for (const [k, p] of Object.entries(PALETTES_V68)) {
      const o = document.createElement("option");
      o.value = k;
      o.textContent = p.label.replace(" (legacy)", "");
      sel.appendChild(o);
    }
    sel.value = getPaletteNameV68();
    sel.onchange = () => {
      const main = q68("swiftHeatmapPaletteSelectV68");
      if (main) main.value = sel.value;
      localStorage.setItem("swiftHeatmapPaletteV68", sel.value);
      updatePreviewV68();
      refreshMapV68();
    };
    row.appendChild(label);
    row.appendChild(sel);
  }

  function bootV68() {
    patchValueToColorV68();
    injectStyleV68();
    for (const delay of [300, 900, 1600, 2600]) {
      setTimeout(() => {
        patchValueToColorV68();
        ensurePaletteUiV68();
        addDockPaletteV68();
      }, delay);
    }
  }

  window.swiftRefreshHeatmapPaletteV68 = onChangeV68;
  readyV68(bootV68);
})();


/* =========================================================
 * SWIFT-TEC v6.9 heatmap value threshold editor
 * Lets the user edit the numeric breakpoints corresponding to colors.
 * ========================================================= */
(function () {
  const GROUPS_V69 = {
    tec: {
      label: "TEC [TECU]",
      unit: "TECU",
      defaults: [10, 30, 60, 120],
      colors: ["#00ff00", "#ffff00", "#ff9900", "#ff0000"],
    },
    gps: {
      label: "L1 ionospheric error [m]",
      unit: "m",
      defaults: [5, 10, 20, 40],
      colors: ["#00ff00", "#ffff00", "#ff9900", "#ff0000"],
    },
    dop: {
      label: "DOP",
      unit: "",
      defaults: [2, 4, 8, 16],
      colors: ["#00ff00", "#ffff00", "#ff9900", "#ff0000"],
    },
    doptec: {
      label: "DOP × L1 error [m]",
      unit: "m",
      defaults: [5, 10, 20, 40],
      colors: ["#00ff00", "#ffff00", "#ff9900", "#ff0000"],
    },
    satcount: {
      label: "Visible satellites",
      unit: "satellites",
      defaults: [4, 6, 8, 16],
      colors: ["#ff0000", "#ff9900", "#ffff00", "#00ff00"],
    },
  };

  let originalValueToColorV69 = null;
  let originalUpdateLegendV69 = null;

  function readyV69(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q69(id) { return document.getElementById(id); }

  function modeGroupV69() {
    const mode = (q69("mapModeSelect")?.value || "tec").toLowerCase();
    if (mode === "gps") return "gps";
    if (mode === "satcount") return "satcount";
    if (["gdop", "pdop", "hdop", "vdop", "tdop", "dop"].includes(mode)) return "dop";
    if (["gdoptec", "pdoptec", "hdoptec", "vdoptec", "tdoptec", "doptec"].includes(mode)) return "doptec";
    return "tec";
  }

  function loadAllLimitsV69() {
    try {
      const obj = JSON.parse(localStorage.getItem("swiftHeatmapThresholdsV69") || "{}");
      return obj && typeof obj === "object" ? obj : {};
    } catch {
      return {};
    }
  }

  function saveAllLimitsV69(obj) {
    localStorage.setItem("swiftHeatmapThresholdsV69", JSON.stringify(obj));
  }

  function limitsForGroupV69(group) {
    const defs = GROUPS_V69[group]?.defaults || GROUPS_V69.tec.defaults;
    const all = loadAllLimitsV69();
    const arr = Array.isArray(all[group]) ? all[group].map(Number).filter(Number.isFinite) : [];
    if (arr.length >= 4) return arr.slice(0, 4);
    return defs.slice();
  }

  function setLimitsForGroupV69(group, arr) {
    const nums = arr.map(Number).filter(Number.isFinite).slice(0, 4);
    if (nums.length !== 4) throw new Error("Enter four thresholds.");
    for (let i = 1; i < nums.length; i++) {
      if (nums[i] <= nums[i - 1]) throw new Error("Enter thresholds in ascending order.");
    }
    const all = loadAllLimitsV69();
    all[group] = nums;
    saveAllLimitsV69(all);
  }

  function resetLimitsForGroupV69(group) {
    const all = loadAllLimitsV69();
    delete all[group];
    saveAllLimitsV69(all);
  }

  function adjustedScaleV69(scale, group = modeGroupV69()) {
    const sorted = (scale || []).slice().sort((a, b) => Number(a.limit) - Number(b.limit));
    if (!sorted.length) return scale;
    const limits = limitsForGroupV69(group);
    const g = GROUPS_V69[group] || GROUPS_V69.tec;

    return sorted.map((item, idx) => ({
      limit: Number(limits[Math.min(idx, limits.length - 1)]),
      color: item.color || g.colors[Math.min(idx, g.colors.length - 1)] || "#ffffff",
    }));
  }

  function patchValueToColorV69() {
    if (originalValueToColorV69) return;
    if (typeof valueToColor !== "function") return;

    originalValueToColorV69 = valueToColor;
    valueToColor = function (v, scale) {
      try {
        return originalValueToColorV69(v, adjustedScaleV69(scale));
      } catch (e) {
        return originalValueToColorV69(v, scale);
      }
    };
    window.valueToColor = valueToColor;
  }

  function patchLegendV69() {
    if (originalUpdateLegendV69) return;
    if (typeof updateLegend !== "function") return;

    originalUpdateLegendV69 = updateLegend;
    updateLegend = function () {
      const ret = originalUpdateLegendV69.apply(this, arguments);
      setTimeout(repaintLegendV69, 20);
      return ret;
    };
    window.updateLegend = updateLegend;
  }

  function repaintLegendV69() {
    const canvas = q69("legendBar");
    if (!canvas || typeof valueToColor !== "function") return;
    const group = modeGroupV69();
    const g = GROUPS_V69[group] || GROUPS_V69.tec;
    const limits = limitsForGroupV69(group);
    const scale = limits.map((limit, idx) => ({
      limit,
      color: g.colors[idx] || g.colors[g.colors.length - 1] || "#ffffff",
    }));

    const labels = document.querySelector(".tec-legend-labels");
    if (labels) labels.innerHTML = `<span>${limits[0]}</span><span>${limits[limits.length - 1]}</span>`;

    const title = document.querySelector(".tec-legend-title");
    if (title && !title.textContent.includes(g.unit)) {
      // 既存の表示名はなるべく維持する。単位のないDOPは何もしない。
    }

    const ctx = canvas.getContext("2d");
    const minV = Number(limits[0]) || 0;
    const maxV = Number(limits[limits.length - 1]) || 1;
    for (let y = 0; y < canvas.height; y++) {
      const v = maxV - (maxV - minV) * (y / Math.max(1, canvas.height - 1));
      ctx.fillStyle = valueToColor(v, scale);
      ctx.fillRect(0, y, canvas.width, 1);
    }
  }

  function injectStyleV69() {
    if (q69("swiftHeatmapThresholdStyleV69")) return;
    const st = document.createElement("style");
    st.id = "swiftHeatmapThresholdStyleV69";
    st.textContent = `
      .swift-v69-card {
        margin-top: 10px;
        border: 1px solid #1f355a;
        border-radius: 14px;
        background: rgba(7, 14, 28, .98);
        padding: 10px;
      }
      .swift-v69-title {
        color: #eaf2ff;
        font-size: 13px;
        font-weight: 900;
      }
      .swift-v69-sub {
        color: #9fb0cc;
        font-size: 10px;
        line-height: 1.38;
        margin-top: 3px;
      }
      .swift-v69-row {
        display: flex;
        gap: 7px;
        align-items: center;
        flex-wrap: wrap;
        margin-top: 8px;
      }
      .swift-v69-select,
      .swift-v69-input {
        background: #061020;
        border: 1px solid #2a4774;
        color: #eaf2ff;
        border-radius: 9px;
        padding: 6px 8px;
        font-size: 11px;
      }
      .swift-v69-input {
        width: 68px;
      }
      .swift-v69-btn {
        border-radius: 9px;
        border: 1px solid #3b82f6;
        background: #1d4ed8;
        color: white;
        padding: 6px 9px;
        font-size: 11px;
        font-weight: 750;
        cursor: pointer;
      }
      .swift-v69-btn.secondary {
        border-color: #334155;
        background: #0f172a;
      }
      .swift-v69-chip {
        font-size: 10px;
        color: #dbeafe;
        border: 1px solid #1f355a;
        background: #061020;
        padding: 4px 7px;
        border-radius: 999px;
      }
      .swift-v69-mini-preview {
        display: flex;
        width: 100%;
        height: 12px;
        border: 1px solid #1f355a;
        border-radius: 999px;
        overflow: hidden;
        background: #020617;
      }
      .swift-v69-mini-preview span {
        flex: 1 1 auto;
      }
    `;
    document.head.appendChild(st);
  }

  function updateInputsV69() {
    const group = q69("swiftHeatmapThresholdGroupV69")?.value || modeGroupV69();
    const limits = limitsForGroupV69(group);
    for (let i = 0; i < 4; i++) {
      const el = q69(`swiftHeatmapThreshold${i + 1}V69`);
      if (el) el.value = limits[i];
    }
    const unit = q69("swiftHeatmapThresholdUnitV69");
    if (unit) unit.textContent = GROUPS_V69[group]?.unit || "";

    const prev = q69("swiftHeatmapThresholdPreviewV69");
    if (prev) {
      const colors = GROUPS_V69[group]?.colors || GROUPS_V69.tec.colors;
      prev.innerHTML = colors.map(c => `<span style="background:${c}"></span>`).join("");
    }
  }

  function applyThresholdsV69() {
    try {
      const group = q69("swiftHeatmapThresholdGroupV69")?.value || modeGroupV69();
      const vals = [1, 2, 3, 4].map(i => Number(q69(`swiftHeatmapThreshold${i}V69`)?.value));
      setLimitsForGroupV69(group, vals);
      updateInputsV69();
      refreshMapV69();
    } catch (e) {
      alert(e.message);
    }
  }

  function resetThresholdsV69() {
    const group = q69("swiftHeatmapThresholdGroupV69")?.value || modeGroupV69();
    resetLimitsForGroupV69(group);
    updateInputsV69();
    refreshMapV69();
  }

  function syncGroupToCurrentModeV69() {
    const sel = q69("swiftHeatmapThresholdGroupV69");
    if (sel) sel.value = modeGroupV69();
    updateInputsV69();
  }

  function refreshMapV69() {
    patchValueToColorV69();
    patchLegendV69();
    try { if (typeof updateLegend === "function") updateLegend(); } catch {}
    try { if (typeof requestDraw === "function") requestDraw(); } catch {}
    setTimeout(() => {
      try { repaintLegendV69(); } catch {}
      try { if (typeof requestDraw === "function") requestDraw(); } catch {}
    }, 120);
  }

  function ensureThresholdUiV69() {
    const side = q69("swiftAccuracySide") || document.querySelector(".sidebar");
    if (!side || q69("swiftHeatmapThresholdPanelV69")) return;

    const panel = document.createElement("div");
    panel.id = "swiftHeatmapThresholdPanelV69";
    panel.className = "swift-v69-card";
    panel.innerHTML = `
      <div class="swift-v69-title">Heatmap Thresholds</div>
      <div class="swift-v69-sub">
        Set color thresholds from low to high. Calculated values stay unchanged.
      </div>
      <div class="swift-v69-row">
        <select id="swiftHeatmapThresholdGroupV69" class="swift-v69-select">
          ${Object.entries(GROUPS_V69).map(([k, g]) => `<option value="${k}">${g.label}</option>`).join("")}
        </select>
        <button class="swift-v69-btn secondary" id="swiftHeatmapThresholdCurrentV69">Current mode</button>
      </div>
      <div class="swift-v69-row">
        <span class="swift-v69-chip">1</span><input id="swiftHeatmapThreshold1V69" class="swift-v69-input" type="number" step="0.1">
        <span class="swift-v69-chip">2</span><input id="swiftHeatmapThreshold2V69" class="swift-v69-input" type="number" step="0.1">
        <span class="swift-v69-chip">3</span><input id="swiftHeatmapThreshold3V69" class="swift-v69-input" type="number" step="0.1">
        <span class="swift-v69-chip">4</span><input id="swiftHeatmapThreshold4V69" class="swift-v69-input" type="number" step="0.1">
        <span class="swift-v69-chip" id="swiftHeatmapThresholdUnitV69"></span>
      </div>
      <div class="swift-v69-row">
        <button class="swift-v69-btn" id="swiftHeatmapThresholdApplyV69">Apply</button>
        <button class="swift-v69-btn secondary" id="swiftHeatmapThresholdResetV69">Defaults</button>
      </div>
      <div class="swift-v69-row">
        <div id="swiftHeatmapThresholdPreviewV69" class="swift-v69-mini-preview"></div>
      </div>
    `;

    const after = q69("swiftHeatmapPalettePanelV68") || q69("swiftGnssVisiblePanelV66") || q69("swiftPointDopPanelV65");
    if (after && after.parentElement) after.insertAdjacentElement("afterend", panel);
    else side.appendChild(panel);

    q69("swiftHeatmapThresholdGroupV69")?.addEventListener("change", updateInputsV69);
    q69("swiftHeatmapThresholdCurrentV69")?.addEventListener("click", syncGroupToCurrentModeV69);
    q69("swiftHeatmapThresholdApplyV69")?.addEventListener("click", applyThresholdsV69);
    q69("swiftHeatmapThresholdResetV69")?.addEventListener("click", resetThresholdsV69);

    syncGroupToCurrentModeV69();
  }

  function patchMapModeChangeV69() {
    const sel = q69("mapModeSelect");
    if (!sel || sel.dataset.v69Patched) return;
    sel.dataset.v69Patched = "1";
    sel.addEventListener("change", () => {
      syncGroupToCurrentModeV69();
      setTimeout(refreshMapV69, 0);
    });
  }

  function bootV69() {
    patchValueToColorV69();
    patchLegendV69();
    injectStyleV69();
    for (const delay of [300, 900, 1600, 2600]) {
      setTimeout(() => {
        patchValueToColorV69();
        patchLegendV69();
        ensureThresholdUiV69();
        patchMapModeChangeV69();
        repaintLegendV69();
      }, delay);
    }
  }

  window.swiftApplyHeatmapThresholdsV69 = applyThresholdsV69;
  readyV69(bootV69);
})();


/* =========================================================
 * SWIFT-TEC v7.0 DOP graph fullscreen mode
 * Adds fullscreen/focus mode to the selected-point DOP graph panel.
 * ========================================================= */
(function () {
  function readyV70(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q70(id) { return document.getElementById(id); }

  function injectStyleV70() {
    if (q70("swiftDopGraphFullscreenStyleV70")) return;
    const st = document.createElement("style");
    st.id = "swiftDopGraphFullscreenStyleV70";
    st.textContent = `
      body.swift-dop-graph-fs-on {
        overflow: hidden !important;
      }

      body.swift-dop-graph-fs-on #swiftPointDopPanelV65 {
        position: fixed !important;
        inset: 0 !important;
        z-index: 2147483600 !important;
        width: 100vw !important;
        height: 100vh !important;
        max-height: 100vh !important;
        margin: 0 !important;
        padding: 14px !important;
        border-radius: 0 !important;
        background: #020617 !important;
        display: flex !important;
        flex-direction: column !important;
        overflow: hidden !important;
      }

      body.swift-dop-graph-fs-on #swiftPointDopCanvasV65 {
        flex: 1 1 auto !important;
        width: 100% !important;
        height: auto !important;
        min-height: 0 !important;
        max-height: none !important;
        margin-top: 10px !important;
      }

      body.swift-dop-graph-fs-on #swiftPointDopPanelV65 .swift-v65-kpi {
        flex: 0 0 auto !important;
      }

      body.swift-dop-graph-fs-on #swiftPointDopPanelV65 .swift-v65-title {
        font-size: 18px !important;
      }

      body.swift-dop-graph-fs-on #swiftPointDopFsBtnV70 {
        background: #b91c1c !important;
        border-color: #fecaca !important;
        color: white !important;
      }

      #swiftPointDopFsBtnV70 {
        border-radius: 9px;
        border: 1px solid #60a5fa;
        background: #1d4ed8;
        color: white;
        padding: 6px 9px;
        font-size: 11px;
        font-weight: 800;
        cursor: pointer;
      }

      #swiftPointDopFsBtnV70:hover {
        filter: brightness(1.12);
      }

      @media (max-width: 800px) {
        body.swift-dop-graph-fs-on #swiftPointDopPanelV65 {
          padding: 10px !important;
        }
        body.swift-dop-graph-fs-on #swiftPointDopPanelV65 .swift-v65-row {
          gap: 5px !important;
        }
      }
    `;
    document.head.appendChild(st);
  }

  function rerenderGraphV70() {
    for (const delay of [0, 80, 180, 360, 800]) {
      setTimeout(() => {
        try { window.dispatchEvent(new Event("resize")); } catch {}
        try { window.swiftRenderPointDopGraphV65?.(); } catch {}
      }, delay);
    }
  }

  function updateButtonV70() {
    const btn = q70("swiftPointDopFsBtnV70");
    if (!btn) return;
    const on = document.body.classList.contains("swift-dop-graph-fs-on");
    btn.textContent = on ? "↙ Normal view" : "⛶ Chart fullscreen";
  }

  function toggleDopGraphFullscreenV70() {
    const panel = q70("swiftPointDopPanelV65");
    if (!panel) return;
    document.body.classList.toggle("swift-dop-graph-fs-on");
    updateButtonV70();
    rerenderGraphV70();
  }

  function ensureButtonV70() {
    const panel = q70("swiftPointDopPanelV65");
    if (!panel || q70("swiftPointDopFsBtnV70")) return;

    const rows = panel.querySelectorAll(".swift-v65-row");
    const row = rows[0] || panel;
    const btn = document.createElement("button");
    btn.id = "swiftPointDopFsBtnV70";
    btn.type = "button";
    btn.textContent = "⛶ Chart fullscreen";
    btn.onclick = toggleDopGraphFullscreenV70;
    row.appendChild(btn);
  }

  function bootV70() {
    injectStyleV70();
    for (const delay of [400, 1000, 1800, 3000]) {
      setTimeout(() => {
        ensureButtonV70();
        updateButtonV70();
      }, delay);
    }

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && document.body.classList.contains("swift-dop-graph-fs-on")) {
        document.body.classList.remove("swift-dop-graph-fs-on");
        updateButtonV70();
        rerenderGraphV70();
      }
    });
  }

  window.swiftTogglePointDopGraphFullscreenV70 = toggleDopGraphFullscreenV70;
  readyV70(bootV70);
})();


/* =========================================================
 * SWIFT-TEC v7.1 linked heatmap color/value scale
 * Makes the numeric threshold editor use the same palette colors.
 * Color palette + threshold values are treated as one linked scale.
 * ========================================================= */
(function () {
  const PALETTES_V71 = {
    classic: ["#2f55ff", "#46d9ff", "#fff176", "#ff2f2f"],
    turbo: ["#30123b", "#4665d9", "#37a8fa", "#1ae4b6", "#72fe5f", "#d1e834", "#fe9b2d", "#e43d30", "#7a0403"],
    viridis: ["#440154", "#46327e", "#365c8d", "#277f8e", "#1fa187", "#4ac16d", "#a0da39", "#fde725"],
    plasma: ["#0d0887", "#5b02a3", "#9a179b", "#cb4679", "#ed7953", "#fb9f3a", "#fdca26", "#f0f921"],
    blueRed: ["#1d4ed8", "#38bdf8", "#ffffff", "#facc15", "#dc2626"],
    greenRed: ["#16a34a", "#bef264", "#facc15", "#f97316", "#dc2626"],
    gray: ["#020617", "#334155", "#94a3b8", "#e5e7eb", "#ffffff"],
    night: ["#000014", "#16213e", "#0f9b8e", "#f4d35e", "#ee4266", "#ffffff"],
    monoBlue: ["#020617", "#0f172a", "#1e3a8a", "#2563eb", "#38bdf8", "#e0f2fe"],
    purpleGold: ["#1e103d", "#4c1d95", "#7e22ce", "#c084fc", "#fde68a", "#f59e0b"],
  };

  const GROUPS_V71 = {
    tec: { label: "TEC [TECU]", unit: "TECU" },
    gps: { label: "L1 ionospheric error [m]", unit: "m" },
    dop: { label: "DOP", unit: "" },
    doptec: { label: "DOP × L1 error [m]", unit: "m" },
    satcount: { label: "Visible satellites", unit: "satellites" },
  };

  function readyV71(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q71(id) { return document.getElementById(id); }

  function hexToRgbV71(hex) {
    let h = String(hex || "").replace("#", "").trim();
    if (h.length === 3) h = h.split("").map(c => c + c).join("");
    const n = parseInt(h, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function rgbToHexV71(r, g, b) {
    const h = n => Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, "0");
    return `#${h(r)}${h(g)}${h(b)}`;
  }
  function lerpV71(a, b, t) { return a + (b - a) * t; }

  function sampleColorsV71(colors, n = 4) {
    if (!colors || !colors.length) colors = PALETTES_V71.classic;
    if (n <= 1) return [colors[0]];
    const out = [];
    for (let k = 0; k < n; k++) {
      const x = (k / (n - 1)) * (colors.length - 1);
      const i0 = Math.floor(x);
      const i1 = Math.min(colors.length - 1, i0 + 1);
      const f = x - i0;
      const a = hexToRgbV71(colors[i0]);
      const b = hexToRgbV71(colors[i1]);
      out.push(rgbToHexV71(
        lerpV71(a[0], b[0], f),
        lerpV71(a[1], b[1], f),
        lerpV71(a[2], b[2], f)
      ));
    }
    return out;
  }

  function currentPaletteColorsV71(n = 4) {
    const name = q71("swiftHeatmapPaletteSelectV68")?.value || localStorage.getItem("swiftHeatmapPaletteV68") || "classic";
    let colors = (PALETTES_V71[name] || PALETTES_V71.classic).slice();
    const rev = q71("swiftHeatmapPaletteReverseV68")?.checked || localStorage.getItem("swiftHeatmapPaletteReverseV68") === "1";
    if (rev) colors = colors.reverse();
    return sampleColorsV71(colors, n);
  }

  function activeThresholdGroupV71() {
    return q71("swiftHeatmapThresholdGroupV69")?.value || "tec";
  }

  function thresholdValuesV71() {
    return [1, 2, 3, 4].map(i => Number(q71(`swiftHeatmapThreshold${i}V69`)?.value)).filter(Number.isFinite);
  }

  function injectStyleV71() {
    if (q71("swiftLinkedColorScaleStyleV71")) return;
    const st = document.createElement("style");
    st.id = "swiftLinkedColorScaleStyleV71";
    st.textContent = `
      #swiftLinkedColorScaleV71 {
        margin-top: 8px;
        border: 1px solid #1f355a;
        border-radius: 12px;
        background: #020617;
        padding: 8px;
      }
      .swift-v71-title {
        color: #eaf2ff;
        font-size: 11px;
        font-weight: 850;
        margin-bottom: 6px;
      }
      .swift-v71-scale {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 4px;
      }
      .swift-v71-seg {
        border: 1px solid #1f355a;
        border-radius: 10px;
        overflow: hidden;
        background: #061020;
      }
      .swift-v71-color {
        height: 16px;
      }
      .swift-v71-val {
        padding: 5px 4px;
        font-size: 10px;
        text-align: center;
        color: #dbeafe;
        white-space: nowrap;
      }
      .swift-v71-note {
        margin-top: 6px;
        color: #9fb0cc;
        font-size: 10px;
        line-height: 1.35;
      }
    `;
    document.head.appendChild(st);
  }

  function ensureLinkedPanelV71() {
    const thresholdPanel = q71("swiftHeatmapThresholdPanelV69");
    if (!thresholdPanel || q71("swiftLinkedColorScaleV71")) return;

    const div = document.createElement("div");
    div.id = "swiftLinkedColorScaleV71";
    div.innerHTML = `
      <div class="swift-v71-title">Color / Value Mapping</div>
      <div id="swiftLinkedScaleSegmentsV71" class="swift-v71-scale"></div>
      <div class="swift-v71-note">
        The heatmap uses the palette and thresholds according to this mapping.
      </div>
    `;
    thresholdPanel.appendChild(div);
  }

  function updateLinkedScaleV71() {
    ensureLinkedPanelV71();

    const box = q71("swiftLinkedScaleSegmentsV71");
    if (!box) return;

    const vals = thresholdValuesV71();
    const colors = currentPaletteColorsV71(4);
    const group = activeThresholdGroupV71();
    const unit = GROUPS_V71[group]?.unit || "";

    box.innerHTML = [0, 1, 2, 3].map(i => {
      const v = vals[i];
      return `<div class="swift-v71-seg">
        <div class="swift-v71-color" style="background:${colors[i]}"></div>
        <div class="swift-v71-val">${Number.isFinite(v) ? v : "--"} ${unit}</div>
      </div>`;
    }).join("");

    // Also make v6.9 threshold preview match the selected palette.
    const oldPreview = q71("swiftHeatmapThresholdPreviewV69");
    if (oldPreview) {
      oldPreview.innerHTML = colors.map(c => `<span style="background:${c}"></span>`).join("");
    }
  }

  function attachEventsV71() {
    const ids = [
      "swiftHeatmapPaletteSelectV68",
      "swiftHeatmapPaletteReverseV68",
      "swiftHeatmapThresholdGroupV69",
      "swiftHeatmapThreshold1V69",
      "swiftHeatmapThreshold2V69",
      "swiftHeatmapThreshold3V69",
      "swiftHeatmapThreshold4V69",
    ];
    for (const id of ids) {
      const el = q71(id);
      if (!el || el.dataset.v71Linked) continue;
      el.dataset.v71Linked = "1";
      el.addEventListener("input", updateLinkedScaleV71);
      el.addEventListener("change", updateLinkedScaleV71);
    }

    const apply = q71("swiftHeatmapThresholdApplyV69");
    if (apply && !apply.dataset.v71Linked) {
      apply.dataset.v71Linked = "1";
      apply.addEventListener("click", () => setTimeout(updateLinkedScaleV71, 80));
    }
    const reset = q71("swiftHeatmapThresholdResetV69");
    if (reset && !reset.dataset.v71Linked) {
      reset.dataset.v71Linked = "1";
      reset.addEventListener("click", () => setTimeout(updateLinkedScaleV71, 80));
    }
  }

  function bootV71() {
    injectStyleV71();
    for (const delay of [500, 1000, 1800, 3000]) {
      setTimeout(() => {
        ensureLinkedPanelV71();
        attachEventsV71();
        updateLinkedScaleV71();
      }, delay);
    }
    setInterval(() => {
      attachEventsV71();
      updateLinkedScaleV71();
    }, 1500);
  }

  window.swiftUpdateLinkedHeatmapScaleV71 = updateLinkedScaleV71;
  readyV71(bootV71);
})();


/* =========================================================
 * SWIFT-TEC v7.2 accuracy monitor fullscreen mode
 * Adds fullscreen/focus mode to the hit-rate / accuracy monitor.
 * ========================================================= */
(function () {
  function readyV72(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q72(id) { return document.getElementById(id); }

  function injectStyleV72() {
    if (q72("swiftAccuracyFullscreenStyleV72")) return;
    const st = document.createElement("style");
    st.id = "swiftAccuracyFullscreenStyleV72";
    st.textContent = `
      body.swift-accuracy-fs-on {
        overflow: hidden !important;
      }

      body.swift-accuracy-fs-on #swiftAccuracyMain {
        position: fixed !important;
        inset: 0 !important;
        z-index: 2147483600 !important;
        width: 100vw !important;
        height: 100vh !important;
        max-height: 100vh !important;
        margin: 0 !important;
        padding: 14px !important;
        border-radius: 0 !important;
        background: #020617 !important;
        overflow: auto !important;
        display: block !important;
      }

      body.swift-accuracy-fs-on #swiftAccuracyMain .swift-v52-card,
      body.swift-accuracy-fs-on #swiftAccuracyMain .swift-v62-card {
        margin-left: auto !important;
        margin-right: auto !important;
        max-width: 1800px !important;
      }

      body.swift-accuracy-fs-on #swiftAccuracyMain canvas {
        max-height: none !important;
      }

      body.swift-accuracy-fs-on #swiftAccuracyFsBtnV72 {
        background: #b91c1c !important;
        border-color: #fecaca !important;
        color: white !important;
      }

      #swiftAccuracyFsBtnV72,
      #swiftAccuracyFsExitBtnV72 {
        border-radius: 9px;
        border: 1px solid #60a5fa;
        background: #1d4ed8;
        color: white;
        padding: 6px 9px;
        font-size: 11px;
        font-weight: 800;
        cursor: pointer;
      }

      #swiftAccuracyFsExitBtnV72 {
        display: none;
        position: fixed;
        top: 14px;
        left: 14px;
        z-index: 2147483640;
        background: #b91c1c;
        border-color: #fecaca;
        box-shadow: 0 10px 24px rgba(0,0,0,.42);
      }

      body.swift-accuracy-fs-on #swiftAccuracyFsExitBtnV72 {
        display: inline-flex !important;
      }

      #swiftAccuracyFsBtnV72:hover,
      #swiftAccuracyFsExitBtnV72:hover {
        filter: brightness(1.12);
      }

      @media (max-width: 900px) {
        body.swift-accuracy-fs-on #swiftAccuracyMain {
          padding: 10px !important;
        }
      }
    `;
    document.head.appendChild(st);
  }

  function forceChartResizeV72() {
    for (const delay of [0, 80, 180, 360, 800, 1200]) {
      setTimeout(() => {
        try { window.dispatchEvent(new Event("resize")); } catch {}
        try { window.swiftLoadFailureAnalysis?.(); } catch {}
        try { window.renderKpAiPanel?.(); } catch {}
      }, delay);
    }
  }

  function updateButtonV72() {
    const on = document.body.classList.contains("swift-accuracy-fs-on");
    const btn = q72("swiftAccuracyFsBtnV72");
    if (btn) btn.textContent = on ? "↙ Normal view" : "⛶ Accuracy monitor fullscreen";
  }

  function toggleAccuracyFullscreenV72() {
    const target = q72("swiftAccuracyMain");
    if (!target) return;
    document.body.classList.toggle("swift-accuracy-fs-on");
    updateButtonV72();
    forceChartResizeV72();
  }

  function exitAccuracyFullscreenV72() {
    document.body.classList.remove("swift-accuracy-fs-on");
    updateButtonV72();
    forceChartResizeV72();
  }

  function ensureButtonV72() {
    const main = q72("swiftAccuracyMain");
    if (!main || q72("swiftAccuracyFsBtnV72")) return;

    const firstTitle = main.querySelector(".swift-v52-title, .swift-v62-title, .card-header, h2");
    const btn = document.createElement("button");
    btn.id = "swiftAccuracyFsBtnV72";
    btn.type = "button";
    btn.textContent = "⛶ Accuracy monitor fullscreen";
    btn.onclick = toggleAccuracyFullscreenV72;

    if (firstTitle && firstTitle.parentElement) {
      firstTitle.parentElement.appendChild(btn);
    } else {
      main.insertBefore(btn, main.firstChild);
    }

    const exit = document.createElement("button");
    exit.id = "swiftAccuracyFsExitBtnV72";
    exit.type = "button";
    exit.textContent = "↙ Normal view";
    exit.onclick = exitAccuracyFullscreenV72;
    document.body.appendChild(exit);

    updateButtonV72();
  }

  function bootV72() {
    injectStyleV72();

    for (const delay of [400, 1000, 1800, 3000]) {
      setTimeout(() => {
        ensureButtonV72();
        updateButtonV72();
      }, delay);
    }

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && document.body.classList.contains("swift-accuracy-fs-on")) {
        exitAccuracyFullscreenV72();
      }
    });
  }

  window.swiftToggleAccuracyFullscreenV72 = toggleAccuracyFullscreenV72;
  window.swiftExitAccuracyFullscreenV72 = exitAccuracyFullscreenV72;
  readyV72(bootV72);
})();


/* =========================================================
 * SWIFT-TEC v7.3 forecast extension + coefficient Excel +
 * operational hit rate by forecast lead day.
 * ========================================================= */
(function () {
  let operationalHitDataV73 = null;

  function readyV73(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q73(id) { return document.getElementById(id); }

  function injectStyleV73() {
    if (q73("swiftV73Style")) return;
    const st = document.createElement("style");
    st.id = "swiftV73Style";
    st.textContent = `
      .swift-v73-card {
        margin-top: 10px;
        border: 1px solid #1f355a;
        border-radius: 14px;
        background: rgba(7, 14, 28, .98);
        padding: 10px;
      }
      .swift-v73-title {
        color: #eaf2ff;
        font-size: 13px;
        font-weight: 900;
      }
      .swift-v73-sub {
        color: #9fb0cc;
        font-size: 10px;
        line-height: 1.38;
        margin-top: 3px;
      }
      .swift-v73-row {
        display: flex;
        gap: 7px;
        align-items: center;
        flex-wrap: wrap;
        margin-top: 8px;
      }
      .swift-v73-btn,
      .swift-v73-select {
        border-radius: 9px;
        border: 1px solid #3b82f6;
        background: #1d4ed8;
        color: white;
        padding: 6px 9px;
        font-size: 11px;
        font-weight: 750;
      }
      .swift-v73-select {
        background: #061020;
        border-color: #2a4774;
        color: #eaf2ff;
        font-weight: 500;
      }
      .swift-v73-btn.secondary {
        border-color: #334155;
        background: #0f172a;
      }
      #swiftOperationalHitCanvasV73 {
        width: 100%;
        height: 185px;
        border: 1px solid #1f355a;
        border-radius: 12px;
        background: #030712;
        display: block;
        margin-top: 8px;
      }
      .swift-v73-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 6px;
        margin-top: 8px;
      }
      .swift-v73-kpi {
        border: 1px solid #1f355a;
        background: #061020;
        border-radius: 10px;
        padding: 7px;
      }
      .swift-v73-kpi-label {
        color: #8ba0c2;
        font-size: 9px;
      }
      .swift-v73-kpi-value {
        color: #f8fafc;
        font-size: 14px;
        font-weight: 900;
        margin-top: 3px;
      }
      #swiftCoeffExcelStatusV73,
      #swiftOperationalHitStatusV73 {
        color: #c8d8f2;
        font-size: 10px;
        margin-top: 6px;
        line-height: 1.35;
      }
    `;
    document.head.appendChild(st);
  }

  function loadSheetJsV73() {
    return new Promise((resolve, reject) => {
      if (window.XLSX) return resolve();
      const urls = [
        "https://cdn.jsdelivr.net/npm/xlsx@0.18.5/dist/xlsx.full.min.js",
        "https://unpkg.com/xlsx@0.18.5/dist/xlsx.full.min.js"
      ];
      let i = 0;
      const next = () => {
        if (window.XLSX) return resolve();
        if (i >= urls.length) return reject(new Error("SheetJS failed to load."));
        const s = document.createElement("script");
        s.src = urls[i++];
        s.async = true;
        s.onload = () => window.XLSX ? resolve() : next();
        s.onerror = next;
        document.head.appendChild(s);
      };
      next();
    });
  }

  function asNumberV73(v) {
    const n = Number(v);
    return Number.isFinite(n) ? n : "";
  }

  function coeffMonthV73(doc, month) {
    const root = doc?.coefficients_grid || doc?.grid_coefficients || doc?.coefficients || {};
    return root[String(month)] || root[month] || null;
  }

  function getCellV73(arr, i, j) {
    return asNumberV73(arr?.[i]?.[j]);
  }

  function buildCoefficientRowsV73(doc) {
    const latArr = doc?.lat_arr || doc?.latArr || [];
    const lonArr = doc?.lon_arr || doc?.lonArr || [];
    const nLat = Number(doc?.n_lat || doc?.nLat || latArr.length || 0);
    const nLon = Number(doc?.n_lon || doc?.nLon || lonArr.length || 0);
    if (!nLat || !nLon) throw new Error("No latitude/longitude grid information in kp_grid_coefficients.json.");

    const rows = [];
    for (let month = 1; month <= 12; month++) {
      const m = coeffMonthV73(doc, month);
      if (!m) continue;
      for (let i = 0; i < nLat; i++) {
        for (let j = 0; j < nLon; j++) {
          rows.push({
            month,
            lat_index: i,
            lon_index: j,
            lat: asNumberV73(latArr[i]),
            lon: asNumberV73(lonArr[j]),
            k0: getCellV73(m.k0, i, j),
            k1: getCellV73(m.k1, i, j),
            k2: getCellV73(m.k2, i, j),
            k3: getCellV73(m.k3, i, j),
            sample_count: getCellV73(m.sample_count, i, j),
            updated: getCellV73(m.updated, i, j),
          });
        }
      }
    }
    return rows;
  }

  function buildMonthSheetsV73(wb, doc) {
    const latArr = doc?.lat_arr || doc?.latArr || [];
    const lonArr = doc?.lon_arr || doc?.lonArr || [];
    const nLat = Number(doc?.n_lat || doc?.nLat || latArr.length || 0);
    const nLon = Number(doc?.n_lon || doc?.nLon || lonArr.length || 0);

    for (let month = 1; month <= 12; month++) {
      const m = coeffMonthV73(doc, month);
      if (!m) continue;
      const rows = [];
      for (let i = 0; i < nLat; i++) {
        for (let j = 0; j < nLon; j++) {
          rows.push({
            lat: asNumberV73(latArr[i]),
            lon: asNumberV73(lonArr[j]),
            k0: getCellV73(m.k0, i, j),
            k1: getCellV73(m.k1, i, j),
            k2: getCellV73(m.k2, i, j),
            k3: getCellV73(m.k3, i, j),
            sample_count: getCellV73(m.sample_count, i, j),
            updated: getCellV73(m.updated, i, j),
          });
        }
      }
      XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(rows), `M${String(month).padStart(2, "0")}`);
    }
  }

  async function exportGridCoefficientsExcelV73() {
    const status = q73("swiftCoeffExcelStatusV73");
    try {
      if (status) status.textContent = "Loading grid-cell empirical coefficients…";
      await loadSheetJsV73();

      const res = await fetch("data/ai/kp_grid_coefficients.json", { cache: "no-store" });
      if (!res.ok) throw new Error(`kp_grid_coefficients.json  cannot be read: HTTP ${res.status}`);
      const doc = await res.json();

      const rows = buildCoefficientRowsV73(doc);
      if (!rows.length) throw new Error("No coefficient data to export. Run Train Kp AI Corrector.");

      const summary = [
        ["version", doc.version || ""],
        ["updated_utc", doc.updated_utc || ""],
        ["model_rule", doc.model_rule || ""],
        ["formula", doc.formula || ""],
        ["n_lat", doc.n_lat || doc.nLat || ""],
        ["n_lon", doc.n_lon || doc.nLon || ""],
        ["train_days", doc.train_days || ""],
        ["pair_hours", doc.pair_hours || ""],
        ["min_cell_samples", doc.min_cell_samples || ""],
        ["blend_alpha", doc.blend_alpha || ""],
        ["ridge", doc.ridge || ""],
        ["correction_clip_tecu", doc.correction_clip_tecu || ""],
        ["row_count", rows.length],
      ];

      const wb = XLSX.utils.book_new();
      XLSX.utils.book_append_sheet(wb, XLSX.utils.aoa_to_sheet(summary), "Summary");
      XLSX.utils.book_append_sheet(wb, XLSX.utils.json_to_sheet(rows), "All Grid Coefficients");
      buildMonthSheetsV73(wb, doc);

      const dt = new Date().toISOString().slice(0, 10).replaceAll("-", "");
      XLSX.writeFile(wb, `swifttec_grid_kp_coefficients_monthly_${dt}.xlsx`);
      if (status) status.textContent = `Excel export complete: ${rows.length} rows / updated=${doc.updated_utc || "--"}`;
    } catch (e) {
      console.error(e);
      if (status) status.textContent = "Excel export failed: " + e.message;
      alert("Excel export failed: " + e.message);
    }
  }

  function pctV73(v) {
    const n = Number(v);
    return Number.isFinite(n) ? `${(n * 100).toFixed(1)}%` : "--";
  }
  function numV73(v, d = 2) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(d) : "--";
  }

  async function loadOperationalHitRateV73() {
    const status = q73("swiftOperationalHitStatusV73");
    try {
      if (status) status.textContent = "Loading operational hit-rate data…";
      const res = await fetch("data/ai/operational_hit_rate.json", { cache: "no-store" });
      if (!res.ok) throw new Error(`operational_hit_rate.json  is unavailable: HTTP ${res.status}`);
      operationalHitDataV73 = await res.json();
      if (status) {
        const cold = operationalHitDataV73.cold_start_backfill_used_in_score ? " / initial Kp history backfill included" : "";
        const akp = operationalHitDataV73.actual_kp_count ? ` / actualKp=${operationalHitDataV73.actual_kp_count}` : "";
        const reason = operationalHitDataV73.reason ? ` / ${operationalHitDataV73.reason}` : "";
        status.textContent = `updated=${operationalHitDataV73.updated_utc || "--"} / issue=${operationalHitDataV73.forecast_issue_count || 0}${akp}${cold}${reason}`;
      }
    } catch (e) {
      operationalHitDataV73 = null;
      if (status) status.textContent = "Not generated. Run Fetch Kp Forecast Archive and Score.";
    }
    renderOperationalHitGraphV73();
  }

  function currentThresholdV73() {
    return q73("swiftOperationalThresholdV73")?.value || "5";
  }

  function leadSummaryV73(leadDay, threshold) {
    const d = operationalHitDataV73?.by_lead_day?.[String(leadDay)];
    if (!d) return null;
    return d.thresholds?.[String(threshold)] || d;
  }

  function renderOperationalHitGraphV73() {
    const canvas = q73("swiftOperationalHitCanvasV73");
    if (!canvas) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, Math.floor(rect.width * dpr));
    const h = Math.max(170, Math.floor(rect.height * dpr));
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#030712";
    ctx.fillRect(0, 0, w, h);

    const threshold = currentThresholdV73();
    const leads = [1, 2, 3, 4];
    const rows = leads.map(lead => {
      const s = leadSummaryV73(lead, threshold) || {};
      return {
        lead,
        hit: Number(s.corrected_hit_rate),
        raw: Number(s.raw_hit_rate),
        n: Number(s.sample_count || 0),
        rmse: Number(s.corrected_rmse),
      };
    });

    const title = `Operational hit rate using forecast Kp ±${threshold} TECU`;
    ctx.font = `${13 * dpr}px system-ui`;
    ctx.fillStyle = "#dbeafe";
    ctx.fillText(title, 12 * dpr, 20 * dpr);

    if (!operationalHitDataV73) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = `${11 * dpr}px system-ui`;
      ctx.fillText("No data generated. Run Fetch Kp Forecast Archive and Score in Actions.", 14 * dpr, 60 * dpr);
      updateOperationalKpisV73(rows);
      return;
    }

    const pad = { l: 34 * dpr, r: 14 * dpr, t: 34 * dpr, b: 30 * dpr };
    const x0 = pad.l, x1 = w - pad.r, y0 = pad.t, y1 = h - pad.b;

    ctx.strokeStyle = "rgba(148,163,184,.22)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = y1 - (y1 - y0) * i / 4;
      ctx.beginPath();
      ctx.moveTo(x0, y);
      ctx.lineTo(x1, y);
      ctx.stroke();
      ctx.fillStyle = "#73839e";
      ctx.font = `${9 * dpr}px system-ui`;
      ctx.fillText(`${i * 25}%`, 4 * dpr, y + 3 * dpr);
    }

    const barW = (x1 - x0) / leads.length * 0.54;
    rows.forEach((r, idx) => {
      const cx = x0 + (idx + 0.5) * (x1 - x0) / leads.length;
      const hit = Number.isFinite(r.hit) ? Math.max(0, Math.min(1, r.hit)) : 0;
      const bh = (y1 - y0) * hit;
      ctx.fillStyle = r.n > 0 ? "#60a5fa" : "#334155";
      ctx.fillRect(cx - barW / 2, y1 - bh, barW, bh);
      ctx.fillStyle = "#dbeafe";
      ctx.font = `${10 * dpr}px system-ui`;
      ctx.fillText(`${r.lead} days ahead`, cx - 16 * dpr, y1 + 15 * dpr);
      ctx.fillStyle = "#f8fafc";
      ctx.font = `${10 * dpr}px system-ui`;
      ctx.fillText(r.n > 0 ? pctV73(r.hit) : "N=0", cx - 18 * dpr, y1 - bh - 5 * dpr);
    });

    updateOperationalKpisV73(rows);
  }

  function updateOperationalKpisV73(rows) {
    for (const r of rows) {
      const el = q73(`swiftOperationalLead${r.lead}V73`);
      if (!el) continue;
      el.innerHTML = `
        <div class="swift-v73-kpi-label">${r.lead} days ahead</div>
        <div class="swift-v73-kpi-value">${r.n > 0 ? pctV73(r.hit) : "--"}</div>
        <div class="swift-v73-sub">N=${r.n || 0} / RMSE=${Number.isFinite(r.rmse) ? numV73(r.rmse) : "--"}</div>
      `;
    }
  }

  function ensureCoeffExcelUiV73() {
    const side = q73("swiftAccuracySide") || document.querySelector(".sidebar");
    if (!side || q73("swiftCoeffExcelPanelV73")) return;

    const panel = document.createElement("div");
    panel.id = "swiftCoeffExcelPanelV73";
    panel.className = "swift-v73-card";
    panel.innerHTML = `
      <div class="swift-v73-title">Export Grid-Cell Empirical Coefficients to Excel</div>
      <div class="swift-v73-sub">
        Export monthly grid-cell k0/k1/k2/k3 coefficients from kp_grid_coefficients.json to Excel.
      </div>
      <div class="swift-v73-row">
        <button class="swift-v73-btn" id="swiftCoeffExcelBtnV73">Export grid coefficients to Excel</button>
      </div>
      <div id="swiftCoeffExcelStatusV73">Not exported</div>
    `;

    const after = q73("swiftFailureAnalysisV62") || q73("swiftV57ModelRuleNote") || q73("swiftHeatmapThresholdPanelV69");
    if (after && after.parentElement) after.insertAdjacentElement("afterend", panel);
    else side.appendChild(panel);

    q73("swiftCoeffExcelBtnV73").onclick = exportGridCoefficientsExcelV73;
  }

  function ensureOperationalUiV73() {
    const main = q73("swiftAccuracyMain");
    if (!main || q73("swiftOperationalHitPanelV73")) return;

    const panel = document.createElement("div");
    panel.id = "swiftOperationalHitPanelV73";
    panel.className = "swift-v73-card";
    panel.innerHTML = `
      <div class="swift-v73-title">Operational Hit Rate (Forecast Kp / Initial Kp History Backfill)</div>
      <div class="swift-v73-sub">
        Operational hit rates use archived forecast Kp for lead times of 1–4 days, separately from model scores using observed Kp. Initial scores use provisional historical Kp backfill to avoid N=0; archived forecast Kp from Actions replaces it as data accumulates.
      </div>
      <div class="swift-v73-row">
        <span class="swift-v73-sub">Error threshold</span>
        <select id="swiftOperationalThresholdV73" class="swift-v73-select">
          <option value="5" selected>±5 TECU</option>
          <option value="10">±10 TECU</option>
          <option value="15">±15 TECU</option>
          <option value="20">±20 TECU</option>
        </select>
        <button class="swift-v73-btn secondary" id="swiftOperationalReloadV73">Reload</button>
      </div>
      <canvas id="swiftOperationalHitCanvasV73"></canvas>
      <div class="swift-v73-kpi-grid">
        <div class="swift-v73-kpi" id="swiftOperationalLead1V73"></div>
        <div class="swift-v73-kpi" id="swiftOperationalLead2V73"></div>
        <div class="swift-v73-kpi" id="swiftOperationalLead3V73"></div>
        <div class="swift-v73-kpi" id="swiftOperationalLead4V73"></div>
      </div>
      <div id="swiftOperationalHitStatusV73">Not loaded</div>
    `;
    main.appendChild(panel);

    q73("swiftOperationalThresholdV73").addEventListener("change", renderOperationalHitGraphV73);
    q73("swiftOperationalReloadV73").onclick = loadOperationalHitRateV73;
    setTimeout(loadOperationalHitRateV73, 80);
  }

  function updateForecastNoteV73() {
    const side = q73("swiftAccuracySide") || document.querySelector(".sidebar");
    if (!side || q73("swiftForecastLengthNoteV73")) return;
    const div = document.createElement("div");
    div.id = "swiftForecastLengthNoteV73";
    div.className = "swift-v73-card";
    div.innerHTML = `
      <div class="swift-v73-title">Forecast Period</div>
      <div class="swift-v73-sub">Version 7.3 extends the forecast period by one day.</div>
    `;
    side.appendChild(div);
  }

  function bootV73() {
    injectStyleV73();
    for (const delay of [400, 1000, 1800, 3000]) {
      setTimeout(() => {
        ensureCoeffExcelUiV73();
        ensureOperationalUiV73();
        updateForecastNoteV73();
      }, delay);
    }

    window.addEventListener("resize", () => setTimeout(renderOperationalHitGraphV73, 80));
  }

  window.swiftExportGridCoefficientsExcelV73 = exportGridCoefficientsExcelV73;
  window.swiftLoadOperationalHitRateV73 = loadOperationalHitRateV73;
  readyV73(bootV73);
})();


/* =========================================================
 * SWIFT-TEC v7.4 coordinate input for DOP graph
 * + unified heatmap color/value editor.
 * ========================================================= */
(function () {
  const DEFAULT_SCALES_V74 = {
    tec: {
      label: "TEC [TECU]",
      unit: "TECU",
      limits: [10, 30, 60, 120],
      colors: ["#00ff00", "#ffff00", "#ff9900", "#ff0000"],
    },
    gps: {
      label: "L1 ionospheric error [m]",
      unit: "m",
      limits: [5, 10, 20, 40],
      colors: ["#00ff00", "#ffff00", "#ff9900", "#ff0000"],
    },
    dop: {
      label: "DOP",
      unit: "",
      limits: [2, 4, 8, 16],
      colors: ["#00ff00", "#ffff00", "#ff9900", "#ff0000"],
    },
    doptec: {
      label: "DOP × L1 error [m]",
      unit: "m",
      limits: [5, 10, 20, 40],
      colors: ["#00ff00", "#ffff00", "#ff9900", "#ff0000"],
    },
    satcount: {
      label: "Visible satellites",
      unit: "satellites",
      limits: [4, 6, 8, 16],
      colors: ["#ff0000", "#ff9900", "#ffff00", "#00ff00"],
    },
  };

  const PALETTES_V74 = {
    classic: ["#00ff00", "#ffff00", "#ff9900", "#ff0000"],
    turbo: ["#30123b", "#37a8fa", "#72fe5f", "#e43d30"],
    viridis: ["#440154", "#31688e", "#35b779", "#fde725"],
    plasma: ["#0d0887", "#9c179e", "#ed7953", "#f0f921"],
    blueRed: ["#1d4ed8", "#38bdf8", "#ffffff", "#dc2626"],
    greenRed: ["#16a34a", "#bef264", "#facc15", "#dc2626"],
    gray: ["#020617", "#64748b", "#cbd5e1", "#ffffff"],
    night: ["#000014", "#0f9b8e", "#f4d35e", "#ee4266"],
    monoBlue: ["#020617", "#1e3a8a", "#2563eb", "#e0f2fe"],
    purpleGold: ["#1e103d", "#7e22ce", "#fde68a", "#f59e0b"],
  };

  let patchedValueToColorV74 = false;
  let originalUpdateLegendV74 = null;

  function readyV74(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q74(id) { return document.getElementById(id); }

  function clampV74(v, a, b) {
    v = Number(v);
    if (!Number.isFinite(v)) return a;
    return Math.min(b, Math.max(a, v));
  }

  function modeGroupV74() {
    const mode = String(q74("mapModeSelect")?.value || "tec").toLowerCase();
    if (mode === "gps" || mode === "l1") return "gps";
    if (mode === "satcount" || mode === "count") return "satcount";
    if (["gdop", "pdop", "hdop", "vdop", "tdop", "dop"].includes(mode)) return "dop";
    if (["gdoptec", "pdoptec", "hdoptec", "vdoptec", "tdoptec", "doptec"].includes(mode)) return "doptec";
    return "tec";
  }

  function loadScaleStoreV74() {
    try {
      const v = JSON.parse(localStorage.getItem("swiftUnifiedHeatmapScaleV74") || "{}");
      return v && typeof v === "object" ? v : {};
    } catch {
      return {};
    }
  }

  function saveScaleStoreV74(store) {
    localStorage.setItem("swiftUnifiedHeatmapScaleV74", JSON.stringify(store));
  }

  function scaleForGroupV74(group) {
    const def = DEFAULT_SCALES_V74[group] || DEFAULT_SCALES_V74.tec;
    const store = loadScaleStoreV74();
    const s = store[group] || {};
    const limits = Array.isArray(s.limits) ? s.limits.map(Number).filter(Number.isFinite).slice(0, 4) : [];
    const colors = Array.isArray(s.colors) ? s.colors.map(String).slice(0, 4) : [];
    return {
      label: def.label,
      unit: def.unit,
      limits: limits.length === 4 && limits.every((v,i)=>!i||v>limits[i-1]) ? limits : def.limits.slice(),
      colors: colors.length === 4 && colors.every(c=>/^#[0-9a-f]{6}$/i.test(c)) ? colors : def.colors.slice(),
    };
  }

  function setScaleForGroupV74(group, limits, colors) {
    const def = DEFAULT_SCALES_V74[group] || DEFAULT_SCALES_V74.tec;
    const l = limits.map(Number);
    if (l.length !== 4 || l.some(v => !Number.isFinite(v))) throw new Error("Enter all four numeric values.");
    for (let i = 1; i < l.length; i++) {
      if (l[i] <= l[i - 1]) throw new Error("Enter values in ascending order from left to right.");
    }
    const c = colors.map(String).slice(0, 4);
    if (c.length !== 4 || c.some(x => !/^#[0-9a-f]{6}$/i.test(x))) throw new Error("Invalid color.");

    const store = loadScaleStoreV74();
    store[group] = { limits: l, colors: c, label: def.label, unit: def.unit };
    saveScaleStoreV74(store);
  }

  function resetScaleForGroupV74(group) {
    const store = loadScaleStoreV74();
    delete store[group];
    saveScaleStoreV74(store);
  }

  function hexToRgbV74(hex) {
    let h = String(hex || "").replace("#", "").trim();
    if (h.length === 3) h = h.split("").map(ch => ch + ch).join("");
    if (h.length !== 6) return [255, 255, 255];
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }

  function rgbV74(r, g, b) {
    return `rgb(${Math.round(r)},${Math.round(g)},${Math.round(b)})`;
  }

  function lerpV74(a, b, t) { return a + (b - a) * t; }

  function interpolateColorV74(c0, c1, t) {
    const a = hexToRgbV74(c0);
    const b = hexToRgbV74(c1);
    return rgbV74(lerpV74(a[0], b[0], t), lerpV74(a[1], b[1], t), lerpV74(a[2], b[2], t));
  }

  function unifiedValueToColorV74(v) {
    if (!Number.isFinite(Number(v))) return "rgba(0,0,0,0)";
    const s = scaleForGroupV74(modeGroupV74());
    const limits = s.limits;
    const colors = s.colors;
    const x = Number(v);

    if (x <= limits[0]) return colors[0];
    for (let i = 1; i < limits.length; i++) {
      if (x <= limits[i]) {
        const t = (x - limits[i - 1]) / Math.max(1e-9, limits[i] - limits[i - 1]);
        return interpolateColorV74(colors[i - 1], colors[i], clampV74(t, 0, 1));
      }
    }
    return colors[colors.length - 1];
  }

  function patchValueToColorV74() {
    if (patchedValueToColorV74) return;
    if (typeof valueToColor !== "function") return;
    valueToColor = function (v, scale) {
      return unifiedValueToColorV74(Number(v));
    };
    window.valueToColor = valueToColor;
    patchedValueToColorV74 = true;
  }

  function patchLegendV74() {
    if (originalUpdateLegendV74 || typeof updateLegend !== "function") return;
    originalUpdateLegendV74 = updateLegend;
    updateLegend = function () {
      const ret = originalUpdateLegendV74.apply(this, arguments);
      for (const delay of [30, 120, 260]) setTimeout(repaintLegendV74, delay);
      return ret;
    };
    window.updateLegend = updateLegend;
  }

  window.swiftFilledScaleInputV1 = () => scaleForGroupV74(modeGroupV74());
  function repaintLegendV74() {
    window.swiftRenderFilledLegendV1?.();
  }

  function refreshHeatmapV74() {
    patchValueToColorV74();
    patchLegendV74();
    try { if (typeof updateLegend === "function") updateLegend(); } catch {}
    try { if (typeof requestDraw === "function") requestDraw(); } catch {}
    for (const delay of [80, 180, 400]) {
      setTimeout(() => {
        try { repaintLegendV74(); } catch {}
        try { if (typeof requestDraw === "function") requestDraw(); } catch {}
      }, delay);
    }
  }

  function injectStyleV74() {
    if (q74("swiftV74Style")) return;
    const st = document.createElement("style");
    st.id = "swiftV74Style";
    st.textContent = `
      #swiftHeatmapPalettePanelV68,
      #swiftHeatmapThresholdPanelV69,
      #swiftLinkedColorScaleV71 {
        display: none !important;
      }
      .swift-v74-card {
        margin-top: 10px;
        border: 1px solid #1f355a;
        border-radius: 14px;
        background: rgba(7, 14, 28, .98);
        padding: 10px;
      }
      .swift-v74-title {
        color: #eaf2ff;
        font-size: 13px;
        font-weight: 900;
      }
      .swift-v74-sub {
        color: #9fb0cc;
        font-size: 10px;
        line-height: 1.38;
        margin-top: 3px;
      }
      .swift-v74-row {
        display: flex;
        gap: 7px;
        align-items: center;
        flex-wrap: wrap;
        margin-top: 8px;
      }
      .swift-v74-select,
      .swift-v74-input {
        background: #061020;
        border: 1px solid #2a4774;
        color: #eaf2ff;
        border-radius: 9px;
        padding: 6px 8px;
        font-size: 11px;
      }
      .swift-v74-num {
        width: 76px;
      }
      .swift-v74-color {
        width: 42px;
        height: 30px;
        padding: 2px;
      }
      .swift-v74-btn {
        border-radius: 9px;
        border: 1px solid #3b82f6;
        background: #1d4ed8;
        color: white;
        padding: 6px 9px;
        font-size: 11px;
        font-weight: 750;
        cursor: pointer;
      }
      .swift-v74-btn.secondary {
        border-color: #334155;
        background: #0f172a;
      }
      .swift-v74-scale-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 6px;
        margin-top: 8px;
      }
      .swift-v74-scale-cell {
        border: 1px solid #1f355a;
        background: #061020;
        border-radius: 10px;
        padding: 6px;
      }
      .swift-v74-cell-label {
        color: #8ba0c2;
        font-size: 9px;
        margin-bottom: 4px;
      }
      .swift-v74-point-card {
        margin-top: 8px;
        border: 1px solid #1f355a;
        border-radius: 10px;
        background: #061020;
        padding: 7px;
      }
      .swift-v74-point-input {
        width: 92px;
      }
    `;
    document.head.appendChild(st);
  }

  function applyPaletteToInputsV74() {
    const name = q74("swiftUnifiedPaletteV74")?.value || "classic";
    const arr = (PALETTES_V74[name] || PALETTES_V74.classic).slice();
    const rev = q74("swiftUnifiedReverseV74")?.checked;
    const colors = rev ? arr.reverse() : arr;
    for (let i = 0; i < 4; i++) {
      const el = q74(`swiftUnifiedColor${i + 1}V74`);
      if (el) el.value = colors[i] || colors[colors.length - 1] || "#ffffff";
    }
    updateUnifiedPreviewV74();
  }

  function loadGroupIntoInputsV74() {
    const group = q74("swiftUnifiedGroupV74")?.value || modeGroupV74();
    const s = scaleForGroupV74(group);
    for (let i = 0; i < 4; i++) {
      const n = q74(`swiftUnifiedLimit${i + 1}V74`);
      const c = q74(`swiftUnifiedColor${i + 1}V74`);
      if (n) n.value = s.limits[i];
      if (c) c.value = s.colors[i];
    }
    const unit = q74("swiftUnifiedUnitV74");
    if (unit) unit.textContent = s.unit || "";
    updateUnifiedPreviewV74();
  }

  function updateUnifiedPreviewV74() {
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

  function applyUnifiedScaleV74() {
    const group = q74("swiftUnifiedGroupV74")?.value || modeGroupV74();
    const limits = [1, 2, 3, 4].map(i => Number(q74(`swiftUnifiedLimit${i}V74`)?.value));
    const colors = [1, 2, 3, 4].map(i => String(q74(`swiftUnifiedColor${i}V74`)?.value || ""));
    try {
      setScaleForGroupV74(group, limits, colors);
      updateUnifiedPreviewV74();
      refreshHeatmapV74();
      const st = q74("swiftUnifiedScaleStatusV74");
      if (st) st.textContent = `Applied: ${DEFAULT_SCALES_V74[group]?.label || group}`;
    } catch (e) {
      alert(e.message);
    }
  }

  function resetUnifiedScaleV74() {
    const group = q74("swiftUnifiedGroupV74")?.value || modeGroupV74();
    resetScaleForGroupV74(group);
    loadGroupIntoInputsV74();
    refreshHeatmapV74();
    const st = q74("swiftUnifiedScaleStatusV74");
    if (st) st.textContent = `Defaults restored: ${DEFAULT_SCALES_V74[group]?.label || group}`;
  }

  function syncGroupToModeV74() {
    const sel = q74("swiftUnifiedGroupV74");
    if (sel) sel.value = modeGroupV74();
    loadGroupIntoInputsV74();
  }

  function ensureUnifiedScaleUiV74() {
    const side = q74("swiftAccuracySide") || document.querySelector(".sidebar");
    if (!side || q74("swiftUnifiedScalePanelV74")) return;

    const panel = document.createElement("div");
    panel.id = "swiftUnifiedScalePanelV74";
    panel.className = "swift-v74-card";
    panel.innerHTML = `
      <div class="swift-v74-title">Heatmap Colors & Thresholds</div>
      <div class="swift-v74-sub">
        Four ascending boundaries create five filled bands. The middle band color is derived from colors 2 and 3. The preview and map legend show the actual ranges.
      </div>
      <div class="swift-v74-row">
        <select id="swiftUnifiedGroupV74" class="swift-v74-select">
          ${Object.entries(DEFAULT_SCALES_V74).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join("")}
        </select>
        <button class="swift-v74-btn secondary" id="swiftUnifiedCurrentModeV74">Current mode</button>
      </div>
      <div class="swift-v74-row">
        <select id="swiftUnifiedPaletteV74" class="swift-v74-select">
          <option value="classic">Classic</option>
          <option value="turbo">Turbo</option>
          <option value="viridis">Viridis</option>
          <option value="plasma">Plasma</option>
          <option value="blueRed">Blue → Red</option>
          <option value="greenRed">Green → Red</option>
          <option value="gray">Gray</option>
          <option value="night">Night</option>
          <option value="monoBlue">Mono blue</option>
          <option value="purpleGold">Purple → Gold</option>
        </select>
        <label class="swift-v74-sub"><input type="checkbox" id="swiftUnifiedReverseV74"> Reverse</label>
        <button class="swift-v74-btn secondary" id="swiftUnifiedApplyPaletteV74">Apply palette colors</button>
      </div>
      <div class="swift-v74-scale-grid">
        ${[1, 2, 3, 4].map(i => `
          <div class="swift-v74-scale-cell">
            <div class="swift-v74-cell-label">Color ${i} / Value${i}</div>
            <input id="swiftUnifiedColor${i}V74" class="swift-v74-input swift-v74-color" type="color">
            <input id="swiftUnifiedLimit${i}V74" class="swift-v74-input swift-v74-num" type="number" step="0.1">
          </div>
        `).join("")}
      </div>
      <div class="swift-v74-row">
        <button class="swift-v74-btn" id="swiftUnifiedApplyV74">Apply</button>
        <button class="swift-v74-btn secondary" id="swiftUnifiedResetV74">Defaults</button>
        <span id="swiftUnifiedUnitV74" class="swift-v74-sub"></span>
      </div>
      <div id="swiftUnifiedPreviewV74" class="swift-v74-scale-grid"></div>
      <div id="swiftUnifiedScaleStatusV74" class="swift-v74-sub">Not applied</div>
    `;
    const after = q74("swiftHeatmapThresholdPanelV69") || q74("swiftHeatmapPalettePanelV68") || q74("swiftGnssVisiblePanelV66");
    if (after && after.parentElement) after.insertAdjacentElement("afterend", panel);
    else side.appendChild(panel);

    q74("swiftUnifiedGroupV74")?.addEventListener("change", loadGroupIntoInputsV74);
    q74("swiftUnifiedCurrentModeV74")?.addEventListener("click", syncGroupToModeV74);
    q74("swiftUnifiedApplyPaletteV74")?.addEventListener("click", applyPaletteToInputsV74);
    q74("swiftUnifiedApplyV74")?.addEventListener("click", applyUnifiedScaleV74);
    q74("swiftUnifiedResetV74")?.addEventListener("click", resetUnifiedScaleV74);
    q74("swiftUnifiedReverseV74")?.addEventListener("change", applyPaletteToInputsV74);
    for (let i = 1; i <= 4; i++) {
      q74(`swiftUnifiedLimit${i}V74`)?.addEventListener("input", updateUnifiedPreviewV74);
      q74(`swiftUnifiedColor${i}V74`)?.addEventListener("input", updateUnifiedPreviewV74);
    }
    syncGroupToModeV74();
  }

  function parsePointTextV74(text) {
    const m = String(text || "").match(/lat=([-\d.]+),\s*lon=([-\d.]+)/i);
    if (!m) return null;
    return { lat: Number(m[1]), lon: Number(m[2]) };
  }

  function updatePointInputsV74(lat, lon) {
    const la = q74("swiftPointLatInputV74");
    const lo = q74("swiftPointLonInputV74");
    if (la && Number.isFinite(lat)) la.value = Number(lat).toFixed(4);
    if (lo && Number.isFinite(lon)) lo.value = Number(lon).toFixed(4);
  }

  function applyLatLonPointV74() {
    const lat = Number(q74("swiftPointLatInputV74")?.value);
    let lon = Number(q74("swiftPointLonInputV74")?.value);
    if (!Number.isFinite(lat) || lat < -90 || lat > 90) {
      alert("Enter latitude between -90 and 90.");
      return;
    }
    if (!Number.isFinite(lon)) {
      alert("Enter longitude.");
      return;
    }
    while (lon < -180) lon += 360;
    while (lon > 180) lon -= 360;

    const pointInfo = q74("pointInfo");
    if (pointInfo) {
      pointInfo.textContent = `Clicked: lat=${lat.toFixed(4)}, lon=${lon.toFixed(4)}`;
    }
    updatePointInputsV74(lat, lon);

    const selected = q74("swiftPointDopSelectedV65");
    if (selected) selected.textContent = `Point: lat=${lat.toFixed(4)}, lon=${lon.toFixed(4)} / Updating chart…`;

    setTimeout(() => {
      try { window.swiftRenderPointDopGraphV65?.(); } catch (e) { alert(e.message); }
    }, 160);
  }

  function ensurePointLatLonUiV74() {
    const panel = q74("swiftPointDopPanelV65");
    if (!panel || q74("swiftPointLatInputV74")) return;
    const row = document.createElement("div");
    row.className = "swift-v65-row swift-v74-point-card";
    row.innerHTML = `
      <span class="swift-v65-sub">Point Coordinates</span>
      <input id="swiftPointLatInputV74" class="swift-v65-input swift-v74-point-input" type="number" step="0.0001" min="-90" max="90" placeholder="lat">
      <input id="swiftPointLonInputV74" class="swift-v65-input swift-v74-point-input" type="number" step="0.0001" min="-180" max="180" placeholder="lon">
      <button class="swift-v65-btn" id="swiftPointApplyLatLonV74">Plot these coordinates</button>
    `;
    const status = q74("swiftPointDopSelectedV65");
    if (status && status.parentElement) status.insertAdjacentElement("beforebegin", row);
    else panel.appendChild(row);

    q74("swiftPointApplyLatLonV74")?.addEventListener("click", applyLatLonPointV74);
    q74("swiftPointLatInputV74")?.addEventListener("keydown", ev => { if (ev.key === "Enter") applyLatLonPointV74(); });
    q74("swiftPointLonInputV74")?.addEventListener("keydown", ev => { if (ev.key === "Enter") applyLatLonPointV74(); });

    const pointInfo = q74("pointInfo");
    if (pointInfo) {
      const sync = () => {
        const p = parsePointTextV74(pointInfo.textContent || "");
        if (p && Number.isFinite(p.lat) && Number.isFinite(p.lon)) updatePointInputsV74(p.lat, p.lon);
      };
      sync();
      const mo = new MutationObserver(sync);
      mo.observe(pointInfo, { childList: true, characterData: true, subtree: true });
    }
  }

  function patchMapModeChangeV74() {
    const sel = q74("mapModeSelect");
    if (!sel || sel.dataset.v74Patched) return;
    sel.dataset.v74Patched = "1";
    sel.addEventListener("change", () => {
      syncGroupToModeV74();
      refreshHeatmapV74();
    });
  }

  function bootV74() {
    injectStyleV74();
    patchValueToColorV74();
    patchLegendV74();

    for (const delay of [400, 900, 1600, 2600, 3800]) {
      setTimeout(() => {
        patchValueToColorV74();
        patchLegendV74();
        ensureUnifiedScaleUiV74();
        ensurePointLatLonUiV74();
        patchMapModeChangeV74();
        refreshHeatmapV74();
      }, delay);
    }
  }

  window.swiftApplyLatLonPointV74 = applyLatLonPointV74;
  window.swiftApplyUnifiedHeatmapScaleV74 = applyUnifiedScaleV74;
  readyV74(bootV74);
})();


/* =========================================================
 * SWIFT-TEC v7.5 robust GPS Almanac loader
 * Fixes CelesTrak latest Yuma URL and robust Health parser.
 * ========================================================= */
(function () {
  const YUMA_URLS_V75 = [
    "data/gnss/gps_yuma_current.alm",
    "https://celestrak.org/GPS/almanac/Yuma/almanac.yuma.txt",
    "https://celestrak.org/GPS/almanac/Yuma/current.al3",
    "https://celestrak.org/GPS/almanac/Yuma/current.txt",
    "https://celestrak.org/GPS/almanac/Yuma/current.alm",
  ];

  function readyV75(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q75(id) { return document.getElementById(id); }

  function parseYumaHealthV75(text) {
    const map = {};
    const src = String(text || "");

    // Robust pairing: ID/PRN followed by Health within the same PRN block.
    const re = /(?:ID|PRN)\s*:\s*(\d+)[\s\S]{0,350}?Health\s*:\s*([0-9]+)/gi;
    let m;
    while ((m = re.exec(src)) !== null) {
      const prn = String(Number(m[1])).padStart(2, "0");
      map[prn] = Number(m[2]);
    }
    if (Object.keys(map).length) return map;

    // Fallback: token stream.
    const tok = /(?:ID|PRN|Health)\s*:\s*([0-9]+)/gi;
    let lastPrn = null;
    while ((m = tok.exec(src)) !== null) {
      const label = m[0].split(":", 1)[0].trim().toLowerCase();
      const val = Number(m[1]);
      if (label === "id" || label === "prn") lastPrn = String(val).padStart(2, "0");
      else if (label === "health" && lastPrn) {
        map[lastPrn] = val;
        lastPrn = null;
      }
    }
    return map;
  }

  function injectStyleV75() {
    if (q75("swiftAlmanacV75Style")) return;
    const st = document.createElement("style");
    st.id = "swiftAlmanacV75Style";
    st.textContent = `
      #swiftAlmanacPanelV75 {
        margin-top: 10px;
        border: 1px solid #1f355a;
        border-radius: 14px;
        background: rgba(7, 14, 28, .98);
        padding: 10px;
      }
      .swift-v75-title {
        color: #eaf2ff;
        font-size: 13px;
        font-weight: 900;
      }
      .swift-v75-sub {
        color: #9fb0cc;
        font-size: 10px;
        line-height: 1.38;
        margin-top: 3px;
      }
      .swift-v75-row {
        display: flex;
        gap: 7px;
        align-items: center;
        flex-wrap: wrap;
        margin-top: 8px;
      }
      .swift-v75-btn {
        border-radius: 9px;
        border: 1px solid #3b82f6;
        background: #1d4ed8;
        color: white;
        padding: 6px 9px;
        font-size: 11px;
        font-weight: 750;
        cursor: pointer;
      }
      .swift-v75-btn.secondary {
        border-color: #334155;
        background: #0f172a;
      }
      #swiftAlmanacStatusV75 {
        color: #c8d8f2;
        font-size: 10px;
        margin-top: 6px;
        line-height: 1.35;
        white-space: pre-wrap;
      }
    `;
    document.head.appendChild(st);
  }

  function setStatusV75(msg) {
    const el = q75("swiftAlmanacStatusV75") || q75("swiftAlmanacStatusV65") || q75("swiftGnssVisibleStatusV66");
    if (el) el.textContent = msg;
  }

  async function fetchTextFirstOkV75(urls) {
    const tries = [];
    for (const url of urls) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        const text = res.ok ? await res.text() : "";
        tries.push(`${url} => ${res.status} bytes=${text.length}`);
        if (res.ok && /Health\s*:/i.test(text) && /(?:ID|PRN)\s*:/i.test(text)) {
          return { url, text, tries };
        }
      } catch (e) {
        tries.push(`${url} => ${e.message}`);
      }
    }
    throw new Error("Cannot fetch Yuma Almanac.\n" + tries.join("\n"));
  }

  async function loadSavedAlmanacHealthV75(showAlert = false) {
    try {
      setStatusV75("Loading saved almanac health…");
      const res = await fetch("data/gnss/gps_almanac_health.json", { cache: "no-store" });
      if (!res.ok) throw new Error(`gps_almanac_health.json HTTP ${res.status}`);
      const doc = await res.json();
      const map = doc.health_by_prn || doc.health || {};
      const n = Object.keys(map).length;
      if (!n) throw new Error("health_by_prn is empty. Update the Yuma URL/parser in the daily workflow.");
      const result = window.swiftApplyGnssPrnHealthMap?.(map) || { applied: 0, inactive: 0 };
      let msg = `Saved almanac applied: PRN=${n}, applied=${result.applied}, inactive=${result.inactive}\nupdated=${doc.updated_utc || "--"}\nsource=${doc.source_url || "--"}`;
      if (result.applied === 0) msg += "\nNote: apply again after loading GNSS TLE. Some TLE names may not contain a readable PRN.";
      setStatusV75(msg);
      return { doc, map, result };
    } catch (e) {
      const msg = "Failed to load saved almanac: " + e.message;
      setStatusV75(msg);
      if (showAlert) alert(msg);
      return null;
    }
  }

  async function loadLiveYumaHealthV75() {
    try {
      setStatusV75("Fetching live/local Yuma Almanac…");
      const got = await fetchTextFirstOkV75(YUMA_URLS_V75);
      const map = parseYumaHealthV75(got.text);
      const n = Object.keys(map).length;
      if (!n) throw new Error("Yuma Almanac fetched, but health data could not be parsed.");
      const result = window.swiftApplyGnssPrnHealthMap?.(map) || { applied: 0, inactive: 0 };
      let msg = `Live Yuma Almanac applied: PRN=${n}, applied=${result.applied}, inactive=${result.inactive}\nsource=${got.url}`;
      if (result.applied === 0) msg += "\nNote: load GNSS TLE / Prepare DOP first.";
      setStatusV75(msg);
      try { window.swiftRenderPointDopGraphV65?.(); } catch {}
      return { map, result, source: got.url };
    } catch (e) {
      const msg = "Failed to apply live Yuma Almanac: " + e.message;
      setStatusV75(msg);
      alert(msg);
      return null;
    }
  }

  async function testAlmanacV75() {
    const lines = [];
    try {
      const res = await fetch("data/gnss/gnss_fetch_status.json", { cache: "no-store" });
      if (res.ok) {
        const st = await res.json();
        lines.push(`gnss_fetch_status: OK updated=${st.updated_utc || "--"}`);
        lines.push(`almanac: ${st.almanac?.ok ? "OK" : "NG"} ${st.almanac?.url || st.almanac?.error || ""}`);
      } else {
        lines.push(`gnss_fetch_status: HTTP ${res.status}`);
      }
    } catch (e) {
      lines.push(`gnss_fetch_status: ${e.message}`);
    }

    try {
      const res = await fetch("data/gnss/gps_almanac_health.json", { cache: "no-store" });
      if (res.ok) {
        const doc = await res.json();
        const map = doc.health_by_prn || doc.health || {};
        const keys = Object.keys(map).sort();
        lines.push(`gps_almanac_health.json: OK PRN=${keys.length}`);
        lines.push(`first PRN: ${keys.slice(0, 8).map(k => `${k}:${map[k]}`).join(", ")}`);
        lines.push(`source=${doc.source_url || "--"}`);
      } else {
        lines.push(`gps_almanac_health.json: HTTP ${res.status}`);
      }
    } catch (e) {
      lines.push(`gps_almanac_health.json: ${e.message}`);
    }

    setStatusV75(lines.join("\n"));
  }

  function ensurePanelV75() {
    const side = q75("swiftAccuracySide") || document.querySelector(".sidebar");
    const gnssPanel = q75("swiftGnssVisiblePanelV66");
    if (!side || q75("swiftAlmanacPanelV75")) return;

    const panel = document.createElement("div");
    panel.id = "swiftAlmanacPanelV75";
    panel.innerHTML = `
      <div class="swift-v75-title">GPS Almanac Health</div>
      <div class="swift-v75-sub">
        Fetch health from the latest CelesTrak Yuma Almanac and apply it to GPS PRN active/inactive states.
      </div>
      <div class="swift-v75-row">
        <button class="swift-v75-btn" id="swiftSavedAlmanacApplyBtnV75">Saved almanac applied</button>
        <button class="swift-v75-btn secondary" id="swiftLiveAlmanacApplyBtnV75">Apply live Yuma</button>
        <button class="swift-v75-btn secondary" id="swiftAlmanacTestBtnV75">Test loading</button>
      </div>
      <div id="swiftAlmanacStatusV75">Almanac not checked</div>
    `;

    if (gnssPanel && gnssPanel.parentElement) gnssPanel.insertAdjacentElement("afterend", panel);
    else side.appendChild(panel);

    q75("swiftSavedAlmanacApplyBtnV75").onclick = () => loadSavedAlmanacHealthV75(true);
    q75("swiftLiveAlmanacApplyBtnV75").onclick = () => loadLiveYumaHealthV75();
    q75("swiftAlmanacTestBtnV75").onclick = () => testAlmanacV75();
  }

  function patchOldButtonsV75() {
    // Replace old live loader: previous current.al3/current.txt/current.alm aliases may not work.
    window.swiftLoadGpsYumaHealthV65 = loadLiveYumaHealthV75;
    window.swiftLoadSavedAlmanacHealthV75 = loadSavedAlmanacHealthV75;
    window.swiftTestAlmanacV75 = testAlmanacV75;

    const oldSaved = q75("swiftApplySavedAlmanacBtnV66");
    if (oldSaved && !oldSaved.dataset.v75Patched) {
      oldSaved.dataset.v75Patched = "1";
      oldSaved.onclick = () => loadSavedAlmanacHealthV75(true);
    }

    const loadBtn = q75("swiftGnssLoadBtnV66");
    if (loadBtn && !loadBtn.dataset.v75AlmanacPatched) {
      loadBtn.dataset.v75AlmanacPatched = "1";
      const old = loadBtn.onclick;
      loadBtn.onclick = async function () {
        if (typeof old === "function") await old.call(this);
        await loadSavedAlmanacHealthV75(false);
      };
    }
  }

  function bootV75() {
    injectStyleV75();
    for (const delay of [500, 1000, 1800, 3200]) {
      setTimeout(() => {
        ensurePanelV75();
        patchOldButtonsV75();
      }, delay);
    }
  }

  window.swiftParseYumaHealthV75 = parseYumaHealthV75;
  window.swiftLoadLiveYumaHealthV75 = loadLiveYumaHealthV75;
  readyV75(bootV75);
})();


/* =========================================================
 * SWIFT-TEC v7.6 async GPS Almanac cache loader
 * Local cache first, no UI blocking, live update only in background/manual.
 * ========================================================= */
(function () {
  const LOCAL_HEALTH_V76 = "data/gnss/gps_almanac_health.json";
  const LOCAL_YUMA_V76 = "data/gnss/gps_yuma_current.alm";

  const LIVE_ALMANAC_URLS_V76 = [
    { label: "local yuma cache", url: LOCAL_YUMA_V76, timeout: 800 },
    { label: "CelesTrak Latest Yuma", url: "https://celestrak.org/GPS/almanac/Yuma/almanac.yuma.txt", timeout: 2600 },
    { label: "old yuma current.al3", url: "https://celestrak.org/GPS/almanac/Yuma/current.al3", timeout: 1800 },
    { label: "old yuma current.txt", url: "https://celestrak.org/GPS/almanac/Yuma/current.txt", timeout: 1800 },
    { label: "old yuma current.alm", url: "https://celestrak.org/GPS/almanac/Yuma/current.alm", timeout: 1800 },
  ];

  function readyV76(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q76(id) { return document.getElementById(id); }

  function injectStyleV76() {
    if (q76("swiftAlmanacV76Style")) return;
    const st = document.createElement("style");
    st.id = "swiftAlmanacV76Style";
    st.textContent = `
      #swiftAlmanacPanelV75.swift-v76-cache-first {
        border-color: #2563eb !important;
      }
      .swift-v76-badge {
        display: inline-block;
        border: 1px solid #1f355a;
        background: #061020;
        color: #bfdbfe;
        border-radius: 999px;
        padding: 3px 7px;
        font-size: 9px;
        margin-left: 4px;
      }
      .swift-v76-note {
        color: #9fb0cc;
        font-size: 10px;
        line-height: 1.36;
        margin-top: 6px;
      }
    `;
    document.head.appendChild(st);
  }

  function setStatusV76(msg, append = false) {
    const el = q76("swiftAlmanacStatusV75") || q76("swiftGnssVisibleStatusV66");
    if (!el) return;
    if (append && el.textContent) el.textContent += "\n" + msg;
    else el.textContent = msg;
  }

  function fetchTextTimeoutV76(url, timeoutMs = 2500) {
    return new Promise((resolve, reject) => {
      const ctrl = new AbortController();
      const t = setTimeout(() => {
        try { ctrl.abort(); } catch {}
        reject(new Error(`timeout ${timeoutMs}ms`));
      }, timeoutMs);

      fetch(url, { cache: "no-store", signal: ctrl.signal })
        .then(async res => {
          clearTimeout(t);
          const text = res.ok ? await res.text() : "";
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          resolve(text);
        })
        .catch(err => {
          clearTimeout(t);
          reject(err);
        });
    });
  }

  function parseYumaHealthV76(text) {
    if (typeof window.swiftParseYumaHealthV75 === "function") {
      const m = window.swiftParseYumaHealthV75(text);
      if (m && Object.keys(m).length) return m;
    }
    const map = {};
    const src = String(text || "");
    const re = /(?:ID|PRN)\s*:\s*(\d+)[\s\S]{0,420}?Health\s*:\s*([0-9]+)/gi;
    let m;
    while ((m = re.exec(src)) !== null) {
      map[String(Number(m[1])).padStart(2, "0")] = Number(m[2]);
    }
    return map;
  }

  function applyHealthMapV76(map, sourceLabel, silent = false) {
    const n = Object.keys(map || {}).length;
    if (!n) throw new Error("Health map is empty.");
    const result = window.swiftApplyGnssPrnHealthMap?.(map) || { applied: 0, inactive: 0 };
    const msg = `${sourceLabel}: PRN=${n}, applied=${result.applied}, inactive=${result.inactive}`;
    if (!silent) setStatusV76(msg);
    try { window.swiftRenderPointDopGraphV65?.(); } catch {}
    return { n, result, msg };
  }

  async function applyLocalHealthFastV76(options = {}) {
    const silent = !!options.silent;
    try {
      if (!silent) setStatusV76("Loading local almanac health immediately…");
      const text = await fetchTextTimeoutV76(LOCAL_HEALTH_V76, 900);
      const doc = JSON.parse(text);
      const map = doc.health_by_prn || doc.health || {};
      const out = applyHealthMapV76(map, `Saved almanac applied updated=${doc.updated_utc || "--"}`, silent);
      if (!silent) {
        setStatusV76(`${out.msg}\nsource=${doc.source_url || LOCAL_HEALTH_V76}`);
      }
      return { ok: true, doc, map, ...out };
    } catch (e) {
      if (!silent) setStatusV76("Saved almanac not applied: " + e.message);
      return { ok: false, error: e.message };
    }
  }

  async function fetchLiveHealthWithTimeoutV76(options = {}) {
    const silent = !!options.silent;
    const tries = [];
    if (!silent) setStatusV76("Checking live almanac with a short timeout…");

    for (const item of LIVE_ALMANAC_URLS_V76) {
      try {
        const text = await fetchTextTimeoutV76(item.url, item.timeout);
        const map = parseYumaHealthV76(text);
        const n = Object.keys(map).length;
        tries.push(`${item.label}: OK bytes=${text.length} PRN=${n}`);
        if (n) {
          const out = applyHealthMapV76(map, `Live almanac applied ${item.label}`, silent);
          if (!silent) setStatusV76(`${out.msg}\nsource=${item.url}\n${tries.join("\n")}`);
          return { ok: true, source: item.url, label: item.label, map, tries, ...out };
        }
      } catch (e) {
        tries.push(`${item.label}: ${e.message}`);
      }
    }

    const msg = "Live almanac timed out. Using the saved cache.\n" + tries.join("\n");
    if (!silent) setStatusV76(msg);
    return { ok: false, error: msg, tries };
  }

  async function refreshAlmanacNonBlockingV76() {
    setStatusV76("Almanac: applying saved data immediately, then briefly checking live data in the background.");
    const local = await applyLocalHealthFastV76({ silent: false });

    // Fire live update in the background; do not block UI or GNSS/DOP graph.
    setTimeout(async () => {
      const live = await fetchLiveHealthWithTimeoutV76({ silent: true });
      if (live.ok) {
        setStatusV76(`Background live update complete: PRN=${live.n}, applied=${live.result.applied}, inactive=${live.result.inactive}\nsource=${live.source}`, true);
      } else if (!local.ok) {
        setStatusV76("Neither saved nor live data is available.\nRun Fetch GNSS TLE and Almanac in Actions.", true);
      } else {
        setStatusV76("Live update skipped or failed. Continuing with the saved cache.", true);
      }
    }, 80);

    return local;
  }

  async function testAlmanacV76() {
    const lines = [];
    const local = await applyLocalHealthFastV76({ silent: true });
    lines.push(`local health json: ${local.ok ? "OK" : "NG"} ${local.ok ? `PRN=${local.n}` : local.error}`);

    try {
      const text = await fetchTextTimeoutV76(LOCAL_YUMA_V76, 900);
      const map = parseYumaHealthV76(text);
      lines.push(`local yuma cache: OK bytes=${text.length} PRN=${Object.keys(map).length}`);
    } catch (e) {
      lines.push(`local yuma cache: NG ${e.message}`);
    }

    const live = await fetchLiveHealthWithTimeoutV76({ silent: true });
    lines.push(`live short test: ${live.ok ? "OK" : "NG"}`);
    if (live.tries) lines.push(...live.tries);
    setStatusV76(lines.join("\n"));
  }

  function upgradePanelV76() {
    const panel = q76("swiftAlmanacPanelV75");
    if (!panel || panel.dataset.v76Ready) return;
    panel.dataset.v76Ready = "1";
    panel.classList.add("swift-v76-cache-first");

    const title = panel.querySelector(".swift-v75-title");
    if (title) {
      title.innerHTML = `GPS Almanac Health <span class="swift-v76-badge">Cache first</span>`;
    }
    const sub = panel.querySelector(".swift-v75-sub");
    if (sub) {
      sub.innerHTML = `Apply saved almanac health immediately, then briefly check live data in the background without blocking the UI.`;
    }

    const row = panel.querySelector(".swift-v75-row");
    if (row && !q76("swiftAlmanacCacheFirstBtnV76")) {
      row.innerHTML = `
        <button class="swift-v75-btn" id="swiftAlmanacCacheFirstBtnV76">Apply cached data first</button>
        <button class="swift-v75-btn secondary" id="swiftAlmanacLiveShortBtnV76">Quick live update</button>
        <button class="swift-v75-btn secondary" id="swiftAlmanacTestBtnV76">Test loading</button>
      `;
      q76("swiftAlmanacCacheFirstBtnV76").onclick = refreshAlmanacNonBlockingV76;
      q76("swiftAlmanacLiveShortBtnV76").onclick = () => fetchLiveHealthWithTimeoutV76({ silent: false });
      q76("swiftAlmanacTestBtnV76").onclick = testAlmanacV76;
    }

    if (!q76("swiftAlmanacV76Note")) {
      const note = document.createElement("div");
      note.id = "swiftAlmanacV76Note";
      note.className = "swift-v76-note";
      note.textContent = "Normal operation uses gps_almanac_health.json saved daily by GitHub Actions.";
      panel.appendChild(note);
    }
  }

  function patchGnssLoadButtonV76() {
    const btn = q76("swiftGnssLoadBtnV66");
    if (!btn || btn.dataset.v76AlmanacAsync) return;
    btn.dataset.v76AlmanacAsync = "1";
    btn.onclick = async function () {
      setStatusV76("Loading GNSS TLE… Saved almanac health will be applied asynchronously after loading.");
      try {
        if (typeof window.loadGnssDopData === "function") await window.loadGnssDopData();
        else throw new Error("loadGnssDopData not found.");
      } catch (e) {
        setStatusV76("Failed to load GNSS TLE: " + e.message);
        return;
      }
      setTimeout(() => refreshAlmanacNonBlockingV76(), 0);
    };
  }

  function patchOldGlobalsV76() {
    window.swiftLoadLiveYumaHealthV75 = () => fetchLiveHealthWithTimeoutV76({ silent: false });
    window.swiftLoadGpsYumaHealthV65 = () => fetchLiveHealthWithTimeoutV76({ silent: false });
    window.swiftApplySavedAlmanacHealthV76 = () => applyLocalHealthFastV76({ silent: false });
    window.swiftRefreshAlmanacNonBlockingV76 = refreshAlmanacNonBlockingV76;

    const oldSaved = q76("swiftApplySavedAlmanacBtnV66");
    if (oldSaved && !oldSaved.dataset.v76Patched) {
      oldSaved.dataset.v76Patched = "1";
      oldSaved.onclick = refreshAlmanacNonBlockingV76;
    }
  }

  function bootV76() {
    injectStyleV76();
    for (const delay of [600, 1200, 2200, 3600]) {
      setTimeout(() => {
        upgradePanelV76();
        patchOldGlobalsV76();
        patchGnssLoadButtonV76();
      }, delay);
    }

    // Fast attempt on page load: local cache only, silent. It will apply once GNSS list exists;
    // if GNSS is not loaded yet, button patch will reapply after TLE load.
    setTimeout(() => applyLocalHealthFastV76({ silent: true }), 2200);
  }

  window.swiftTestAlmanacV76 = testAlmanacV76;
  readyV76(bootV76);
})();


/* =========================================================
 * SWIFT-TEC v7.7 Excel export with prebuilt charts
 * Creates native Excel line charts in the exported XLSX.
 * ========================================================= */
(function () {
  function readyV77(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else setTimeout(fn, 0);
  }
  function q77(id) { return document.getElementById(id); }

  function loadJsZipV77() {
    return new Promise((resolve, reject) => {
      if (window.JSZip) return resolve();
      const urls = [
        "https://cdn.jsdelivr.net/npm/jszip@3.10.1/dist/jszip.min.js",
        "https://unpkg.com/jszip@3.10.1/dist/jszip.min.js",
      ];
      let i = 0;
      const next = () => {
        if (window.JSZip) return resolve();
        if (i >= urls.length) return reject(new Error("JSZip failed to load."));
        const s = document.createElement("script");
        s.src = urls[i++];
        s.async = true;
        s.onload = () => window.JSZip ? resolve() : next();
        s.onerror = next;
        document.head.appendChild(s);
      };
      next();
    });
  }

  function xmlV77(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function finiteV77(v) {
    const n = Number(v);
    return Number.isFinite(n) ? n : "";
  }

  function colNameV77(n) {
    let s = "";
    while (n > 0) {
      const m = (n - 1) % 26;
      s = String.fromCharCode(65 + m) + s;
      n = Math.floor((n - 1) / 26);
    }
    return s;
  }

  function cellV77(row, col) {
    return `${colNameV77(col)}${row}`;
  }

  function a1V77(sheet, c1, r1, c2, r2) {
    const s = sheet.includes(" ") ? `'${sheet.replace(/'/g, "''")}'` : sheet;
    return `${s}!$${colNameV77(c1)}$${r1}:$${colNameV77(c2)}$${r2}`;
  }

  function singleCellV77(sheet, c, r) {
    const s = sheet.includes(" ") ? `'${sheet.replace(/'/g, "''")}'` : sheet;
    return `${s}!$${colNameV77(c)}$${r}`;
  }

  function sheetXmlV77(rows) {
    const body = rows.map((row, rIdx) => {
      const r = rIdx + 1;
      const cells = row.map((v, cIdx) => {
        const ref = cellV77(r, cIdx + 1);
        if (typeof v === "number" && Number.isFinite(v)) {
          return `<c r="${ref}"><v>${v}</v></c>`;
        }
        if (v === "" || v == null) return `<c r="${ref}"/>`;
        return `<c r="${ref}" t="inlineStr"><is><t>${xmlV77(v)}</t></is></c>`;
      }).join("");
      return `<row r="${r}">${cells}</row>`;
    }).join("");

    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheetViews><sheetView workbookViewId="0"/></sheetViews>
  <sheetFormatPr defaultRowHeight="15"/>
  <cols>
    <col min="1" max="1" width="22" customWidth="1"/>
    <col min="2" max="20" width="16" customWidth="1"/>
  </cols>
  <sheetData>${body}</sheetData>
  <autoFilter ref="A1:${colNameV77(rows[0]?.length || 1)}${rows.length}"/>
</worksheet>`;
  }

  function summaryXmlV77(series, rowCount) {
    const rows = [
      ["item", "value"],
      ["export_type", "point_dop_charts_xlsx"],
      ["metric_selected_on_ui", series.metric || ""],
      ["step_min", series.step_min || ""],
      ["start_utc", series.start_utc || ""],
      ["end_utc", series.end_utc || ""],
      ["selected_lat", finiteV77(series.rows?.[0]?.selected_lat)],
      ["selected_lon", finiteV77(series.rows?.[0]?.selected_lon)],
      ["grid_lat", finiteV77(series.cell?.lat)],
      ["grid_lon", finiteV77(series.cell?.lon)],
      ["gnss_total", finiteV77(series.gnss_total)],
      ["gnss_active_selected", finiteV77(series.gnss_active_selected)],
      ["elevation_mask_deg", finiteV77(series.elevation_mask_deg)],
      ["data_rows", rowCount],
      ["note", "Charts are native Excel line charts referencing the Data sheet."],
    ];
    return sheetXmlV77(rows);
  }

  function chartSheetXmlV77() {
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheetViews><sheetView workbookViewId="0"/></sheetViews>
  <sheetFormatPr defaultRowHeight="18"/>
  <sheetData>
    <row r="1"><c r="A1" t="inlineStr"><is><t>Graph</t></is></c></row>
  </sheetData>
  <drawing r:id="rId1"/>
</worksheet>`;
  }

  function drawingXmlV77(chartName) {
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <xdr:twoCellAnchor>
    <xdr:from><xdr:col>0</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>1</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from>
    <xdr:to><xdr:col>16</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>31</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>
    <xdr:graphicFrame macro="">
      <xdr:nvGraphicFramePr>
        <xdr:cNvPr id="2" name="${xmlV77(chartName)}"/>
        <xdr:cNvGraphicFramePr/>
      </xdr:nvGraphicFramePr>
      <xdr:xfrm>
        <a:off x="0" y="0"/>
        <a:ext cx="0" cy="0"/>
      </xdr:xfrm>
      <a:graphic>
        <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">
          <c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:id="rId1"/>
        </a:graphicData>
      </a:graphic>
    </xdr:graphicFrame>
    <xdr:clientData/>
  </xdr:twoCellAnchor>
</xdr:wsDr>`;
  }

  function drawingRelsXmlV77(chartIdx) {
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" Target="../charts/chart${chartIdx}.xml"/>
</Relationships>`;
  }

  function sheetRelsXmlV77(drawingIdx) {
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" Target="../drawings/drawing${drawingIdx}.xml"/>
</Relationships>`;
  }

  function chartXmlV77(title, yAxisTitle, seriesDefs, rowCount) {
    const catRef = a1V77("Data", 1, 2, 1, rowCount + 1);
    const serXml = seriesDefs.map((s, idx) => {
      const col = s.col;
      return `<c:ser>
        <c:idx val="${idx}"/>
        <c:order val="${idx}"/>
        <c:tx><c:strRef><c:f>${xmlV77(singleCellV77("Data", col, 1))}</c:f></c:strRef></c:tx>
        <c:marker><c:symbol val="none"/></c:marker>
        <c:cat><c:strRef><c:f>${xmlV77(catRef)}</c:f></c:strRef></c:cat>
        <c:val><c:numRef><c:f>${xmlV77(a1V77("Data", col, 2, col, rowCount + 1))}</c:f></c:numRef></c:val>
        <c:smooth val="0"/>
      </c:ser>`;
    }).join("");

    const ax1 = 100000 + Math.floor(Math.random() * 100000);
    const ax2 = 200000 + Math.floor(Math.random() * 100000);

    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <c:roundedCorners val="0"/>
  <c:chart>
    <c:title>
      <c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="1200"/><a:t>${xmlV77(title)}</a:t></a:r></a:p></c:rich></c:tx>
      <c:layout/>
    </c:title>
    <c:plotArea>
      <c:layout/>
      <c:lineChart>
        <c:grouping val="standard"/>
        <c:varyColors val="0"/>
        ${serXml}
        <c:axId val="${ax1}"/>
        <c:axId val="${ax2}"/>
      </c:lineChart>
      <c:catAx>
        <c:axId val="${ax1}"/>
        <c:scaling><c:orientation val="minMax"/></c:scaling>
        <c:delete val="0"/>
        <c:axPos val="b"/>
        <c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>UTC Time</a:t></a:r></a:p></c:rich></c:tx></c:title>
        <c:tickLblPos val="low"/>
        <c:crossAx val="${ax2}"/>
        <c:crosses val="autoZero"/>
        <c:auto val="1"/>
        <c:lblAlgn val="ctr"/>
        <c:lblOffset val="100"/>
      </c:catAx>
      <c:valAx>
        <c:axId val="${ax2}"/>
        <c:scaling><c:orientation val="minMax"/></c:scaling>
        <c:delete val="0"/>
        <c:axPos val="l"/>
        <c:majorGridlines/>
        <c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>${xmlV77(yAxisTitle)}</a:t></a:r></a:p></c:rich></c:tx></c:title>
        <c:numFmt formatCode="General" sourceLinked="1"/>
        <c:tickLblPos val="nextTo"/>
        <c:crossAx val="${ax1}"/>
        <c:crosses val="autoZero"/>
        <c:crossBetween val="between"/>
      </c:valAx>
    </c:plotArea>
    <c:legend>
      <c:legendPos val="r"/>
      <c:layout/>
      <c:overlay val="0"/>
    </c:legend>
    <c:plotVisOnly val="1"/>
    <c:dispBlanksAs val="gap"/>
    <c:showDLblsOverMax val="0"/>
  </c:chart>
  <c:printSettings>
    <c:headerFooter/>
    <c:pageMargins b="0.75" l="0.7" r="0.7" t="0.75" header="0.3" footer="0.3"/>
    <c:pageSetup/>
  </c:printSettings>
</c:chartSpace>`;
  }

  function workbookXmlV77(sheets) {
    const sheetXml = sheets.map((s, idx) => `<sheet name="${xmlV77(s.name)}" sheetId="${idx + 1}" r:id="rId${idx + 1}"/>`).join("");
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <workbookPr/>
  <sheets>${sheetXml}</sheets>
</workbook>`;
  }

  function workbookRelsXmlV77(sheets) {
    const rels = sheets.map((s, idx) => `<Relationship Id="rId${idx + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet${idx + 1}.xml"/>`).join("");
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  ${rels}
  <Relationship Id="rId${sheets.length + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>`;
  }

  function rootRelsXmlV77() {
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>`;
  }

  function stylesXmlV77() {
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="1"><font><sz val="11"/><color theme="1"/><name val="Calibri"/><family val="2"/></font></fonts>
  <fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>
  <borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>
  <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>`;
  }

  function contentTypesXmlV77(sheetCount, chartCount) {
    let overrides = `
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>`;
    for (let i = 1; i <= sheetCount; i++) overrides += `\n  <Override PartName="/xl/worksheets/sheet${i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>`;
    for (let i = 1; i <= chartCount; i++) {
      overrides += `\n  <Override PartName="/xl/drawings/drawing${i}.xml" ContentType="application/vnd.openxmlformats-officedocument.drawing+xml"/>`;
      overrides += `\n  <Override PartName="/xl/charts/chart${i}.xml" ContentType="application/vnd.openxmlformats-officedocument.drawingml.chart+xml"/>`;
    }
    return `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  ${overrides}
</Types>`;
  }

  function dataRowsV77(series) {
    const headers = [
      "time_utc",
      "l1_error_m",
      "gdop",
      "pdop",
      "hdop",
      "vdop",
      "tdop",
      "gdop_x_l1_m",
      "pdop_x_l1_m",
      "hdop_x_l1_m",
      "vdop_x_l1_m",
      "tdop_x_l1_m",
      "visible_sat_count",
      "tec_tecu",
      "selected_lat",
      "selected_lon",
      "grid_lat",
      "grid_lon",
    ];
    const rows = [headers];
    for (const r of series.rows || []) {
      rows.push([
        r.time || "",
        finiteV77(r.l1),
        finiteV77(r.gdop),
        finiteV77(r.pdop),
        finiteV77(r.hdop),
        finiteV77(r.vdop),
        finiteV77(r.tdop),
        finiteV77(r.gdoptec),
        finiteV77(r.pdoptec),
        finiteV77(r.hdoptec),
        finiteV77(r.vdoptec),
        finiteV77(r.tdoptec),
        finiteV77(r.count),
        finiteV77(r.tec),
        finiteV77(r.selected_lat),
        finiteV77(r.selected_lon),
        finiteV77(r.lat),
        finiteV77(r.lon),
      ]);
    }
    return rows;
  }

  async function exportPointDopExcelWithChartsV77() {
    if (!window.swiftPointDopLastSeriesV65 && window.swiftRenderPointDopGraphV65) {
      window.swiftRenderPointDopGraphV65();
      await new Promise(r => setTimeout(r, 150));
    }

    const series = window.swiftPointDopLastSeriesV65;
    if (!series || !Array.isArray(series.rows) || !series.rows.length) {
      alert("No chart data to export. Select coordinates and click Refresh chart.");
      return;
    }

    await loadJsZipV77();

    const rows = dataRowsV77(series);
    const rowCount = rows.length - 1;
    const charts = [
      { name: "Chart_DOP_All", title: "DOP time series", y: "DOP", series: [
        { col: 3 }, { col: 4 }, { col: 5 }, { col: 6 }, { col: 7 },
      ]},
      { name: "Chart_L1_Error", title: "L1 positioning error from TEC", y: "L1 error [m]", series: [
        { col: 2 },
      ]},
      { name: "Chart_DOPxL1_All", title: "DOP × L1 positioning error", y: "DOP × L1 error [m]", series: [
        { col: 8 }, { col: 9 }, { col: 10 }, { col: 11 }, { col: 12 },
      ]},
      { name: "GDOP", title: "GDOP", y: "GDOP", series: [{ col: 3 }] },
      { name: "PDOP", title: "PDOP", y: "PDOP", series: [{ col: 4 }] },
      { name: "HDOP", title: "HDOP", y: "HDOP", series: [{ col: 5 }] },
      { name: "VDOP", title: "VDOP", y: "VDOP", series: [{ col: 6 }] },
      { name: "TDOP", title: "TDOP", y: "TDOP", series: [{ col: 7 }] },
      { name: "GDOPxL1", title: "GDOP × L1 error", y: "GDOP × L1 error [m]", series: [{ col: 8 }] },
      { name: "PDOPxL1", title: "PDOP × L1 error", y: "PDOP × L1 error [m]", series: [{ col: 9 }] },
      { name: "HDOPxL1", title: "HDOP × L1 error", y: "HDOP × L1 error [m]", series: [{ col: 10 }] },
      { name: "VDOPxL1", title: "VDOP × L1 error", y: "VDOP × L1 error [m]", series: [{ col: 11 }] },
      { name: "TDOPxL1", title: "TDOP × L1 error", y: "TDOP × L1 error [m]", series: [{ col: 12 }] },
      { name: "SatCount", title: "Visible satellite count", y: "Sat count", series: [{ col: 13 }] },
    ];

    const sheets = [
      { name: "Summary", type: "summary" },
      { name: "Data", type: "data" },
      ...charts.map(c => ({ name: c.name, type: "chart" })),
    ];

    const zip = new JSZip();

    zip.file("[Content_Types].xml", contentTypesXmlV77(sheets.length, charts.length));
    zip.folder("_rels").file(".rels", rootRelsXmlV77());
    zip.folder("xl").file("workbook.xml", workbookXmlV77(sheets));
    zip.folder("xl").file("styles.xml", stylesXmlV77());
    zip.folder("xl").folder("_rels").file("workbook.xml.rels", workbookRelsXmlV77(sheets));

    const ws = zip.folder("xl").folder("worksheets");
    const wsRels = zip.folder("xl").folder("worksheets").folder("_rels");
    const drawings = zip.folder("xl").folder("drawings");
    const drawRels = zip.folder("xl").folder("drawings").folder("_rels");
    const chartsFolder = zip.folder("xl").folder("charts");

    ws.file("sheet1.xml", summaryXmlV77(series, rowCount));
    ws.file("sheet2.xml", sheetXmlV77(rows));

    charts.forEach((c, idx) => {
      const sheetIdx = idx + 3;
      const chartIdx = idx + 1;
      ws.file(`sheet${sheetIdx}.xml`, chartSheetXmlV77());
      wsRels.file(`sheet${sheetIdx}.xml.rels`, sheetRelsXmlV77(chartIdx));
      drawings.file(`drawing${chartIdx}.xml`, drawingXmlV77(c.title));
      drawRels.file(`drawing${chartIdx}.xml.rels`, drawingRelsXmlV77(chartIdx));
      chartsFolder.file(`chart${chartIdx}.xml`, chartXmlV77(c.title, c.y, c.series, rowCount));
    });

    const blob = await zip.generateAsync({
      type: "blob",
      mimeType: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
      compression: "DEFLATE",
    });

    const lat = Number(series.rows[0]?.selected_lat || 0).toFixed(2);
    const lon = Number(series.rows[0]?.selected_lon || 0).toFixed(2);
    const fname = `swifttec_point_dop_charts_${lat}_${lon}.xlsx`;

    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = fname;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      URL.revokeObjectURL(a.href);
      a.remove();
    }, 1000);
  }

  function patchExportButtonsV77() {
    const panel = q77("swiftPointDopPanelV65");
    if (!panel) return;

    const oldBtn = q77("swiftPointDopExcelBtnV66");
    if (oldBtn && !oldBtn.dataset.v77Patched) {
      oldBtn.dataset.v77Patched = "1";
      oldBtn.textContent = "Export Excel";
      oldBtn.title = "Legacy Excel data table";
    }

    if (q77("swiftPointDopExcelChartBtnV77")) return;
    const row = panel.querySelector(".swift-v65-row");
    if (!row) return;

    const btn = document.createElement("button");
    btn.id = "swiftPointDopExcelChartBtnV77";
    btn.className = "swift-v65-btn";
    btn.type = "button";
    btn.textContent = "Export Excel with charts";
    btn.title = "Export the Data sheet and native Excel charts for DOP / L1 positioning errors";
    btn.onclick = exportPointDopExcelWithChartsV77;
    row.appendChild(btn);
  }

  function bootV77() {
    for (const delay of [600, 1200, 2200, 3600]) {
      setTimeout(patchExportButtonsV77, delay);
    }
  }

  window.swiftExportPointDopExcelWithChartsV77 = exportPointDopExcelWithChartsV77;
  readyV77(bootV77);
})();