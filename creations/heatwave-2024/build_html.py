#!/usr/bin/env python3
"""Build a standalone, lossless (0.25°, 0.01°C) interactive HTML dashboard
for Korean Peninsula High-SST (2024) analysis.
"""

from __future__ import annotations

import argparse
import base64
import json
import zlib
from datetime import datetime
from pathlib import Path

import netCDF4 as nc
import numpy as np

EARTH_RADIUS_KM = 6371.0

SUB_REGIONS = [
    {"id": "west", "name": "서해", "bounds": [34.0, 39.0, 122.0, 126.5]},
    {"id": "south", "name": "남해", "bounds": [33.5, 35.5, 126.0, 129.5]},
    {"id": "jeju", "name": "제주 주변", "bounds": [32.0, 34.0, 125.0, 127.5]},
    {"id": "east", "name": "동해", "bounds": [35.5, 41.0, 128.5, 134.0]},
]


def cell_areas_km2(lat_vals: np.ndarray, dlat: float, dlon: float) -> np.ndarray:
    dlon_rad = np.deg2rad(dlon)
    half = dlat / 2.0
    lat_hi = np.deg2rad(np.clip(lat_vals + half, -90.0, 90.0))
    lat_lo = np.deg2rad(np.clip(lat_vals - half, -90.0, 90.0))
    return (EARTH_RADIUS_KM ** 2) * dlon_rad * (np.sin(lat_hi) - np.sin(lat_lo))


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>__YEAR__년 한반도 주변 고수온 관측 대시보드</title>
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --accent: #ea580c;
    --accent-dark: #9a3412;
    --accent-soft: #fff7ed;
    --danger: #dc2626;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Malgun Gothic", "Apple SD Gothic Neo", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .container {
    max-width: 1320px;
    margin: 0 auto;
    padding: 20px 20px 28px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px;
    margin-bottom: 16px;
  }
  h1 {
    margin: 0;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.02em;
  }
  .subtitle {
    margin: 4px 0 0;
    font-size: 13px;
    color: var(--muted);
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 10px;
    border-radius: 999px;
    background: #eff6ff;
    color: #1d4ed8;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #bfdbfe;
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .kpi-label {
    font-size: 12px;
    color: var(--muted);
    font-weight: 600;
    margin-bottom: 4px;
  }
  .kpi-value {
    font-size: 22px;
    font-weight: 800;
    color: var(--text);
    letter-spacing: -0.02em;
  }
  .kpi-sub {
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
  }
  .controls {
    display: grid;
    grid-template-columns: auto 1.5fr 1fr auto;
    align-items: center;
    gap: 16px;
    margin-bottom: 14px;
  }
  .control-group {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .control-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    font-weight: 700;
    color: #334155;
  }
  .control-head .val {
    color: var(--accent-dark);
    font-variant-numeric: tabular-nums;
  }
  input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .btn-row {
    display: flex;
    gap: 6px;
    align-items: center;
  }
  button {
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 12.5px;
    font-weight: 700;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
    white-space: nowrap;
  }
  button:hover { background: #f1f5f9; }
  button.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  button.primary:hover { background: #c2410c; }
  button.active {
    background: var(--accent-soft);
    border-color: #fdba74;
    color: var(--accent-dark);
  }
  .main-grid {
    display: grid;
    grid-template-columns: 1.12fr 1fr;
    gap: 14px;
    margin-bottom: 14px;
  }
  .panel-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 8px;
  }
  .panel-title {
    margin: 0;
    font-size: 14.5px;
    font-weight: 800;
  }
  .panel-note {
    font-size: 11.5px;
    color: var(--muted);
  }
  .map-wrap {
    position: relative;
    width: 100%;
  }
  canvas {
    display: block;
    width: 100%;
    border-radius: 8px;
  }
  #mapCanvas {
    border: 1px solid var(--border);
    cursor: crosshair;
    background: #e2e8f0;
  }
  .tooltip {
    position: absolute;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.92);
    color: #f8fafc;
    font-size: 11.5px;
    padding: 6px 9px;
    border-radius: 6px;
    white-space: nowrap;
    display: none;
    z-index: 10;
    box-shadow: 0 4px 12px rgba(15,23,42,0.2);
  }
  .colorbar-wrap {
    margin-top: 8px;
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 11.5px;
    color: var(--muted);
  }
  .colorbar {
    flex: 1;
    height: 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
  }
  .right-stack {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .chart-wrap canvas {
    border: 1px solid #f1f5f9;
    background: #fcfdff;
  }
  #areaCanvas { cursor: pointer; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    font-variant-numeric: tabular-nums;
  }
  th, td {
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }
  th:first-child, td:first-child { text-align: left; }
  th {
    font-size: 11.5px;
    color: var(--muted);
    font-weight: 700;
    background: #f8fafc;
  }
  tr:last-child td { border-bottom: none; }
  .bar-cell {
    width: 180px;
  }
  .bar-track {
    height: 10px;
    background: #f1f5f9;
    border-radius: 999px;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #fb923c, #dc2626);
    border-radius: 999px;
  }
  footer {
    margin-top: 14px;
    font-size: 12px;
    color: var(--muted);
    text-align: center;
  }
  #loadingOverlay {
    position: fixed;
    inset: 0;
    background: rgba(248, 250, 252, 0.96);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 8px;
    z-index: 999;
    font-weight: 700;
    color: #334155;
  }
  @media (max-width: 980px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .controls { grid-template-columns: 1fr; }
    .main-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div id="loadingOverlay">
  <div>고수온 데이터(0.25° 무손실)를 여는 중…</div>
  <div id="loadingErr" style="font-size:12px;color:#dc2626;"></div>
</div>

<div class="container">
  <header>
    <div>
      <h1>__YEAR__년 한반도 주변 고수온 관측 대시보드</h1>
      <p class="subtitle">
        해역 __LAT_MIN__°~__LAT_MAX__°N, __LON_MIN__°~__LON_MAX__°E · 바다 면적 <span id="totalAreaText">-</span>만 km² · 지도 클릭 시 지점 시계열 연동
      </p>
    </div>
    <div class="badge">NOAA OISST v2.1 · 0.25° 무손실 · 단일 계산 엔진</div>
  </header>

  <section class="kpi-grid">
    <div class="card">
      <div class="kpi-label" id="kpiDaysLabel">관측 기간 (28.0°C+)</div>
      <div class="kpi-value" id="kpiDays">-</div>
      <div class="kpi-sub" id="kpiDaysSub">-</div>
    </div>
    <div class="card">
      <div class="kpi-label">최대 면적일 (Peak)</div>
      <div class="kpi-value" id="kpiPeakArea">-</div>
      <div class="kpi-sub" id="kpiPeakSub">-</div>
    </div>
    <div class="card">
      <div class="kpi-label">최장 연속 지속 (단일 격자)</div>
      <div class="kpi-value" id="kpiStreak">-</div>
      <div class="kpi-sub" id="kpiStreakSub">-</div>
    </div>
    <div class="card">
      <div class="kpi-label">연중 최고 표층 수온</div>
      <div class="kpi-value" id="kpiHottest">-</div>
      <div class="kpi-sub" id="kpiHottestSub">-</div>
    </div>
  </section>

  <section class="card controls">
    <div class="btn-row">
      <button id="playBtn" class="primary">▶ 재생</button>
      <button id="peakBtn">최대일</button>
    </div>
    <div class="control-group">
      <div class="control-head">
        <span>날짜</span>
        <span class="val" id="dateDisplay">-</span>
      </div>
      <input type="range" id="dateSlider" min="0" max="365" step="1" value="232">
    </div>
    <div class="control-group">
      <div class="control-head">
        <span>고수온 기준 온도</span>
        <span class="val" id="threshDisplay">28.0°C</span>
      </div>
      <input type="range" id="threshSlider" min="24" max="30" step="0.5" value="28">
    </div>
    <div class="btn-row">
      <button id="modeTempBtn" class="active">수온 지도</button>
      <button id="modeDaysBtn">누적 일수</button>
    </div>
  </section>

  <section class="main-grid">
    <div class="card">
      <div class="panel-head">
        <h2 class="panel-title" id="mapTitle">선택일 표층 수온 및 고수온 영역</h2>
        <span class="panel-note">바다 클릭 → 우측 지점 시계열 갱신</span>
      </div>
      <div class="map-wrap">
        <canvas id="mapCanvas" width="720" height="510"></canvas>
        <div id="mapTooltip" class="tooltip"></div>
      </div>
      <div class="colorbar-wrap">
        <span id="cbMin">14°C</span>
        <div id="cbBar" class="colorbar"></div>
        <span id="cbMax">32°C</span>
        <span id="cbDesc">· 기준선 이상은 진한 주황~적색 + 경계선 표시</span>
      </div>
    </div>

    <div class="right-stack">
      <div class="card chart-wrap">
        <div class="panel-head">
          <h2 class="panel-title" id="areaTitle">날짜별 28.0°C 이상 면적 추이</h2>
          <span class="panel-note">클릭하면 해당 날짜로 이동</span>
        </div>
        <canvas id="areaCanvas" width="560" height="225"></canvas>
      </div>

      <div class="card chart-wrap">
        <div class="panel-head">
          <h2 class="panel-title" id="pointTitle">선택 지점 연중 수온 변화</h2>
          <span class="panel-note" id="pointMeta">-</span>
        </div>
        <canvas id="pointCanvas" width="560" height="225"></canvas>
      </div>
    </div>
  </section>

  <section class="card">
    <div class="panel-head">
      <h2 class="panel-title" id="regionTitle">권역별 실시간 비교 (28.0°C 기준)</h2>
      <span class="panel-note">임계값을 바꾸면 지도·면적·권역 통계가 동시에 다시 계산됩니다</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>권역</th>
          <th>바다 면적(km²)</th>
          <th>관측 일수</th>
          <th>최대 면적일</th>
          <th>최대 비율</th>
          <th>평균 누적 일수</th>
          <th>최장 연속 일수</th>
          <th class="bar-cell">최장 연속 막대</th>
          <th>최고 수온</th>
        </tr>
      </thead>
      <tbody id="regionBody"></tbody>
    </table>
  </section>

  <footer>
    데이터: NOAA/NCEI OISST v2.1 (__YEAR__, 0.25° 격자, 일평균 표층 수온, 0.01°C 정밀도) &nbsp;|&nbsp;
    한계: 약 25km 격자 평균이므로 내만 국지 수온·수심별 수온·순간 피크와는 차이가 있습니다.
  </footer>
</div>

<script id="meta-json" type="application/json">__META_JSON__</script>
<script>
(() => {
  const META = JSON.parse(document.getElementById("meta-json").textContent);
  const PAYLOAD_B64 = "__PAYLOAD_B64__";

  const nT = META.dates.length;
  const nLat = META.lat.length;
  const nLon = META.lon.length;
  const nOcean = META.ocean_count;

  // Map (row, col) -> ocean index (-1 for land)
  const cellToOcean = new Int32Array(nLat * nLon);
  cellToOcean.fill(-1);
  const oceanRow = new Int16Array(nOcean);
  const oceanCol = new Int16Array(nOcean);
  const oceanArea = new Float64Array(nOcean);
  for (let i = 0; i < nOcean; i++) {
    const r = META.ocean_rc[i * 2];
    const c = META.ocean_rc[i * 2 + 1];
    cellToOcean[r * nLon + c] = i;
    oceanRow[i] = r;
    oceanCol[i] = c;
    oceanArea[i] = META.row_areas_km2[r];
  }

  let totalOceanArea = 0;
  for (let i = 0; i < nOcean; i++) totalOceanArea += oceanArea[i];

  // Sub-region ocean index lists
  const regionIndices = META.sub_regions.map(reg => {
    const [la0, la1, lo0, lo1] = reg.bounds;
    const idxs = [];
    let area = 0;
    for (let i = 0; i < nOcean; i++) {
      const la = META.lat[oceanRow[i]];
      const lo = META.lon[oceanCol[i]];
      if (la >= la0 && la <= la1 && lo >= lo0 && lo <= lo1) {
        idxs.push(i);
        area += oceanArea[i];
      }
    }
    return { ...reg, idxs, area };
  });

  // State
  let sstI16 = null; // Int16Array(nT * nOcean), centi-degrees C, -32768 missing
  let thresholdC = 28.0;
  let dayIdx = 0;
  let mapMode = "temp"; // "temp" | "days"
  let selectedOcean = 0;
  let playing = false;
  let playTimer = null;

  // Recomputed stats cache
  let dailyArea = new Float64Array(nT);
  let dailyPct = new Float64Array(nT);
  let cumDays = new Int16Array(nOcean);
  let maxStreak = new Int16Array(nOcean);
  let firstIdx = -1;
  let lastIdx = -1;
  let daysAnyHot = 0;
  let peakIdx = 0;
  let globalMaxStreak = 0;
  let hottestVal = -999;
  let hottestDay = 0;
  let hottestOcean = 0;

  // DOM refs
  const $ = id => document.getElementById(id);
  const mapCanvas = $("mapCanvas");
  const mapCtx = mapCanvas.getContext("2d");
  const areaCanvas = $("areaCanvas");
  const areaCtx = areaCanvas.getContext("2d");
  const pointCanvas = $("pointCanvas");
  const pointCtx = pointCanvas.getContext("2d");
  const tooltip = $("mapTooltip");

  async function decodePayload() {
    const binStr = atob(PAYLOAD_B64);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
    if (typeof DecompressionStream !== "function") {
      throw new Error("이 브라우저는 DecompressionStream을 지원하지 않습니다. 최신 Chrome/Edge/Firefox로 열어주세요.");
    }
    const ds = new DecompressionStream("deflate");
    const writer = ds.writable.getWriter();
    writer.write(bytes);
    writer.close();
    const outBuf = await new Response(ds.readable).arrayBuffer();
    return new Int16Array(outBuf);
  }

  function findNearestOcean(targetLat, targetLon) {
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < nOcean; i++) {
      const d = (META.lat[oceanRow[i]] - targetLat) ** 2 + (META.lon[oceanCol[i]] - targetLon) ** 2;
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }

  function computeGlobalHottest() {
    hottestVal = -32768;
    for (let t = 0; t < nT; t++) {
      const base = t * nOcean;
      for (let i = 0; i < nOcean; i++) {
        const v = sstI16[base + i];
        if (v !== -32768 && v > hottestVal) {
          hottestVal = v;
          hottestDay = t;
          hottestOcean = i;
        }
      }
    }
  }

  function recomputeForThreshold(threshC) {
    thresholdC = threshC;
    const thI16 = Math.round(threshC * 100);
    cumDays.fill(0);
    maxStreak.fill(0);
    const curRun = new Int16Array(nOcean);

    firstIdx = -1;
    lastIdx = -1;
    daysAnyHot = 0;
    peakIdx = 0;
    let peakArea = -1;

    for (let t = 0; t < nT; t++) {
      const base = t * nOcean;
      let aSum = 0;
      for (let i = 0; i < nOcean; i++) {
        const v = sstI16[base + i];
        if (v !== -32768 && v >= thI16) {
          aSum += oceanArea[i];
          cumDays[i]++;
          const run = curRun[i] + 1;
          curRun[i] = run;
          if (run > maxStreak[i]) maxStreak[i] = run;
        } else {
          curRun[i] = 0;
        }
      }
      dailyArea[t] = aSum;
      dailyPct[t] = (aSum / totalOceanArea) * 100;
      if (aSum > 0) {
        if (firstIdx === -1) firstIdx = t;
        lastIdx = t;
        daysAnyHot++;
      }
      if (aSum > peakArea) {
        peakArea = aSum;
        peakIdx = t;
      }
    }

    globalMaxStreak = 0;
    for (let i = 0; i < nOcean; i++) {
      if (maxStreak[i] > globalMaxStreak) globalMaxStreak = maxStreak[i];
    }

    updateKPIs();
    updateRegionTable(thI16);
    renderAll();
  }

  function updateKPIs() {
    const thStr = thresholdC.toFixed(1) + "°C";
    $("totalAreaText").textContent = (totalOceanArea / 10000).toFixed(1);
    $("kpiDaysLabel").textContent = `관측 기간 (${thStr}+)`;
    $("kpiDays").textContent = `${daysAnyHot}일`;
    $("kpiDaysSub").textContent = daysAnyHot > 0
      ? `${META.dates[firstIdx]} ~ ${META.dates[lastIdx]}`
      : "기준 이상 해역 없음";

    $("kpiPeakArea").textContent = `${(dailyArea[peakIdx] / 10000).toFixed(1)}만 km²`;
    $("kpiPeakSub").textContent = `${META.dates[peakIdx]} (${dailyPct[peakIdx].toFixed(1)}%)`;

    $("kpiStreak").textContent = `${globalMaxStreak}일`;
    let maxCum = 0;
    for (let i = 0; i < nOcean; i++) if (cumDays[i] > maxCum) maxCum = cumDays[i];
    $("kpiStreakSub").textContent = `최다 누적 ${maxCum}일`;

    $("kpiHottest").textContent = `${(hottestVal / 100).toFixed(2)}°C`;
    $("kpiHottestSub").textContent =
      `${META.dates[hottestDay]} (${META.lat[oceanRow[hottestOcean]].toFixed(2)}°N, ${META.lon[oceanCol[hottestOcean]].toFixed(2)}°E)`;

    $("areaTitle").textContent = `날짜별 ${thStr} 이상 면적 추이 (만 km²)`;
    $("regionTitle").textContent = `권역별 실시간 비교 (${thStr} 기준)`;
    $("threshDisplay").textContent = thStr;
  }

  function updateRegionTable(thI16) {
    const tbody = $("regionBody");
    const rows = regionIndices.map(reg => {
      let daysAny = 0;
      let peakA = -1;
      let peakD = 0;
      let sumCum = 0;
      let maxStr = 0;
      let maxVal = -32768;

      for (let t = 0; t < nT; t++) {
        const base = t * nOcean;
        let a = 0;
        for (let k = 0; k < reg.idxs.length; k++) {
          const i = reg.idxs[k];
          const v = sstI16[base + i];
          if (v !== -32768) {
            if (v >= thI16) a += oceanArea[i];
            if (v > maxVal) maxVal = v;
          }
        }
        if (a > 0) daysAny++;
        if (a > peakA) { peakA = a; peakD = t; }
      }
      for (let k = 0; k < reg.idxs.length; k++) {
        const i = reg.idxs[k];
        sumCum += cumDays[i];
        if (maxStreak[i] > maxStr) maxStr = maxStreak[i];
      }
      const meanCum = reg.idxs.length ? sumCum / reg.idxs.length : 0;
      const peakPct = reg.area > 0 ? (Math.max(0, peakA) / reg.area) * 100 : 0;
      return { name: reg.name, area: reg.area, daysAny, peakDate: META.dates[peakD], peakPct, meanCum, maxStr, maxVal };
    });

    const maxBar = Math.max(1, ...rows.map(r => r.maxStr));
    tbody.innerHTML = rows.map(r => `
      <tr>
        <td><strong>${r.name}</strong></td>
        <td>${Math.round(r.area).toLocaleString()}</td>
        <td>${r.daysAny}일</td>
        <td>${r.daysAny > 0 ? r.peakDate : "-"}</td>
        <td>${r.peakPct.toFixed(1)}%</td>
        <td>${r.meanCum.toFixed(1)}일</td>
        <td><strong>${r.maxStr}일</strong></td>
        <td class="bar-cell"><div class="bar-track"><div class="bar-fill" style="width:${(r.maxStr/maxBar*100).toFixed(1)}%"></div></div></td>
        <td>${(r.maxVal / 100).toFixed(2)}°C</td>
      </tr>
    `).join("");
  }

  // Color ramps
  function lerp(a, b, t) { return a + (b - a) * t; }
  function ramp(stops, t) {
    t = Math.max(0, Math.min(1, t));
    for (let i = 0; i < stops.length - 1; i++) {
      const [p0, c0] = stops[i];
      const [p1, c1] = stops[i + 1];
      if (t >= p0 && t <= p1) {
        const u = (t - p0) / (p1 - p0);
        return [
          Math.round(lerp(c0[0], c1[0], u)),
          Math.round(lerp(c0[1], c1[1], u)),
          Math.round(lerp(c0[2], c1[2], u)),
        ];
      }
    }
    return stops[stops.length - 1][1];
  }

  const TEMP_STOPS = [
    [0.0, [30, 64, 175]],
    [0.32, [59, 130, 246]],
    [0.55, [254, 243, 199]],
    [0.75, [251, 146, 60]],
    [0.9, [220, 38, 38]],
    [1.0, [127, 29, 29]],
  ];
  const DAYS_STOPS = [
    [0.0, [254, 252, 232]],
    [0.25, [254, 215, 170]],
    [0.55, [249, 115, 22]],
    [0.8, [220, 38, 38]],
    [1.0, [127, 29, 29]],
  ];

  // Offscreen grid buffer for crisp fast drawing
  const off = document.createElement("canvas");
  off.width = nLon;
  off.height = nLat;
  const offCtx = off.getContext("2d");

  const MAP_PAD = { left: 42, right: 12, top: 12, bottom: 28 };

  function renderMap() {
    const W = mapCanvas.width;
    const H = mapCanvas.height;
    const plotW = W - MAP_PAD.left - MAP_PAD.right;
    const plotH = H - MAP_PAD.top - MAP_PAD.bottom;

    mapCtx.clearRect(0, 0, W, H);
    mapCtx.fillStyle = "#f8fafc";
    mapCtx.fillRect(0, 0, W, H);

    const img = offCtx.createImageData(nLon, nLat);
    const d = img.data;
    const base = dayIdx * nOcean;
    const thI16 = Math.round(thresholdC * 100);
    let maxCum = 1;
    if (mapMode === "days") {
      for (let i = 0; i < nOcean; i++) if (cumDays[i] > maxCum) maxCum = cumDays[i];
      maxCum = Math.max(30, maxCum);
    }

    for (let r = 0; r < nLat; r++) {
      const py = nLat - 1 - r; // north at top
      for (let c = 0; c < nLon; c++) {
        const idx = cellToOcean[r * nLon + c];
        const p = (py * nLon + c) * 4;
        if (idx === -1) {
          d[p] = 226; d[p + 1] = 232; d[p + 2] = 240; d[p + 3] = 255; // land
          continue;
        }
        let rgb;
        if (mapMode === "temp") {
          const v = sstI16[base + idx];
          if (v === -32768) {
            d[p] = 226; d[p + 1] = 232; d[p + 2] = 240; d[p + 3] = 255;
            continue;
          }
          const t = (v / 100 - 14) / (32 - 14);
          rgb = ramp(TEMP_STOPS, t);
          // Slight emphasis on >= threshold edge
          if (v >= thI16) {
            const left = c > 0 ? cellToOcean[r * nLon + (c - 1)] : -1;
            const right = c < nLon - 1 ? cellToOcean[r * nLon + (c + 1)] : -1;
            const up = r < nLat - 1 ? cellToOcean[(r + 1) * nLon + c] : -1;
            const down = r > 0 ? cellToOcean[(r - 1) * nLon + c] : -1;
            const isEdge =
              (left >= 0 && sstI16[base + left] !== -32768 && sstI16[base + left] < thI16) ||
              (right >= 0 && sstI16[base + right] !== -32768 && sstI16[base + right] < thI16) ||
              (up >= 0 && sstI16[base + up] !== -32768 && sstI16[base + up] < thI16) ||
              (down >= 0 && sstI16[base + down] !== -32768 && sstI16[base + down] < thI16);
            if (isEdge) rgb = [15, 23, 42];
          }
        } else {
          const days = cumDays[idx];
          rgb = ramp(DAYS_STOPS, days / maxCum);
        }
        d[p] = rgb[0]; d[p + 1] = rgb[1]; d[p + 2] = rgb[2]; d[p + 3] = 255;
      }
    }
    offCtx.putImageData(img, 0, 0);

    mapCtx.imageSmoothingEnabled = false;
    mapCtx.drawImage(off, MAP_PAD.left, MAP_PAD.top, plotW, plotH);

    // Axes frame & ticks
    mapCtx.strokeStyle = "#cbd5e1";
    mapCtx.lineWidth = 1;
    mapCtx.strokeRect(MAP_PAD.left, MAP_PAD.top, plotW, plotH);

    mapCtx.fillStyle = "#475569";
    mapCtx.font = "11px Malgun Gothic, sans-serif";
    mapCtx.textAlign = "center";
    for (let lo = 120; lo <= 140; lo += 5) {
      const fx = (lo - META.lon[0]) / (META.lon[nLon - 1] - META.lon[0]);
      const x = MAP_PAD.left + fx * plotW;
      mapCtx.fillText(`${lo}°E`, x, H - 10);
      mapCtx.strokeStyle = "rgba(255,255,255,0.28)";
      mapCtx.beginPath(); mapCtx.moveTo(x, MAP_PAD.top); mapCtx.lineTo(x, MAP_PAD.top + plotH); mapCtx.stroke();
    }
    mapCtx.textAlign = "right";
    mapCtx.textBaseline = "middle";
    for (let la = 30; la <= 44; la += 2) {
      const fy = (META.lat[nLat - 1] - la) / (META.lat[nLat - 1] - META.lat[0]);
      const y = MAP_PAD.top + fy * plotH;
      mapCtx.fillText(`${la}°N`, MAP_PAD.left - 6, y);
      mapCtx.strokeStyle = "rgba(255,255,255,0.28)";
      mapCtx.beginPath(); mapCtx.moveTo(MAP_PAD.left, y); mapCtx.lineTo(MAP_PAD.left + plotW, y); mapCtx.stroke();
    }

    // Selected point marker
    const sr = oceanRow[selectedOcean];
    const sc = oceanCol[selectedOcean];
    const sx = MAP_PAD.left + ((sc + 0.5) / nLon) * plotW;
    const sy = MAP_PAD.top + ((nLat - 1 - sr + 0.5) / nLat) * plotH;
    mapCtx.strokeStyle = "#0f172a";
    mapCtx.fillStyle = "#ffffff";
    mapCtx.lineWidth = 2.5;
    mapCtx.beginPath(); mapCtx.arc(sx, sy, 5.5, 0, Math.PI * 2); mapCtx.fill(); mapCtx.stroke();

    // Update map header & colorbar
    if (mapMode === "temp") {
      $("mapTitle").textContent = `${META.dates[dayIdx]} 표층 수온 및 ${thresholdC.toFixed(1)}°C 경계선`;
      $("cbMin").textContent = "14°C";
      $("cbMax").textContent = "32°C";
      $("cbBar").style.background = "linear-gradient(90deg, #1e40af, #3b82f6, #fef3c7, #fb923c, #dc2626, #7f1d1d)";
      $("cbDesc").textContent = `· 검은 선 = ${thresholdC.toFixed(1)}°C 경계`;
    } else {
      $("mapTitle").textContent = `격자별 ${thresholdC.toFixed(1)}°C 이상 누적 지속 일수`;
      $("cbMin").textContent = "0일";
      $("cbMax").textContent = `${maxCum}일`;
      $("cbBar").style.background = "linear-gradient(90deg, #fefce8, #fed7aa, #f97316, #dc2626, #7f1d1d)";
      $("cbDesc").textContent = "· 1년 전체 누적 기준";
    }
    $("dateDisplay").textContent = `${META.dates[dayIdx]} (${(dailyArea[dayIdx]/10000).toFixed(1)}만 km², ${dailyPct[dayIdx].toFixed(1)}%)`;
  }

  function renderAreaChart() {
    const W = areaCanvas.width;
    const H = areaCanvas.height;
    const pad = { left: 48, right: 14, top: 18, bottom: 26 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    areaCtx.clearRect(0, 0, W, H);
    areaCtx.fillStyle = "#fcfdff";
    areaCtx.fillRect(0, 0, W, H);

    let maxA = 10;
    for (let t = 0; t < nT; t++) {
      const a = dailyArea[t] / 10000;
      if (a > maxA) maxA = a;
    }
    const yMax = Math.ceil((maxA * 1.12) / 25) * 25;

    // Grid
    areaCtx.strokeStyle = "#e2e8f0";
    areaCtx.fillStyle = "#64748b";
    areaCtx.font = "10.5px Malgun Gothic, sans-serif";
    areaCtx.textAlign = "right";
    areaCtx.textBaseline = "middle";
    for (let k = 0; k <= 4; k++) {
      const v = (yMax * k) / 4;
      const y = pad.top + ph - (v / yMax) * ph;
      areaCtx.beginPath(); areaCtx.moveTo(pad.left, y); areaCtx.lineTo(W - pad.right, y); areaCtx.stroke();
      areaCtx.fillText(`${Math.round(v)}`, pad.left - 6, y);
    }

    // Month labels
    areaCtx.textAlign = "center";
    areaCtx.textBaseline = "top";
    for (let m = 1; m <= 12; m++) {
      const key = `${META.year}-${String(m).padStart(2, "0")}-01`;
      const i = META.dates.indexOf(key);
      if (i >= 0) {
        const x = pad.left + (i / (nT - 1)) * pw;
        areaCtx.fillText(`${m}월`, x, H - 19);
      }
    }

    // Area fill
    areaCtx.beginPath();
    areaCtx.moveTo(pad.left, pad.top + ph);
    for (let t = 0; t < nT; t++) {
      const x = pad.left + (t / (nT - 1)) * pw;
      const y = pad.top + ph - ((dailyArea[t] / 10000) / yMax) * ph;
      areaCtx.lineTo(x, y);
    }
    areaCtx.lineTo(pad.left + pw, pad.top + ph);
    areaCtx.closePath();
    areaCtx.fillStyle = "rgba(249, 115, 22, 0.24)";
    areaCtx.fill();

    // Line
    areaCtx.beginPath();
    for (let t = 0; t < nT; t++) {
      const x = pad.left + (t / (nT - 1)) * pw;
      const y = pad.top + ph - ((dailyArea[t] / 10000) / yMax) * ph;
      if (t === 0) areaCtx.moveTo(x, y); else areaCtx.lineTo(x, y);
    }
    areaCtx.strokeStyle = "#ea580c";
    areaCtx.lineWidth = 2;
    areaCtx.stroke();

    // Current day cursor
    const cx = pad.left + (dayIdx / (nT - 1)) * pw;
    const cy = pad.top + ph - ((dailyArea[dayIdx] / 10000) / yMax) * ph;
    areaCtx.strokeStyle = "#0f172a";
    areaCtx.lineWidth = 1.2;
    areaCtx.setLineDash([4, 3]);
    areaCtx.beginPath(); areaCtx.moveTo(cx, pad.top); areaCtx.lineTo(cx, pad.top + ph); areaCtx.stroke();
    areaCtx.setLineDash([]);
    areaCtx.fillStyle = "#b91c1c";
    areaCtx.beginPath(); areaCtx.arc(cx, cy, 4.5, 0, Math.PI * 2); areaCtx.fill();
  }

  function renderPointChart() {
    const W = pointCanvas.width;
    const H = pointCanvas.height;
    const pad = { left: 48, right: 14, top: 18, bottom: 26 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    pointCtx.clearRect(0, 0, W, H);
    pointCtx.fillStyle = "#fcfdff";
    pointCtx.fillRect(0, 0, W, H);

    const la = META.lat[oceanRow[selectedOcean]];
    const lo = META.lon[oceanCol[selectedOcean]];
    $("pointMeta").textContent =
      `${la.toFixed(3)}°N, ${lo.toFixed(3)}°E · 누적 ${cumDays[selectedOcean]}일 · 최장 연속 ${maxStreak[selectedOcean]}일`;

    let yMin = Infinity, yMax = -Infinity;
    for (let t = 0; t < nT; t++) {
      const v = sstI16[t * nOcean + selectedOcean];
      if (v === -32768) continue;
      const c = v / 100;
      if (c < yMin) yMin = c;
      if (c > yMax) yMax = c;
    }
    yMin = Math.floor(Math.min(yMin, thresholdC - 2));
    yMax = Math.ceil(Math.max(yMax, thresholdC + 2));

    // Grid
    pointCtx.strokeStyle = "#e2e8f0";
    pointCtx.fillStyle = "#64748b";
    pointCtx.font = "10.5px Malgun Gothic, sans-serif";
    pointCtx.textAlign = "right";
    pointCtx.textBaseline = "middle";
    for (let k = 0; k <= 4; k++) {
      const v = yMin + ((yMax - yMin) * k) / 4;
      const y = pad.top + ph - ((v - yMin) / (yMax - yMin)) * ph;
      pointCtx.beginPath(); pointCtx.moveTo(pad.left, y); pointCtx.lineTo(W - pad.right, y); pointCtx.stroke();
      pointCtx.fillText(`${v.toFixed(0)}°`, pad.left - 6, y);
    }

    // Month labels
    pointCtx.textAlign = "center";
    pointCtx.textBaseline = "top";
    for (let m = 1; m <= 12; m++) {
      const key = `${META.year}-${String(m).padStart(2, "0")}-01`;
      const i = META.dates.indexOf(key);
      if (i >= 0) {
        const x = pad.left + (i / (nT - 1)) * pw;
        pointCtx.fillText(`${m}월`, x, H - 19);
      }
    }

    // Threshold line
    const ty = pad.top + ph - ((thresholdC - yMin) / (yMax - yMin)) * ph;
    pointCtx.strokeStyle = "#dc2626";
    pointCtx.lineWidth = 1.2;
    pointCtx.setLineDash([5, 4]);
    pointCtx.beginPath(); pointCtx.moveTo(pad.left, ty); pointCtx.lineTo(W - pad.right, ty); pointCtx.stroke();
    pointCtx.setLineDash([]);

    // Series line
    pointCtx.beginPath();
    let started = false;
    for (let t = 0; t < nT; t++) {
      const v = sstI16[t * nOcean + selectedOcean];
      if (v === -32768) { started = false; continue; }
      const x = pad.left + (t / (nT - 1)) * pw;
      const y = pad.top + ph - ((v / 100 - yMin) / (yMax - yMin)) * ph;
      if (!started) { pointCtx.moveTo(x, y); started = true; } else pointCtx.lineTo(x, y);
    }
    pointCtx.strokeStyle = "#2563eb";
    pointCtx.lineWidth = 2;
    pointCtx.stroke();

    // Current day point
    const cv = sstI16[dayIdx * nOcean + selectedOcean];
    const cx = pad.left + (dayIdx / (nT - 1)) * pw;
    pointCtx.strokeStyle = "#0f172a";
    pointCtx.lineWidth = 1.2;
    pointCtx.setLineDash([4, 3]);
    pointCtx.beginPath(); pointCtx.moveTo(cx, pad.top); pointCtx.lineTo(cx, pad.top + ph); pointCtx.stroke();
    pointCtx.setLineDash([]);
    if (cv !== -32768) {
      const cy = pad.top + ph - ((cv / 100 - yMin) / (yMax - yMin)) * ph;
      pointCtx.fillStyle = cv / 100 >= thresholdC ? "#dc2626" : "#2563eb";
      pointCtx.beginPath(); pointCtx.arc(cx, cy, 4.5, 0, Math.PI * 2); pointCtx.fill();
    }
  }

  function renderAll() {
    renderMap();
    renderAreaChart();
    renderPointChart();
  }

  // Events
  function canvasToGrid(evt) {
    const rect = mapCanvas.getBoundingClientRect();
    const x = (evt.clientX - rect.left) * (mapCanvas.width / rect.width);
    const y = (evt.clientY - rect.top) * (mapCanvas.height / rect.height);
    const plotW = mapCanvas.width - MAP_PAD.left - MAP_PAD.right;
    const plotH = mapCanvas.height - MAP_PAD.top - MAP_PAD.bottom;
    if (x < MAP_PAD.left || x > MAP_PAD.left + plotW || y < MAP_PAD.top || y > MAP_PAD.top + plotH) {
      return null;
    }
    const c = Math.floor(((x - MAP_PAD.left) / plotW) * nLon);
    const py = Math.floor(((y - MAP_PAD.top) / plotH) * nLat);
    const r = nLat - 1 - py;
    if (r < 0 || r >= nLat || c < 0 || c >= nLon) return null;
    return { r, c, idx: cellToOcean[r * nLon + c], relX: evt.clientX - rect.left, relY: evt.clientY - rect.top };
  }

  mapCanvas.addEventListener("mousemove", evt => {
    if (!sstI16) return;
    const g = canvasToGrid(evt);
    if (!g || g.idx === -1) {
      tooltip.style.display = "none";
      return;
    }
    const v = sstI16[dayIdx * nOcean + g.idx];
    const sstText = v === -32768 ? "결측" : `${(v / 100).toFixed(2)}°C`;
    tooltip.innerHTML =
      `${META.lat[g.r].toFixed(3)}°N, ${META.lon[g.c].toFixed(3)}°E<br>` +
      `수온: <strong>${sstText}</strong> · 누적 ${cumDays[g.idx]}일 · 최장 연속 ${maxStreak[g.idx]}일`;
    tooltip.style.display = "block";
    tooltip.style.left = Math.min(g.relX + 12, mapCanvas.clientWidth - 190) + "px";
    tooltip.style.top = Math.max(8, g.relY - 46) + "px";
  });

  mapCanvas.addEventListener("mouseleave", () => { tooltip.style.display = "none"; });

  mapCanvas.addEventListener("click", evt => {
    if (!sstI16) return;
    const g = canvasToGrid(evt);
    if (g && g.idx !== -1) {
      selectedOcean = g.idx;
      renderAll();
    }
  });

  areaCanvas.addEventListener("click", evt => {
    if (!sstI16) return;
    const rect = areaCanvas.getBoundingClientRect();
    const x = (evt.clientX - rect.left) * (areaCanvas.width / rect.width);
    const padL = 48, padR = 14;
    const pw = areaCanvas.width - padL - padR;
    const frac = Math.max(0, Math.min(1, (x - padL) / pw));
    dayIdx = Math.round(frac * (nT - 1));
    $("dateSlider").value = dayIdx;
    renderAll();
  });

  $("dateSlider").addEventListener("input", e => {
    dayIdx = Number(e.target.value);
    renderAll();
  });

  $("threshSlider").addEventListener("input", e => {
    recomputeForThreshold(Number(e.target.value));
  });

  $("peakBtn").addEventListener("click", () => {
    dayIdx = peakIdx;
    $("dateSlider").value = dayIdx;
    renderAll();
  });

  $("modeTempBtn").addEventListener("click", () => {
    mapMode = "temp";
    $("modeTempBtn").classList.add("active");
    $("modeDaysBtn").classList.remove("active");
    renderMap();
  });

  $("modeDaysBtn").addEventListener("click", () => {
    mapMode = "days";
    $("modeDaysBtn").classList.add("active");
    $("modeTempBtn").classList.remove("active");
    renderMap();
  });

  function stopPlay() {
    playing = false;
    if (playTimer) clearInterval(playTimer);
    playTimer = null;
    $("playBtn").textContent = "▶ 재생";
  }

  $("playBtn").addEventListener("click", () => {
    if (playing) {
      stopPlay();
      return;
    }
    playing = true;
    $("playBtn").textContent = "⏸ 정지";
    playTimer = setInterval(() => {
      dayIdx = (dayIdx + 1) % nT;
      $("dateSlider").value = dayIdx;
      renderAll();
    }, 65);
  });

  // Boot
  (async () => {
    try {
      sstI16 = await decodePayload();
      $("dateSlider").max = nT - 1;
      selectedOcean = findNearestOcean(35.125, 129.125); // Busan default
      computeGlobalHottest();
      recomputeForThreshold(28.0);
      dayIdx = peakIdx; // Start on peak day for instant visual insight
      $("dateSlider").value = dayIdx;
      renderAll();
      $("loadingOverlay").style.display = "none";
    } catch (err) {
      $("loadingErr").textContent = err.message || String(err);
    }
  })();
})();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone lossless HTML SST dashboard.")
    parser.add_argument("--input", default=r"C:\ocean-ai\work\labs\sst.day.mean.2024.nc")
    parser.add_argument("--output", default=r"C:\ocean-ai\work\creations\heatwave-2024\index.html")
    parser.add_argument("--lat-min", type=float, default=28.0)
    parser.add_argument("--lat-max", type=float, default=45.0)
    parser.add_argument("--lon-min", type=float, default=118.0)
    parser.add_argument("--lon-max", type=float, default=142.0)
    args = parser.parse_args()

    with nc.Dataset(args.input) as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        time_var = ds.variables["time"]
        raw_dates = nc.num2date(time_var[:], time_var.units)
        dates = [datetime(d.year, d.month, d.day).strftime("%Y-%m-%d") for d in raw_dates]
        year_label = dates[0][:4]

        dlat = float(np.median(np.abs(np.diff(lat))))
        dlon = float(np.median(np.abs(np.diff(lon))))

        li = np.where((lat >= args.lat_min) & (lat <= args.lat_max))[0]
        oi = np.where((lon >= args.lon_min) & (lon <= args.lon_max))[0]
        lat_sub = lat[li]
        lon_sub = lon[oi]

        sst_ma = ds.variables["sst"][:, li, :][:, :, oi]
        mask_arr = np.ma.getmaskarray(sst_ma)
        ocean_mask = ~mask_arr.all(axis=0)
        sst_clean = np.ma.filled(sst_ma, 0.0).astype(np.float32)
        sst_i16 = np.where(mask_arr, -32768, np.rint(sst_clean * 100.0)).astype("<i2")

    ocean_rows, ocean_cols = np.where(ocean_mask)
    ocean_vals = sst_i16[:, ocean_rows, ocean_cols]  # (nT, nOcean)
    compressed = zlib.compress(ocean_vals.tobytes(), level=9)
    payload_b64 = base64.b64encode(compressed).decode("ascii")

    row_areas = cell_areas_km2(lat_sub, dlat, dlon)
    ocean_rc = []
    for r, c in zip(ocean_rows.tolist(), ocean_cols.tolist()):
        ocean_rc.extend([int(r), int(c)])

    meta = {
        "year": year_label,
        "dates": dates,
        "lat": [round(float(x), 4) for x in lat_sub],
        "lon": [round(float(x), 4) for x in lon_sub],
        "row_areas_km2": [round(float(x), 4) for x in row_areas],
        "ocean_count": int(len(ocean_rows)),
        "ocean_rc": ocean_rc,
        "sub_regions": SUB_REGIONS,
    }

    html = (
        HTML_TEMPLATE
        .replace("__YEAR__", year_label)
        .replace("__LAT_MIN__", f"{args.lat_min:g}")
        .replace("__LAT_MAX__", f"{args.lat_max:g}")
        .replace("__LON_MIN__", f"{args.lon_min:g}")
        .replace("__LON_MAX__", f"{args.lon_max:g}")
        .replace("__META_JSON__", json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
        .replace("__PAYLOAD_B64__", payload_b64)
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")

    print("=== DONE ===")
    print(f"Output HTML : {out_path}")
    print(f"File size   : {out_path.stat().st_size / (1024*1024):.2f} MB")
    print(f"Grid        : {len(dates)} days x {len(lat_sub)} lat x {len(lon_sub)} lon ({len(ocean_rows)} ocean cells)")


if __name__ == "__main__":
    main()
