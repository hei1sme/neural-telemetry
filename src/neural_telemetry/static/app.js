import { fmtStep, fmtValue, healthChecks, reading } from "./health.js";
import { formatShape, layerActivation, layerGradient, namedMetrics, readModel } from "./model.js";
import { REGIMES, detectRegime, drawTrainingLoop, metricLike, rankMetrics } from "./regime.js";

(() => {
  "use strict";

  const els = {
    runName: document.getElementById("run-name"),
    sourceBadge: document.getElementById("source-badge"),
    proxyBadge: document.getElementById("proxy-badge"),
    regimeBadge: document.getElementById("regime-badge"),
    heiSelect: document.getElementById("hei-run-select"),
    connPill: document.getElementById("conn-pill"),
    connText: document.getElementById("conn-text"),
    topEpoch: document.getElementById("top-epoch"),
    topStep: document.getElementById("top-step"),
    topElapsed: document.getElementById("top-elapsed"),
    topRate: document.getElementById("top-rate"),
    btnPause: document.getElementById("btn-pause"),
    btnStep: document.getElementById("btn-step"),
    btnReset: document.getElementById("btn-reset"),
    btnSettings: document.getElementById("btn-settings"),
    btnTheme: document.getElementById("btn-theme"),
    setTheme: document.getElementById("set-theme"),
    setHistory: document.getElementById("set-history"),
    settingsDialog: document.getElementById("settings-dialog"),
    // Left panel
    specTopology: document.getElementById("spec-topology"),
    specParams: document.getElementById("spec-params"),
    specAct: document.getElementById("spec-act"),
    specOpt: document.getElementById("spec-opt"),
    specDataset: document.getElementById("spec-dataset"),
    specBatch: document.getElementById("spec-batch"),
    specLr: document.getElementById("spec-lr"),
    specDevice: document.getElementById("spec-device"),
    specBuffer: document.getElementById("spec-buffer"),
    layerList: document.getElementById("layer-list"),
    layerCount: document.getElementById("layer-count"),
    layerDetail: document.getElementById("layer-detail"),
    layerShape: document.getElementById("layer-shape"),
    layerInputs: document.getElementById("layer-inputs"),
    layerActivation: document.getElementById("layer-activation"),
    layerGrad: document.getElementById("layer-grad"),
    layerWeight: document.getElementById("layer-weight"),
    layerInactive: document.getElementById("layer-inactive"),
    layerSaturation: document.getElementById("layer-saturation"),
    inspectorStep: document.getElementById("inspector-step"),
    topologyStep: document.getElementById("topology-step"),
    diagnosticStep: document.getElementById("diagnostic-step"),
    btnFocus: document.getElementById("btn-focus"),
    inputProbeList: document.getElementById("input-probe-list"),
    benchControls: document.getElementById("bench-controls"),
    benchModeTag: document.getElementById("bench-mode-tag"),
    datasetButtons: document.getElementById("dataset-buttons"),
    ctrlLr: document.getElementById("ctrl-lr"),
    ctrlLrVal: document.getElementById("ctrl-lr-val"),
    ctrlSpeed: document.getElementById("ctrl-speed"),
    ctrlSpeedVal: document.getElementById("ctrl-speed-val"),
    // Center
    stagePanel: document.getElementById("stage-panel"),
    netCanvas: document.getElementById("network-canvas"),
    topologyChip: document.getElementById("topology-chip"),
    hoverReadout: document.getElementById("hover-readout"),
    inspectLayer: document.getElementById("inspect-layer"),
    inspectUnit: document.getElementById("inspect-unit"),
    inspectSource: document.getElementById("inspect-source"),
    inspectValue: document.getElementById("inspect-value"),
    cameraChip: document.getElementById("camera-chip"),
    fpsReadout: document.getElementById("fps-readout"),
    scrubber: document.getElementById("history-scrubber"),
    scrubberReadout: document.getElementById("scrubber-readout"),
    btnLive: document.getElementById("btn-live"),
    eventLog: document.getElementById("event-log"),
    logCount: document.getElementById("log-count"),
    // Right panel
    kpiLoss: document.getElementById("kpi-loss"),
    kpiValLoss: document.getElementById("kpi-val-loss"),
    primaryLabel: document.getElementById("primary-metric-label"),
    runSummary: document.getElementById("run-summary"),
    kpiMetric: document.getElementById("kpi-metric"),
    kpiGrad: document.getElementById("kpi-grad"),
    kpiWnorm: document.getElementById("kpi-wnorm"),
    kpiRatio: document.getElementById("kpi-ratio"),
    convCanvas: document.getElementById("convergence-canvas"),
    runSeries: document.getElementById("run-series"),
    layerGradCanvas: document.getElementById("layer-grad-canvas"),
    layerActivationCanvas: document.getElementById("layer-activation-canvas"),
    chartLayer: document.getElementById("chart-layer"),
    chartLayerGrad: document.getElementById("chart-layer-grad"),
    chartLayerActivation: document.getElementById("chart-layer-activation"),
    plotSubtitle: document.getElementById("plot-subtitle"),
    plotCanvas: document.getElementById("plot-canvas"),
    spatialModule: document.getElementById("spatial-module"),
    histCanvas: document.getElementById("hist-canvas"),
    entropyReadout: document.getElementById("entropy-readout"),
    confusionReadout: document.getElementById("confusion-readout"),
    probsList: document.getElementById("probs-list"),
    // Settings
    setEdgeThresh: document.getElementById("set-edge-thresh"),
    setEdgeThreshVal: document.getElementById("set-edge-thresh-val"),
    setNodeVals: document.getElementById("set-node-vals"),
    setPulses: document.getElementById("set-pulses"),
    setGrid: document.getElementById("set-grid"),
    setAutopan: document.getElementById("set-autopan"),
    setColorblind: document.getElementById("set-colorblind"),
    btnAudio: document.getElementById("btn-audio"),
    audioInput: document.getElementById("audio-file-input"),
    audioEl: document.getElementById("ambient-audio"),
    // Redesign additions
    kpiCells: [...document.querySelectorAll(".kpi[data-kpi]")],
    healthSummary: document.getElementById("health-summary"),
    healthHeadline: document.getElementById("health-headline"),
    healthList: document.getElementById("health-list"),
    trendSmooth: document.getElementById("trend-smooth"),
    trendSmoothVal: document.getElementById("trend-smooth-val"),
    trendLog: document.getElementById("trend-log"),
    timelineCanvas: document.getElementById("timeline-canvas"),
    timelineSeries: document.getElementById("timeline-series"),
  };

  const prefersReducedMotion =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const MAX_BUFFER = 240;

  const settings = {
    edgeThreshold: 0.10,
    showNodeValues: true,
    showPulses: !prefersReducedMotion,
    showGrid: true,
    autoPan: false, // Static full-architecture precision view by default
    colorblind: false,
    chartSamples: MAX_BUFFER,
    smoothing: 0.6,
    logScale: false,
  };

  const state = {
    serverMode: "demo",
    paused: false,
    scrubbing: false,
    scrubIndex: -1,
    renderActive: true,
    chartView: null,
    chartHitPoints: new WeakMap(),
    focusLayer: true,
    layerId: null,
    layerOptionsKey: null,
    model: null,
    audioLoaded: false,
    audioPlaying: false,
    sessionStartMs: Date.now(),
    totalEvents: 0,
    buffer: [],
    layers: [4, 8, 8, 2],
    targetActivations: [
      [0.2, -0.3, 0.5, -0.1],
      [0.4, -0.5, 0.3, 0.6, -0.2, 0.1, -0.4, 0.2],
      [-0.2, 0.5, 0.4, -0.6, 0.3, -0.1, 0.5, -0.3],
      [0.5, -0.5],
    ],
    displayActivations: null,
    targetWeights: null,
    displayWeights: null,
    layerStats: null,
    weightHist: null,
    gradNorm: 0.3,
    mode: "classification",
    isProxy: false,
    regime: "generic",
    plot2d: null,
    pulses: [],
    cameraTime: 0,
    lastFrameTs: 0,
    fpsSmooth: 60,
    // Hover inspection
    pointer: { x: -1, y: -1, active: false },
    inspectedUnit: 0,
    graphSelectionRequested: false,
    currentEvent: null,
    hoverSample: null, // shared crosshair across trend charts
  };

  let rafId = null;

  const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");
  let theme = "system";
  try {
    const saved = localStorage.getItem("neural-telemetry-theme");
    if (["light", "dark", "system"].includes(saved)) theme = saved;
  } catch {
    // The visualizer also works with storage disabled.
  }
  // ?theme=light|dark|system overrides for this page load (useful for app windows).
  const urlTheme = new URLSearchParams(location.search).get("theme");
  if (["light", "dark", "system"].includes(urlTheme)) theme = urlTheme;

  let canvasPalette;

  function palette() {
    return canvasPalette;
  }

  function applyTheme() {
    const dark = theme === "dark" || (theme === "system" && systemTheme.matches);
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    els.setTheme.value = theme;
    els.btnTheme.textContent = dark ? "Light" : "Dark";
    els.btnTheme.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
    const css = getComputedStyle(document.body);
    const color = (name) => css.getPropertyValue(name).trim();
    const rgb = (name) => color(name).slice(1).match(/../g).map((value) => parseInt(value, 16));
    canvasPalette = {
      dark,
      bg: color("--canvas"),
      bgRgb: rgb("--canvas"),
      pos: rgb("--pos"),
      posBright: rgb("--pos-bright"),
      neg: rgb(settings.colorblind ? "--warn" : "--neg"),
      negBright: rgb(settings.colorblind ? "--warn" : "--neg-bright"),
      ok: color("--ok"),
      warn: color("--warn"),
      crit: color("--crit"),
      cyan: color("--cyan"),
      grid: color("--grid-line"),
      axis: color("--border"),
      textMuted: color("--text-muted"),
      textDim: color("--text-dim"),
      text: color("--text"),
      textRgb: rgb("--text"),
      panel: color("--panel"),
      selection: color("--selection"),
      mono: color("--font-mono"),
      sans: color("--font-sans"),
    };
    redrawCharts();
  }

  function redrawCharts() {
    drawConvergenceChart();
    drawTelemetryPlot();
    drawWeightHistogram();
    drawKpiSparks();
  }

  function setTheme(value) {
    theme = value;
    try {
      localStorage.setItem("neural-telemetry-theme", value);
    } catch {
      // Keep the selected theme for the current page.
    }
    applyTheme();
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function rgba(rgb, alpha) {
    return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(3)})`;
  }

  function fmt(val, digits = 4) {
    if (val === null || val === undefined || !Number.isFinite(val)) return "\u2014";
    if (Math.abs(val) > 0 && Math.abs(val) < 0.0001) return val.toExponential(1);
    return val.toFixed(digits);
  }

  function fmtElapsed(ms) {
    const sec = Math.max(0, Math.floor(ms / 1000));
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function ensureDisplayBuffers() {
    if (
      !state.displayActivations ||
      state.displayActivations.length !== state.targetActivations.length ||
      state.displayActivations.some((row, i) => row.length !== state.targetActivations[i].length)
    ) {
      state.displayActivations = state.targetActivations.map((row) => row.slice());
    }
    if (state.targetWeights) {
      if (
        !state.displayWeights ||
        state.displayWeights.length !== state.targetWeights.length ||
        state.displayWeights.some((row, i) => row.length !== state.targetWeights[i].length)
      ) {
        state.displayWeights = state.targetWeights.map((row) => row.slice());
      }
    }
  }

  function spawnPulses(gradNorm) {
    if (!settings.showPulses || prefersReducedMotion) return;
    const layerCount = state.layers.length;
    if (layerCount < 2) return;
    const maxPulses = 42;
    const fwdCount = 3;
    const bwdCount = clamp(Math.round(1 + gradNorm * 2.2), 1, 4);

    for (let i = 0; i < fwdCount && state.pulses.length < maxPulses; i++) {
      const l = Math.floor(Math.random() * (layerCount - 1));
      state.pulses.push({
        dir: 1,
        layer: l,
        fromIdx: Math.floor(Math.random() * state.layers[l]),
        toIdx: Math.floor(Math.random() * state.layers[l + 1]),
        t: 0,
        speed: 0.95 + Math.random() * 0.45,
        intensity: 0.78,
      });
    }
    for (let i = 0; i < bwdCount && state.pulses.length < maxPulses; i++) {
      const l = Math.floor(Math.random() * (layerCount - 1));
      state.pulses.push({
        dir: -1,
        layer: l,
        fromIdx: Math.floor(Math.random() * state.layers[l]),
        toIdx: Math.floor(Math.random() * state.layers[l + 1]),
        t: 1,
        speed: 0.85 + Math.random() * 0.45,
        intensity: clamp(0.45 + gradNorm * 0.5, 0.4, 1.0),
      });
    }
  }


  function updateInputProbe(features) {
    if (!features.length) {
      els.inputProbeList.textContent = "Input data unavailable";
      return;
    }
    const existing = els.inputProbeList.querySelectorAll(".probe-row");
    if (existing.length !== features.length) {
      els.inputProbeList.textContent = "";
      features.forEach((f) => {
        const row = document.createElement("div");
        row.className = "probe-row";
        const name = document.createElement("span");
        name.className = "probe-name mono";
        name.textContent = String(f.name || "x");
        const track = document.createElement("div");
        track.className = "probe-track";
        const zero = document.createElement("div");
        zero.className = "probe-zero";
        const bar = document.createElement("div");
        bar.className = "probe-bar";
        track.append(zero, bar);
        const val = document.createElement("span");
        val.className = "probe-val mono";
        row.append(name, track, val);
        els.inputProbeList.appendChild(row);
      });
    }
    const rows = els.inputProbeList.querySelectorAll(".probe-row");
    features.forEach((f, idx) => {
      const row = rows[idx];
      if (!row) return;
      const raw = f.value;
      const v = Number.isFinite(raw) ? clamp(raw, -1, 1) : 0;
      row.querySelector(".probe-name").textContent = String(f.name || `x${idx + 1}`);
      const bar = row.querySelector(".probe-bar");
      const valEl = row.querySelector(".probe-val");
      if (bar) {
        const pct = Math.abs(v) * 50;
        bar.className = `probe-bar ${v >= 0 ? "probe-bar-pos" : "probe-bar-neg"}`;
        bar.style.left = v >= 0 ? "50%" : `${(50 - pct).toFixed(1)}%`;
        bar.style.width = `${pct.toFixed(1)}%`;
      }
      if (valEl) valEl.textContent = Number.isFinite(raw) ? (raw >= 0 ? "+" : "") + raw.toFixed(2) : "—";
    });
  }

  function updateProbsUI(probs) {
    if (!probs.length) {
      els.probsList.textContent = "Probabilities unavailable";
      return;
    }
    const existing = els.probsList.querySelectorAll(".prob-row");
    if (existing.length !== probs.length) {
      els.probsList.textContent = "";
      probs.forEach((item, idx) => {
        const row = document.createElement("div");
        row.className = "prob-row";
        const label = document.createElement("span");
        label.className = "prob-label";
        label.textContent = String(item.label ?? `C${idx}`);
        const track = document.createElement("div");
        track.className = "prob-track";
        const fill = document.createElement("div");
        fill.className = `prob-fill ${idx % 2 === 0 ? "prob-fill-pos" : "prob-fill-neg"}`;
        track.appendChild(fill);
        const pct = document.createElement("span");
        pct.className = "prob-pct mono";
        row.append(label, track, pct);
        els.probsList.appendChild(row);
      });
    }
    const rows = els.probsList.querySelectorAll(".prob-row");
    probs.forEach((item, idx) => {
      const row = rows[idx];
      if (!row) return;
      const v = clamp(Number(item.value) || 0, 0, 1);
      row.querySelector(".prob-label").textContent = String(item.label ?? `C${idx}`);
      const fill = row.querySelector(".prob-fill");
      const pct = row.querySelector(".prob-pct");
      if (fill) fill.style.width = `${(v * 100).toFixed(1)}%`;
      if (pct) pct.textContent = `${(v * 100).toFixed(1)}%`;
    });
  }

  function appendDiagnosticLog(ev) {
    const line = document.createElement("div");
    line.className = "log-line";
    const stepStr = String(ev.step ?? 0).padStart(4, "0");
    const accPart = Number.isFinite(ev.metric)
      ? ` ${(ev.metric_name || "metric").toLowerCase().replace(/\s+/g, "_").slice(0, 12)}=${
          (ev.metric_name || "").toLowerCase().includes("acc") && ev.metric <= 1.001
            ? `${(ev.metric * 100).toFixed(1)}%`
            : fmt(ev.metric, 3)
        }`
      : "";
    const valPart = Number.isFinite(ev.val_loss) ? ` val=${fmt(ev.val_loss, 4)}` : "";
    const gradPart = Number.isFinite(ev.grad_norm) ? ` |g|=${fmt(ev.grad_norm, 3)}` : "";
    const ratioPart = Number.isFinite(ev.update_ratio) ? ` dW/W=${ev.update_ratio.toExponential(1)}` : "";

    const stepSpan = document.createElement("span");
    stepSpan.className = "log-step";
    stepSpan.textContent = `step ${stepStr}  `;
    const lossPart = ev.loss === null ? "loss=non-finite" : Number.isFinite(ev.loss) ? "loss=" + fmt(ev.loss, 4) : "";
    const extras = namedMetrics(ev).slice(0, 4).map(([name, value]) => name + "=" + fmtValue(value));
    line.append(stepSpan, document.createTextNode([lossPart + valPart + accPart + gradPart + ratioPart, ...extras]
      .filter(Boolean).join(" · ")));

    els.eventLog.appendChild(line);
    while (els.eventLog.children.length > 3) {
      els.eventLog.removeChild(els.eventLog.firstChild);
    }
    els.logCount.textContent = `${state.totalEvents.toLocaleString()} events`;
  }

  // ── KPI sparklines: trend beside the number (Tufte) ──
  const KPI_GETTERS = {
    loss: (s) => s.loss,
    val_loss: (s) => s.val_loss,
    grad_norm: (s) => s.grad_norm,
  };
  // Direction in which a change counts as improvement; null = no judgement.
  const KPI_BETTER = { loss: -1, val_loss: -1, metric: null, grad_norm: null };
  const SPARK_WINDOW = 80;
  const DELTA_LAG = 20;

  function samplesUpToCurrent() {
    const index = state.buffer.indexOf(state.currentEvent);
    return index < 0 ? state.buffer : state.buffer.slice(0, index + 1);
  }

  function kpiGetter(key) {
    if (key.startsWith("custom:")) {
      const name = key.slice(7);
      return (s) => s.metrics?.[name];
    }
    if (key !== "metric") return KPI_GETTERS[key];
    const ev = state.currentEvent;
    if (Number.isFinite(ev?.metric)) {
      const name = ev.metric_name || "Metric";
      return (s) => (s.metric_name || "Metric") === name ? s.metric : undefined;
    }
    const first = ev ? namedMetrics(ev)[0]?.[0] : undefined;
    return first ? (s) => s.metrics?.[first] : () => undefined;
  }

  function drawKpiSparks() {
    if (!canvasPalette) return;
    const history = samplesUpToCurrent().slice(-SPARK_WINDOW);
    for (const cell of els.runSummary.querySelectorAll(".kpi[data-kpi]:not([hidden])")) {
      const key = cell.dataset.kpi;
      const get = kpiGetter(key);
      const values = history.map((s) => reading(get(s)));
      const canvas = cell.querySelector(".kpi-spark");
      const deltaEl = cell.querySelector("[data-delta]");
      drawSpark(canvas, values);
      const finite = values.filter(Number.isFinite);
      const now = finite.at(-1);
      const then = finite.at(-1 - DELTA_LAG) ?? finite[0];
      if (finite.length < 3 || !Number.isFinite(then) || then === 0) {
        deltaEl.textContent = "";
        deltaEl.removeAttribute("data-trend");
        deltaEl.title = "";
        continue;
      }
      const change = (now - then) / Math.abs(then);
      const lag = Math.min(DELTA_LAG, finite.length - 1);
      deltaEl.textContent = `${change >= 0 ? "+" : "−"}${Math.abs(change * 100).toFixed(1)}%`;
      deltaEl.title = `Change over the last ${lag} samples`;
      const better = KPI_BETTER[key];
      if (better && Math.abs(change) > 0.005) {
        deltaEl.dataset.trend = Math.sign(change) === better ? "better" : "worse";
      } else deltaEl.removeAttribute("data-trend");
    }
  }

  function drawSpark(canvas, values) {
    const { ctx, width, height, dpr } = resizeCanvas(canvas);
    if (!ctx) return;
    const p = palette();
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);
    const finite = values.filter(Number.isFinite);
    if (finite.length < 2) {
      ctx.restore();
      return;
    }
    let min = Math.min(...finite);
    let max = Math.max(...finite);
    if (min === max) { min -= 1; max += 1; }
    const pad = 2.5;
    const x = (i) => pad + (width - pad * 2) * (values.length === 1 ? 0.5 : i / (values.length - 1));
    const y = (v) => pad + (height - pad * 2) * (max - v) / (max - min);
    ctx.lineWidth = 1.25;
    ctx.lineJoin = "round";
    ctx.strokeStyle = p.textMuted;
    ctx.beginPath();
    let open = false;
    values.forEach((v, i) => {
      if (!Number.isFinite(v)) { open = false; return; }
      if (open) ctx.lineTo(x(i), y(v));
      else ctx.moveTo(x(i), y(v));
      open = true;
    });
    ctx.stroke();
    const last = values.length - 1 - [...values].reverse().findIndex(Number.isFinite);
    ctx.fillStyle = p.text;
    ctx.beginPath();
    ctx.arc(x(last), y(values[last]), 2.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // ── Run health: rules live in health.js so they can be tested and measured ──
  function assessHealth() {
    renderHealth(healthChecks(samplesUpToCurrent(), state.model));
  }

  function renderHealth(checks) {
    if (!checks.length) {
      els.healthList.replaceChildren(Object.assign(document.createElement("li"), {
        className: "empty-note", textContent: state.currentEvent ? "No checkable fields reported" : "Checks run once samples arrive",
      }));
      els.healthSummary.dataset.state = "idle";
      els.healthHeadline.textContent = state.currentEvent ? "No checks" : "Awaiting samples";
      return;
    }
    const rows = checks.map(([level, name, value, note]) => {
      const li = document.createElement("li");
      li.className = "health-row";
      li.dataset.state = level;
      const label = document.createElement("span");
      label.className = "health-name";
      label.textContent = name;
      const detail = document.createElement("span");
      detail.className = "health-note";
      detail.textContent = note;
      label.append(detail);
      const v = document.createElement("span");
      v.className = "health-value mono";
      v.textContent = value;
      li.append(label, v);
      return li;
    });
    els.healthList.replaceChildren(...rows);
    const crit = checks.filter(([level]) => level === "crit");
    const warn = checks.filter(([level]) => level === "warn");
    const level = crit.length ? "crit" : warn.length ? "warn" : "ok";
    els.healthSummary.dataset.state = level;
    const flagged = crit[0] || warn[0];
    els.healthHeadline.textContent = flagged
      ? `${flagged[1]}: ${flagged[2]}${crit.length + warn.length > 1 ? ` +${crit.length + warn.length - 1}` : ""}`
      : "Nominal";
  }

  function updateRunSummary(ev) {
    const named = rankMetrics(namedMetrics(ev), detectRegime(ev));
    const useLegacyMetric = Number.isFinite(ev.metric);
    const firstMetric = useLegacyMetric ? [ev.metric_name || "Metric", ev.metric] : named.shift();
    const values = [
      [els.kpiLoss, ev.loss],
      [els.kpiValLoss, ev.val_loss],
      [els.kpiMetric, firstMetric?.[1]],
      [els.kpiGrad, ev.grad_norm],
    ];
    els.primaryLabel.textContent = firstMetric?.[0] ?? "Metric";
    for (const [element, value] of values) {
      // null is a recorded NaN or infinity: keep the cell, since that is the news.
      element.textContent = value === null ? "NaN / ∞" : fmtValue(value);
      element.parentElement.hidden = value !== null && !Number.isFinite(value);
    }
    if (useLegacyMetric && /\bacc(?:uracy)?\b/i.test(firstMetric[0]) && ev.metric >= 0 && ev.metric <= 1) {
      els.kpiMetric.textContent = (ev.metric * 100).toFixed(1) + "%";
    }
    const emptySlots = values.filter(([, value]) => value !== null && !Number.isFinite(value)).length;
    const extra = named.slice(0, emptySlots);
    for (const node of els.runSummary.querySelectorAll("[data-named-metric]")) node.remove();
    for (const [label, value] of extra) {
      const group = document.createElement("div");
      group.className = "kpi";
      group.dataset.namedMetric = "";
      group.dataset.kpi = "custom:" + label;
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = label;
      dt.title = label;
      dd.className = "mono";
      dd.textContent = fmtValue(value);
      const delta = document.createElement("span");
      delta.className = "kpi-delta mono";
      delta.dataset.delta = "";
      const spark = document.createElement("canvas");
      spark.className = "kpi-spark";
      spark.setAttribute("aria-hidden", "true");
      group.append(dt, dd, delta, spark);
      els.runSummary.append(group);
    }
    els.runSummary.hidden = emptySlots === values.length && !extra.length;
  }

  function displayEvent(ev) {
    if (!ev || typeof ev !== "object") return;

    if (ev.run_name) els.runName.textContent = String(ev.run_name);

    const step = Number.isFinite(ev.step) ? ev.step : 0;
    els.topEpoch.textContent = Number.isFinite(ev.epoch) ? String(ev.epoch) : "—";
    els.topStep.textContent = String(step);
    els.topElapsed.textContent = fmtElapsed(Date.now() - state.sessionStartMs);

    updateRunSummary(ev);
    state.gradNorm = Number.isFinite(ev.grad_norm) ? ev.grad_norm : 0;
    els.kpiWnorm.textContent = Number.isFinite(ev.weight_norm) ? fmt(ev.weight_norm, 3) : "\u2014";
    els.kpiRatio.textContent = Number.isFinite(ev.update_ratio) ? ev.update_ratio.toExponential(1) : "\u2014";

    // Left panel system specs
    const meta = ev.meta || {};
    els.specParams.textContent = meta.params ?? "—";
    els.specAct.textContent = meta.activation ?? "—";
    els.specOpt.textContent = meta.optimizer ?? "—";
    els.specDataset.textContent = meta.dataset ?? "—";
    els.specBatch.textContent = meta.batch_size ?? "—";
    els.specLr.textContent = Number.isFinite(ev.lr) ? ev.lr.toPrecision(4) : "—";
    els.specDevice.textContent = typeof meta.device === "string" ? meta.device : "";
    els.specDevice.parentElement.hidden = !els.specDevice.textContent;
    if (meta.dataset) highlightDatasetButton(String(meta.dataset));

    state.model = readModel(ev);
    state.mode = String(ev.mode || "generic");
    state.currentEvent = ev;
    state.isProxy = state.model.type === "summary";
    state.regime = detectRegime(ev);
    els.regimeBadge.textContent = REGIMES[state.regime].short;
    els.regimeBadge.title = REGIMES[state.regime].label
      + (ev.task || ev.meta?.task ? " (reported task)" : " (inferred from metric names)");
    state.layerStats = state.model.nodes.map((layer) => layer.stats);
    if (state.model.type === "dense") {
      const widths = state.model.nodes.map((layer) => layer.width);
      state.layers = widths.map((n) => Math.min(n, 24));
      state.targetActivations = state.model.nodes.map((layer, l) =>
        Array.from({ length: state.layers[l] }, (_, i) => clamp(layer.activations[i] || 0, -1, 1)));
      state.targetWeights = Array.isArray(ev.weights_summary)
        ? state.layers.slice(1).map((out, l) => {
          const weights = ev.weights_summary[l];
          const input = state.layers[l];
          return Array.from({ length: input * out }, (_, i) => {
            const value = weights?.[Math.floor(i / input) * widths[l] + (i % input)];
            return Number.isFinite(value) ? value : 0;
          });
        }) : null;
      els.specTopology.textContent = widths.join(" → ");
      els.topologyChip.textContent = widths.some((width) => width > 24)
        ? "Dense · up to 24 units per layer" : widths.join(" → ");
    } else if (state.isProxy) {
      // No architecture reported: show the regime's training loop, never a made-up network.
      els.specTopology.textContent = "Unreported";
      els.topologyChip.textContent = `${REGIMES[state.regime].label} loop · internals not reported`;
    } else {
      els.specTopology.textContent = state.model.type === "graph" ? "Operator graph" : "Layer inventory";
      els.topologyChip.textContent = state.model.type === "graph"
        ? state.model.nodes.length + " operators · " + state.model.edges.length + " links"
        : "Layer inventory · no reported links";
    }
    els.proxyBadge.classList.toggle("hidden", !state.isProxy);
    els.stagePanel.dataset.view = state.isProxy ? "loop" : state.model.type;
    if (state.model.type === "dense") {
      ensureDisplayBuffers();
      state.operatorView = null;
      if (state.paused || state.scrubbing) {
        state.displayActivations = state.targetActivations.map((row) => row.slice());
        state.displayWeights = state.targetWeights?.map((row) => row.slice()) ?? null;
        state.pulses = [];
      }
    }

    const features = Array.isArray(ev.input_features) ? ev.input_features : [];
    const inputActivations = state.model.type === "dense" ? state.model.nodes[0].activations : [];
    updateInputProbe(features.length ? features : inputActivations.slice(0, 24).map((value, i) => ({
      name: "x" + (i + 1), value,
    })));
    const stepLabel = "Step " + step.toLocaleString();
    els.scrubber.setAttribute("aria-valuetext", stepLabel);
    els.inspectorStep.textContent = stepLabel;
    els.topologyStep.textContent = stepLabel;
    els.diagnosticStep.textContent = stepLabel;
    updateInspection();
    els.entropyReadout.textContent = Number.isFinite(ev.entropy)
      ? `Entropy ${ev.entropy.toFixed(3)} nat` : "Entropy —";
    els.confusionReadout.textContent = "Confusion —";
    if (ev.confusion && typeof ev.confusion === "object") {
      const { tp, fp, tn, fn } = ev.confusion;
      els.confusionReadout.textContent = `TP ${tp ?? "—"} · FP ${fp ?? "—"} · FN ${fn ?? "—"} · TN ${tn ?? "—"}`;
    }
    updateProbsUI(Array.isArray(ev.probs) ? ev.probs : []);
    state.plot2d = ev.plot_2d && typeof ev.plot_2d === "object" ? ev.plot_2d : null;
    els.spatialModule.hidden = !state.plot2d;

    redrawCharts();
    assessHealth();
  }

  function summarizeWeights(rows) {
    if (!Array.isArray(rows)) return null;
    const bins = Array(16).fill(0);
    let count = 0;
    for (const row of rows) {
      if (!Array.isArray(row)) continue;
      for (const value of row) {
        if (!Number.isFinite(value)) continue;
        bins[clamp(Math.floor((value + 2) * 4), 0, 15)] += 1;
        count += 1;
      }
    }
    return count ? bins : null;
  }

  function updateInspection() {
    const model = state.model;
    const nodes = model?.nodes || [];
    if (state.layerId === null && nodes.length) {
      state.layerId = (nodes.find((node) => !/^input$/i.test(node.kind)) || nodes[0]).id;
    }
    const selected = model?.byId.get(state.layerId);
    const missing = state.layerId !== null && !selected;
    const key = JSON.stringify([missing, nodes.map(({ id, label, kind }) => [id, label, kind])]);
    if (state.layerOptionsKey !== key) {
      state.layerOptionsKey = key;
      const options = nodes.map((node) => new Option(node.label, node.id));
      if (missing || !nodes.length) {
        const empty = new Option(missing ? "Selected layer unavailable" : "No reported layers", "");
        empty.disabled = true;
        options.unshift(empty);
      }
      els.inspectLayer.replaceChildren(...options);
      const entries = document.createDocumentFragment();
      for (const layer of nodes) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "layer-entry";
        button.dataset.layer = layer.id;
        const label = document.createElement("span");
        label.textContent = layer.label;
        const kind = document.createElement("small");
        kind.textContent = layer.kind;
        button.append(label, kind);
        entries.append(button);
      }
      els.layerList.replaceChildren(entries);
    }
    els.inspectLayer.disabled = !nodes.length;
    els.inspectLayer.value = selected?.id ?? "";
    for (const button of els.layerList.children) {
      button.setAttribute("aria-pressed", String(button.dataset.layer === selected?.id));
    }
    els.layerCount.textContent = nodes.length ? nodes.length + " reported" : "None reported";
    els.layerDetail.hidden = !selected;
    els.btnFocus.disabled = !selected;
    els.chartLayer.textContent = selected?.label ?? (missing ? "Unavailable at this step" : "No layer telemetry");
    const stats = selected?.stats;
    const inputLabels = model?.type === "dense" && selected?.index > 0
      ? [nodes[selected.index - 1].label]
      : (model?.edges || []).filter((edge) => edge.target === selected?.id)
          .map((edge) => model.byId.get(edge.source).label);
    els.layerInputs.textContent = inputLabels.join(", ") || "—";
    els.layerShape.textContent = formatShape(selected?.shape);
    els.layerActivation.textContent = fmt(layerActivation(selected), 3);
    els.layerGrad.textContent = fmt(layerGradient(selected), 4);
    els.layerWeight.textContent = fmt(stats?.weight_norm, 3);
    els.layerInactive.textContent = Number.isFinite(stats?.dead_frac)
      ? (stats.dead_frac * 100).toFixed(1) + "%" : "—";
    els.layerSaturation.textContent = Number.isFinite(stats?.sat_frac)
      ? (stats.sat_frac * 100).toFixed(1) + "%" : "—";
    els.chartLayerGrad.textContent = els.layerGrad.textContent;
    els.chartLayerActivation.textContent = els.layerActivation.textContent;
    const unitCount = Math.min(24, selected?.activations?.length || 0);
    if (els.inspectUnit.options.length !== unitCount) {
      els.inspectUnit.replaceChildren(...Array.from({ length: unitCount }, (_, i) =>
        new Option("Unit " + (i + 1), i)));
    }
    state.inspectedUnit = Math.min(state.inspectedUnit, Math.max(0, unitCount - 1));
    els.inspectUnit.hidden = !unitCount;
    els.inspectUnit.value = state.inspectedUnit;
    els.inspectValue.textContent = fmt(unitCount ? selected.activations[state.inspectedUnit] : layerActivation(selected), 3);
    els.inspectValue.hidden = !selected;
    els.inspectSource.textContent = !state.currentEvent ? "Awaiting telemetry" : !selected
      ? "No measured layer selected" : unitCount ? "Reported unit activation" : "Reported mean activation";
    const event = state.currentEvent;
    const layerHist = stats?.weight_hist;
    const incomingWeights = selected?.index > 0 ? event?.weights_summary?.[selected.index - 1] : null;
    const selectedHist = (Array.isArray(layerHist) && layerHist.length ? layerHist : null)
      || summarizeWeights(incomingWeights ? [incomingWeights] : null);
    state.weightHist = selectedHist || (Array.isArray(event?.weight_hist) && event.weight_hist.length
      ? event.weight_hist : summarizeWeights(event?.weights_summary));
    document.getElementById("weight-scope").textContent = selectedHist ? "Layer" : "Run";
  }

  function selectLayer(id, unit = 0) {
    if (!state.model?.byId.has(id)) return;
    state.layerId = id;
    state.inspectedUnit = unit;
    updateInspection();
    drawConvergenceChart();
    drawWeightHistogram();
  }

  function acceptGraphSelection(hit) {
    if (!state.graphSelectionRequested) return;
    state.graphSelectionRequested = false;
    if (hit?.kind === "operator") selectLayer(hit.id);
    if (hit?.kind === "node" || hit?.kind === "layer") {
      selectLayer(state.model?.nodes[hit.l]?.id, hit.i);
    }
  }

  function showHistorySample(index) {
    const event = state.buffer[index];
    if (!event) return;
    state.scrubbing = true;
    state.scrubIndex = index;
    els.scrubber.value = String(index);
    els.scrubberReadout.textContent = "Step " + event.step;
    displayEvent(event);
    updateControlsUI();
  }

  function ingestEvent(ev) {
    if (!Number.isFinite(ev?.step)) return;
    state.totalEvents += 1;

    // Steps going back mean a new run: a demo cycle, or a script writing to the same file again.
    if (state.buffer.length && ev.step < state.buffer.at(-1).step) {
      state.buffer = [];
      state.scrubbing = false;
    }
    state.buffer.push(ev);
    if (state.buffer.length > MAX_BUFFER) {
      state.buffer.shift();
      if (state.scrubbing) {
        state.scrubIndex = Math.max(0, state.scrubIndex - 1);
        els.scrubber.value = String(state.scrubIndex);
        if (state.buffer[state.scrubIndex] !== state.currentEvent) showHistorySample(state.scrubIndex);
      }
    }
    const times = state.buffer.slice(-24).map((sample) => sample.ts);
    const duration = times.at(-1) - times[0];
    els.topRate.textContent = duration > 0 && times.every(Number.isFinite)
      ? `${((times.length - 1) / duration).toFixed(1)} Hz` : "—";

    els.specBuffer.textContent = `${state.buffer.length} / ${MAX_BUFFER}`;
    els.scrubber.max = String(Math.max(0, state.buffer.length - 1));
    if (!state.scrubbing) {
      if (!state.paused || state.serverMode === "demo") {
        els.scrubber.value = String(state.buffer.length - 1);
        els.scrubberReadout.textContent = state.paused ? "Step " + ev.step : "Live";
        displayEvent(ev);
        if (state.model.type === "dense") spawnPulses(state.gradNorm);
      } else {
        els.scrubber.value = String(Math.max(0, state.buffer.indexOf(state.currentEvent)));
      }
    } else {
      drawConvergenceChart();
    }
    appendDiagnosticLog(ev);
  }

  function resizeCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { ctx: canvas.getContext("2d"), width: rect.width, height: rect.height, dpr };
  }

  function trendOptions(samples, p) {
    const loss = [["Train", p.pos, (s) => s.loss], ["Validation", p.textRgb, (s) => s.val_loss]];
    const options = [
      ["loss", "Loss", loss],
      ["grad", "Gradient norm", [["Gradient norm", p.textRgb, (s) => s.grad_norm]]],
      ["lr", "Learning rate", [["Learning rate", p.textRgb, (s) => s.lr]]],
    ];
    const legacyNames = new Set(samples.filter((s) => Number.isFinite(s.metric))
      .map((s) => s.metric_name || "Reported metric"));
    for (const name of legacyNames) {
      options.push(["metric:" + name, name, [[name, p.textRgb, (s) =>
        (s.metric_name || "Reported metric") === name ? s.metric : undefined]]]);
    }
    const names = new Set(samples.flatMap((s) => namedMetrics(s).map(([name]) => name)));
    for (const name of names) {
      options.push(["custom:" + name, name, [[name, p.textRgb, (s) => Object.hasOwn(s.metrics ?? {}, name)
        ? s.metrics[name] : undefined]]]);
    }
    return options.filter(([, , series]) =>
      series.some(([, , get]) => samples.some((s) => Number.isFinite(get(s)))));
  }

  function chartWindow() {
    const history = state.buffer;
    const selectedIndex = history.indexOf(state.currentEvent);
    const end = selectedIndex < 0 || selectedIndex === history.length - 1
      ? history.length : Math.min(history.length, selectedIndex + 1 + Math.floor(settings.chartSamples / 3));
    return history.slice(Math.max(0, end - settings.chartSamples), end);
  }

  function drawConvergenceChart() {
    const p = palette();
    if (!p) return;
    const samples = chartWindow();
    const available = trendOptions(samples, p);
    const selection = available.find(([key]) => key === state.chartView) || available[0];
    const choices = available.map(([key, label]) => [key, label]);
    if (JSON.stringify(choices) !== els.runSeries.dataset.options) {
      els.runSeries.replaceChildren(...choices.map(([key, label]) => new Option(label, key)));
      els.runSeries.dataset.options = JSON.stringify(choices);
    }
    els.runSeries.disabled = !available.length;
    if (!available.length && !els.runSeries.options.length) els.runSeries.add(new Option("No samples", ""));
    els.runSeries.value = selection?.[0] ?? "";
    drawTrend(els.convCanvas, samples, selection?.[2] || [], "Awaiting run metrics",
      { legend: true, smooth: settings.smoothing, log: settings.logScale, ticks: 4 });
    const getLayer = (sample) => readModel(sample)?.byId.get(state.layerId);
    drawTrend(els.layerGradCanvas, samples, [["Gradient norm", p.textRgb, (s) => layerGradient(getLayer(s))]],
      "No layer gradient samples", { ticks: 2 });
    drawTrend(els.layerActivationCanvas, samples, [["Mean activation", p.pos, (s) => layerActivation(getLayer(s))]],
      "No layer activation samples", { ticks: 2, zero: true });
    drawTimeline();
  }

  // 1-2-5 tick steps, as in most scientific plotting libraries.
  function niceStep(range, count) {
    const raw = range / Math.max(1, count);
    const mag = 10 ** Math.floor(Math.log10(raw));
    const norm = raw / mag;
    return (norm > 5 ? 10 : norm > 2 ? 5 : norm > 1 ? 2 : 1) * mag;
  }

  function niceTicks(min, max, count) {
    if (!(max > min)) return { ticks: [min], step: 1 };
    const step = niceStep(max - min, count);
    const ticks = [];
    for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + step * 1e-9; v += step) {
      ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    }
    return { ticks, step };
  }

  function fmtTick(value, step) {
    const abs = Math.abs(value);
    if (value === 0) return "0";
    if (abs >= 1e5 || abs < 1e-3) return value.toExponential(abs >= 1e5 ? 1 : 0).replace("e+", "e");
    const decimals = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
    return value.toFixed(decimals);
  }

  function ema(values, alpha) {
    if (!alpha) return values;
    let acc = 0;
    let weight = 0;
    return values.map((v) => {
      if (!Number.isFinite(v)) return v;
      acc = alpha * acc + (1 - alpha) * v;
      weight = alpha * weight + (1 - alpha);
      return acc / weight; // debiased, so early samples are not pulled toward zero
    });
  }

  function drawTrend(canvas, samples, series, emptyText, opts = {}) {
    const { ctx, width, height, dpr } = resizeCanvas(canvas);
    if (!ctx) return;
    const p = palette();
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = p.bg;
    ctx.fillRect(0, 0, width, height);
    const visible = series.map(([name, color, get], index) => {
      const raw = samples.map((s) => reading(get(s)));
      return { name, color, dashed: index > 0, raw, values: ema(raw, opts.smooth || 0) };
    }).filter((line) => line.raw.some(Number.isFinite));
    const all = visible.flatMap((line) => line.raw.filter(Number.isFinite));
    if (!all.length) {
      state.chartHitPoints.delete(canvas);
      ctx.fillStyle = p.textDim;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = `12px ${p.sans}`;
      ctx.fillText(emptyText, width / 2, height / 2);
      ctx.restore();
      return;
    }

    const useLog = Boolean(opts.log) && all.every((v) => v > 0);
    const tf = useLog ? Math.log10 : (v) => v;
    let min = Math.min(...all.map(tf));
    let max = Math.max(...all.map(tf));
    if (opts.zero && !useLog) { min = Math.min(min, 0); max = Math.max(max, 0); }
    if (min === max) {
      const pad = Math.abs(max) * 0.05 || 0.01;
      min -= pad;
      max += pad;
    }
    const span = max - min;
    min -= span * 0.06;
    max += span * 0.06;

    let yTicks;
    let tickLabel;
    if (useLog) {
      yTicks = [];
      for (let k = Math.ceil(min - 1e-9); k <= Math.floor(max + 1e-9); k++) yTicks.push(k);
      if (yTicks.length < 2) {
        yTicks = niceTicks(10 ** min, 10 ** max, opts.ticks || 3).ticks.filter((v) => v > 0).map(Math.log10);
      }
      tickLabel = (t) => fmtValue(10 ** t);
    } else {
      const { ticks, step } = niceTicks(min, max, opts.ticks || 3);
      yTicks = ticks;
      tickLabel = (t) => fmtTick(t, step);
    }

    ctx.font = `11px ${p.mono}`;
    const labelW = Math.max(...yTicks.map((t) => ctx.measureText(tickLabel(t)).width), 14);
    const left = Math.ceil(labelW + 12);
    const right = 10;
    const top = opts.legend ? 24 : 7;
    const bottom = opts.legend ? 20 : 6;
    const plotW = Math.max(10, width - left - right);
    const plotH = Math.max(10, height - top - bottom);
    const byStep = samples.every((s, i) => !i || s.step > samples[i - 1].step);
    const first = samples[0].step;
    const last = samples.at(-1).step;
    const x = (i) => left + plotW * (samples.length === 1 ? 0.5 : byStep
      ? (samples[i].step - first) / (last - first) : i / (samples.length - 1));
    const yT = (t) => top + (max - t) / (max - min) * plotH;
    const y = (v) => yT(tf(v));
    state.chartHitPoints.set(canvas, samples.map((sample, i) => ({ sample, x: x(i) })));

    // Grid and y labels
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 1;
    for (const t of yTicks) {
      const row = Math.round(yT(t)) + 0.5;
      ctx.strokeStyle = t === 0 && !useLog ? p.axis : p.grid;
      ctx.beginPath();
      ctx.moveTo(left, row);
      ctx.lineTo(left + plotW, row);
      ctx.stroke();
      ctx.fillStyle = p.textDim;
      ctx.fillText(tickLabel(t), left - 6, row);
    }

    // Step ticks on the main chart only
    if (opts.legend && samples.length > 1 && byStep) {
      const { ticks } = niceTicks(first, last, Math.max(2, Math.floor(plotW / 72)));
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      for (const t of ticks) {
        if (!Number.isInteger(Math.round(t * 1e6) / 1e6)) continue;
        const col = Math.round(left + plotW * (t - first) / (last - first)) + 0.5;
        ctx.fillStyle = p.textDim;
        ctx.fillText(fmtStep(t), col, top + plotH + 15);
        ctx.strokeStyle = p.axis;
        ctx.beginPath();
        ctx.moveTo(col, top + plotH);
        ctx.lineTo(col, top + plotH + 3);
        ctx.stroke();
      }
    }
    ctx.strokeStyle = p.axis;
    ctx.beginPath();
    ctx.moveTo(left, Math.round(top + plotH) + 0.5);
    ctx.lineTo(left + plotW, Math.round(top + plotH) + 0.5);
    ctx.stroke();

    // Selected-step cursor (only when inspecting history)
    const cursor = samples.indexOf(state.currentEvent);
    if (cursor >= 0 && cursor !== samples.length - 1) {
      const cx = Math.round(x(cursor)) + 0.5;
      ctx.strokeStyle = rgba(p.textRgb, 0.55);
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, top);
      ctx.lineTo(cx, top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const plot = (data, color, lineWidth, alpha, dashed) => {
      ctx.strokeStyle = rgba(color, alpha);
      ctx.lineWidth = lineWidth;
      ctx.lineJoin = "round";
      ctx.setLineDash(dashed ? [4, 3] : []);
      ctx.beginPath();
      let open = false;
      data.forEach((v, i) => {
        if (!Number.isFinite(v)) { open = false; return; }
        if (open) ctx.lineTo(x(i), y(v));
        else ctx.moveTo(x(i), y(v));
        open = true;
      });
      ctx.stroke();
      ctx.setLineDash([]);
    };

    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top - 3, plotW + 3, plotH + 6);
    ctx.clip();
    for (const line of visible) {
      if (opts.smooth) plot(line.raw, line.color, 1, 0.22, false);
      plot(line.values, line.color, 1.6, 1, line.dashed);
      // Isolated samples (gaps on both sides) would vanish as lines.
      ctx.fillStyle = rgba(line.color, 1);
      line.values.forEach((v, i) => {
        if (!Number.isFinite(v) || Number.isFinite(line.values[i - 1]) || Number.isFinite(line.values[i + 1])) return;
        ctx.fillRect(x(i) - 1.5, y(v) - 1.5, 3, 3);
      });
      const active = line.values[cursor];
      if (Number.isFinite(active)) {
        ctx.beginPath();
        ctx.arc(x(cursor), y(active), 3, 0, Math.PI * 2);
        ctx.fillStyle = p.bg;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = rgba(line.color, 1);
        ctx.stroke();
      }
    }
    ctx.restore();

    // Legend keys and active transforms
    if (opts.legend) {
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.font = `12px ${p.sans}`;
      let lx = left;
      for (const line of visible) {
        ctx.strokeStyle = rgba(line.color, 1);
        ctx.lineWidth = 2;
        ctx.setLineDash(line.dashed ? [4, 3] : []);
        ctx.beginPath();
        ctx.moveTo(lx, 10.5);
        ctx.lineTo(lx + 14, 10.5);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = p.textMuted;
        ctx.fillText(line.name, lx + 19, 10.5);
        lx += 19 + ctx.measureText(line.name).width + 14;
      }
      const tags = [];
      if (opts.log) tags.push(useLog ? "log" : "log n/a");
      if (opts.smooth) tags.push(`EMA ${opts.smooth.toFixed(2)}`);
      if (tags.length) {
        ctx.textAlign = "right";
        ctx.fillStyle = p.textDim;
        ctx.font = `11px ${p.mono}`;
        ctx.fillText(tags.join(" · "), left + plotW, 10.5);
      }
    }

    // Shared crosshair
    const hover = samples.indexOf(state.hoverSample);
    if (hover >= 0) {
      const hx = Math.round(x(hover)) + 0.5;
      ctx.strokeStyle = rgba(p.textRgb, 0.35);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, top);
      ctx.lineTo(hx, top + plotH);
      ctx.stroke();
      const parts = [`step ${samples[hover].step.toLocaleString()}`];
      for (const line of visible) {
        const v = line.values[hover];
        if (!Number.isFinite(v)) continue;
        ctx.beginPath();
        ctx.arc(hx, y(v), 3, 0, Math.PI * 2);
        ctx.fillStyle = rgba(line.color, 1);
        ctx.fill();
        parts.push((visible.length > 1 ? line.name.toLowerCase() + " " : "") + fmtValue(v));
      }
      ctx.font = `11px ${p.mono}`;
      const text = parts.join("  ");
      const tw = ctx.measureText(text).width + 12;
      const after = hx + 8 + tw <= left + plotW;
      const boxX = clamp(after ? hx + 8 : hx - 8 - tw, left, Math.max(left, left + plotW - tw));
      const boxY = top + 2;
      ctx.fillStyle = p.panel;
      ctx.strokeStyle = p.axis;
      ctx.beginPath();
      ctx.roundRect(boxX, boxY, tw, 18, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = p.text;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(text, boxX + 6, boxY + 9.5);
    }
    ctx.restore();
  }

  // History overview: the whole buffer, scrubbed directly by the range input laid over it.
  function drawTimeline() {
    const p = palette();
    const { ctx, width, height, dpr } = resizeCanvas(els.timelineCanvas);
    if (!ctx || !p) return;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);
    const history = state.buffer;
    const candidates = [
      ["Loss", (s) => s.loss],
      ...trendOptions(history, p).filter(([key]) => key !== "loss").map(([, label, series]) => [label, series[0][2]]),
    ];
    const pick = candidates.find(([, get]) => history.some((s) => Number.isFinite(get(s))));
    if (!history.length || !pick) {
      els.timelineSeries.textContent = "No samples yet";
      ctx.restore();
      return;
    }
    const [label, get] = pick;
    const values = history.map((s) => reading(get(s)));
    const finite = values.filter(Number.isFinite);
    let min = Math.min(...finite);
    let max = Math.max(...finite);
    if (min === max) { min -= 1; max += 1; }
    const padY = 6;
    const pad = 8; // matches the native range thumb inset
    const x = (i) => pad + (width - pad * 2) * (history.length === 1 ? 0.5 : i / (history.length - 1));
    const y = (v) => padY + (height - padY * 2) * (max - v) / (max - min);
    ctx.beginPath();
    let open = false;
    let firstX = null;
    let lastX = null;
    values.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      if (open) ctx.lineTo(x(i), y(v));
      else { ctx.moveTo(x(i), y(v)); firstX = x(i); }
      lastX = x(i);
      open = true;
    });
    ctx.lineWidth = 1.25;
    ctx.lineJoin = "round";
    ctx.strokeStyle = p.textMuted;
    ctx.stroke();
    if (firstX !== null) {
      ctx.lineTo(lastX, height);
      ctx.lineTo(firstX, height);
      ctx.closePath();
      ctx.fillStyle = rgba(p.textRgb, 0.06);
      ctx.fill();
    }
    const cursor = history.indexOf(state.currentEvent);
    if (cursor >= 0) {
      const cx = Math.round(x(cursor)) + 0.5;
      if (cursor < history.length - 1) {
        ctx.fillStyle = rgba(p.bgRgb, 0.62);
        ctx.fillRect(cx, 0, width - cx, height);
      }
      ctx.strokeStyle = p.text;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, height);
      ctx.stroke();
      ctx.fillStyle = p.text;
      ctx.beginPath();
      ctx.moveTo(cx - 5, 0);
      ctx.lineTo(cx + 5, 0);
      ctx.lineTo(cx, 6);
      ctx.closePath();
      ctx.fill();
    }
    els.timelineSeries.textContent = `${label} · steps ${fmtStep(history[0].step)}–${fmtStep(history.at(-1).step)}`;
    ctx.restore();
  }

  // Diverging map: class-B colour ← neutral canvas at p=0.5 → class-A colour.
  function divergingColor(p0, pal) {
    const t = clamp(Math.abs(p0 - 0.5) * 2, 0, 1) ** 0.85 * 0.62;
    const end = p0 >= 0.5 ? pal.pos : pal.neg;
    return pal.bgRgb.map((c, i) => Math.round(c + (end[i] - c) * t));
  }

  function drawDecisionBoundary(ctx, width, height, plot) {
    const p = palette();
    els.plotSubtitle.textContent = "Decision boundary · P(class A)";
    const g = Number(plot.grid_size) || 0;
    const vals = Array.isArray(plot.grid_values) ? plot.grid_values : [];
    const padL = 28;
    const padR = 8;
    const padT = 8;
    const padB = 22;
    const size = Math.max(10, Math.min(width - padL - padR, height - padT - padB));
    const left = padL + Math.max(0, (width - padL - padR - size) / 2);
    const top = padT;
    const sx = (v) => left + ((clamp(v, -1, 1) + 1) / 2) * size;
    const sy = (v) => top + ((1 - clamp(v, -1, 1)) / 2) * size;

    if (g > 1 && vals.length >= g * g) {
      const cell = (r, c) => {
        const value = vals[r * g + c];
        return Number.isFinite(value) ? clamp(value, 0, 1) : 0.5;
      };
      // Paint one pixel per grid cell, then let bilinear scaling draw a smooth field.
      const field = state.fieldCanvas || (state.fieldCanvas = document.createElement("canvas"));
      field.width = g;
      field.height = g;
      const fctx = field.getContext("2d");
      const image = fctx.createImageData(g, g);
      for (let r = 0; r < g; r++) {
        for (let c = 0; c < g; c++) {
          const [cr, cg, cb] = divergingColor(cell(r, c), p);
          const k = (r * g + c) * 4;
          image.data[k] = cr;
          image.data[k + 1] = cg;
          image.data[k + 2] = cb;
          image.data[k + 3] = 255;
        }
      }
      fctx.putImageData(image, 0, 0);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      // Cell centres sit half a cell inside the plot edge.
      const cellPx = size / g;
      ctx.beginPath();
      ctx.rect(left, top, size, size);
      ctx.clip();
      ctx.drawImage(field, left - cellPx / 2, top - cellPx / 2, size + cellPx, size + cellPx);
      ctx.restore();

      // p = 0.5 contour via marching squares on cell centres.
      const cx = (c) => left + (c + 0.5) * cellPx;
      const cy = (r) => top + (r + 0.5) * cellPx;
      const lerpPt = (a, b, va, vb) => {
        const t = (0.5 - va) / ((vb - va) || 1e-9);
        return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
      };
      ctx.beginPath();
      for (let r = 0; r < g - 1; r++) {
        for (let c = 0; c < g - 1; c++) {
          const corners = [[cx(c), cy(r)], [cx(c + 1), cy(r)], [cx(c + 1), cy(r + 1)], [cx(c), cy(r + 1)]];
          const v = [cell(r, c), cell(r, c + 1), cell(r + 1, c + 1), cell(r + 1, c)];
          const pts = [];
          for (let e = 0; e < 4; e++) {
            const a = e;
            const b = (e + 1) % 4;
            if ((v[a] >= 0.5) !== (v[b] >= 0.5)) pts.push(lerpPt(corners[a], corners[b], v[a], v[b]));
          }
          if (pts.length >= 2) {
            ctx.moveTo(...pts[0]);
            ctx.lineTo(...pts[1]);
            if (pts.length === 4) {
              ctx.moveTo(...pts[2]);
              ctx.lineTo(...pts[3]);
            }
          }
        }
      }
      ctx.strokeStyle = rgba(p.textRgb, 0.85);
      ctx.lineWidth = 1.4;
      ctx.lineCap = "round";
      ctx.stroke();
    }

    // Frame and ticks
    ctx.strokeStyle = p.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(Math.round(left) + 0.5, Math.round(top) + 0.5, Math.round(size) - 1, Math.round(size) - 1);
    ctx.fillStyle = p.textDim;
    ctx.font = `11px ${p.mono}`;
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (const t of [-1, 0, 1]) ctx.fillText(t > 0 ? "+1" : String(t), left - 6, sy(t));
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    for (const t of [-1, 0, 1]) ctx.fillText(t > 0 ? "+1" : String(t), sx(t), top + size + 15);

    // Samples; misclassified points get an ink ring.
    const points = Array.isArray(plot.points) ? plot.points : [];
    for (const pt of points) {
      const px = sx(Number(pt.x) || 0);
      const py = sy(Number(pt.y) || 0);
      const isA = Number(pt.c) === 0;
      ctx.beginPath();
      ctx.arc(px, py, 3, 0, Math.PI * 2);
      ctx.fillStyle = rgba(isA ? p.pos : p.neg, 1);
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = p.bg;
      ctx.stroke();
      if (Number(pt.err) === 1) {
        ctx.beginPath();
        ctx.arc(px, py, 5.5, 0, Math.PI * 2);
        ctx.strokeStyle = p.text;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }
  }

  function drawMorlSimplex(ctx, width, height, plot) {
    const p = palette();
    els.plotSubtitle.textContent = "Simplex / Pareto";
    const pad = 20;
    const cx = width / 2;
    const topY = pad;
    const botY = height - pad;
    const halfW = Math.min(width / 2 - pad, (botY - topY) * 0.62);
    const v0 = { x: cx, y: topY };
    const v1 = { x: cx - halfW, y: botY };
    const v2 = { x: cx + halfW, y: botY };

    const grad = ctx.createLinearGradient(cx, topY, cx, botY);
    grad.addColorStop(0, rgba(p.pos, 0.22));
    grad.addColorStop(1, rgba(p.neg, 0.16));
    ctx.beginPath();
    ctx.moveTo(v0.x, v0.y);
    ctx.lineTo(v1.x, v1.y);
    ctx.lineTo(v2.x, v2.y);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.strokeStyle = p.axis;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    const points = Array.isArray(plot?.points) ? plot.points : [];
    for (const pt of points) {
      const px = Number.isFinite(pt.w0)
        ? pt.w0 * v0.x + pt.w1 * v1.x + pt.w2 * v2.x
        : pad + ((clamp(Number(pt.x) || 0, -1, 1) + 1) * 0.5) * (width - pad * 2);
      const py = Number.isFinite(pt.w0)
        ? pt.w0 * v0.y + pt.w1 * v1.y + pt.w2 * v2.y
        : pad + ((1 - clamp(Number(pt.y) || 0, -1, 1)) * 0.5) * (height - pad * 2);
      ctx.beginPath();
      ctx.arc(px, py, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = Number(pt.v ?? pt.c ?? 0.5) >= 0.5 ? rgba(p.posBright, 1) : rgba(p.negBright, 1);
      ctx.fill();
    }

    ctx.fillStyle = p.textMuted;
    ctx.font = `11px ${palette().mono}`;
    ctx.textAlign = "center";
    ctx.fillText("w0", v0.x, v0.y - 6);
    ctx.fillText("w1", v1.x - 10, v1.y + 4);
    ctx.fillText("w2", v2.x + 10, v2.y + 4);
  }

  function drawTelemetryPlot() {
    if (els.spatialModule.hidden) return;
    const { ctx, width, height, dpr } = resizeCanvas(els.plotCanvas);
    if (!ctx) return;
    const p = palette();
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = p.bg;
    ctx.fillRect(0, 0, width, height);

    if (state.plot2d && state.plot2d.type === "decision_boundary") {
      drawDecisionBoundary(ctx, width, height, state.plot2d);
    } else if (state.plot2d?.type === "scatter") {
      drawScatter(ctx, width, height, state.plot2d, p);
    } else if (state.plot2d?.type === "morl_simplex" || state.mode === "morl_simplex") {
      drawMorlSimplex(ctx, width, height, state.plot2d);
    } else {
      els.plotSubtitle.textContent = "Unsupported plot format";
      ctx.fillStyle = p.textDim;
      ctx.font = `11px ${palette().mono}`;
      ctx.textAlign = "center";
      ctx.fillText("No supported spatial series", width / 2, height / 2);
    }
    ctx.restore();
  }

  function drawScatter(ctx, width, height, plot, p) {
    els.plotSubtitle.textContent = plot.title || "Scatter";
    const points = Array.isArray(plot.points)
      ? plot.points.filter((point) => Number.isFinite(point?.x) && Number.isFinite(point?.y)) : [];
    if (!points.length) {
      ctx.font = `12px ${palette().sans}`;
      ctx.textAlign = "center";
      ctx.fillStyle = p.textMuted;
      ctx.fillText("No finite coordinates", width / 2, height / 2);
      return;
    }
    const bounds = [Infinity, Infinity, -Infinity, -Infinity];
    for (const { x, y } of points) {
      bounds[0] = Math.min(bounds[0], x);
      bounds[1] = Math.min(bounds[1], y);
      bounds[2] = Math.max(bounds[2], x);
      bounds[3] = Math.max(bounds[3], y);
    }
    const [minX, minY, maxX, maxY] = bounds;
    const project = (value, min, max) => min === max ? 0.5 : (value - min) / (max - min);
    const left = 47, top = 12, plotW = width - 62, plotH = height - 46;
    ctx.strokeStyle = p.axis;
    ctx.strokeRect(left, top, plotW, plotH);
    ctx.fillStyle = p.textDim;
    ctx.font = `11px ${palette().mono}`;
    ctx.textAlign = "right";
    ctx.fillText(fmt(maxY, 2), left - 4, top + 3, 42);
    ctx.fillText(fmt(minY, 2), left - 4, top + plotH, 42);
    ctx.fillText(fmt(maxX, 2), left + plotW, top + plotH + 13, plotW / 2);
    ctx.textAlign = "left";
    ctx.fillText(fmt(minX, 2), left, top + plotH + 13, plotW / 2);
    ctx.textAlign = "center";
    ctx.fillText(plot.x_label || "x", left + plotW / 2, height - 5, plotW);
    ctx.save();
    ctx.translate(12, top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(plot.y_label || "y", 0, 0, plotH);
    ctx.restore();
    for (const point of points) {
      const x = left + project(point.x, minX, maxX) * plotW;
      const y = top + (1 - project(point.y, minY, maxY)) * plotH;
      ctx.fillStyle = rgba(point.c === 1 ? p.neg : p.pos, 0.85);
      ctx.beginPath();
      ctx.arc(x, y, 2.7, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawWeightHistogram() {
    const { ctx, width, height, dpr } = resizeCanvas(els.histCanvas);
    if (!ctx) return;
    const p = palette();
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = p.bg;
    ctx.fillRect(0, 0, width, height);

    const hist = state.weightHist;
    if (!Array.isArray(hist) || hist.length === 0) {
      ctx.fillStyle = p.textDim;
      ctx.font = `11px ${palette().mono}`;
      ctx.textAlign = "center";
      ctx.fillText("Weights unavailable", width / 2, height / 2);
      ctx.restore();
      return;
    }
    const maxCount = Math.max(1, ...hist);
    const padX = 6;
    const padT = 6;
    const padB = 17;
    const plotW = Math.max(10, width - padX * 2);
    const plotH = Math.max(10, height - padT - padB);
    const barW = plotW / hist.length;
    const mid = hist.length / 2;

    // Zero centerline
    ctx.strokeStyle = p.axis;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX + plotW / 2, padT);
    ctx.lineTo(padX + plotW / 2, padT + plotH);
    ctx.stroke();

    hist.forEach((count, i) => {
      const h = (count / maxCount) * plotH;
      const x = padX + i * barW + 1;
      const y = padT + plotH - h;
      ctx.fillStyle = i >= mid ? rgba(p.pos, 0.9) : rgba(p.neg, 0.9);
      ctx.fillRect(x, y, Math.max(1, barW - 2), h);
    });
    ctx.strokeStyle = p.axis;
    ctx.beginPath();
    ctx.moveTo(padX, Math.round(padT + plotH) + 0.5);
    ctx.lineTo(padX + plotW, Math.round(padT + plotH) + 0.5);
    ctx.stroke();

    ctx.fillStyle = p.textDim;
    ctx.font = `11px ${palette().mono}`;
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.fillText("−2", padX, height - 3);
    ctx.textAlign = "center";
    ctx.fillText("0", padX + plotW / 2, height - 3);
    ctx.textAlign = "right";
    ctx.fillText("+2", width - padX, height - 3);
    ctx.restore();
  }

  function computeNodeLayout(width, height) {
    const layers = state.layers;
    const padX = Math.max(58, width * 0.105);
    const padTop = window.innerWidth <= 900 ? 104 : 78;
    const padBot = 42;
    const usableW = Math.max(100, width - padX * 2);
    const usableH = Math.max(100, height - padTop - padBot);
    const coords = [];

    for (let l = 0; l < layers.length; l++) {
      const count = layers[l];
      const x = layers.length === 1 ? width / 2 : padX + (usableW * l) / (layers.length - 1);
      const col = [];
      const spacing = Math.min(usableH / Math.max(1, count), 70);
      const totalH = spacing * Math.max(0, count - 1);
      const startY = padTop + usableH / 2 - totalH / 2;
      for (let i = 0; i < count; i++) {
        col.push({ x, y: startY + i * spacing });
      }
      coords.push(col);
    }
    return coords;
  }

  function findHoveredElement(coords, acts, weights, baseRadius, camera) {
    if (!state.pointer.active) return null;
    const mx = (state.pointer.x - camera.x) / camera.zoom;
    const my = (state.pointer.y - camera.y) / camera.zoom;

    // Check nodes first
    for (let l = 0; l < coords.length; l++) {
      for (let i = 0; i < coords[l].length; i++) {
        const n = coords[l][i];
        const dist = Math.hypot(mx - n.x, my - n.y);
        if (dist <= baseRadius + 6) {
          const val = state.isProxy ? acts[l]?.[i] : state.currentEvent?.activations?.[l]?.[i];
          const lName = l === 0 ? "Input" : l === coords.length - 1 ? "Output" : `Hidden ${l}`;
          return {
            kind: "node",
            l,
            i,
            text: `${lName} unit ${i + 1} · a = ${fmt(val, 3)}`,
          };
        }
      }
    }

    // Check edges
    let bestEdge = null;
    let bestDist = 7;
    for (let l = 0; l < coords.length - 1; l++) {
      const fromL = coords[l];
      const toL = coords[l + 1];
      const wFlat = weights && weights[l] ? weights[l] : null;
      const inCount = fromL.length;
      for (let outIdx = 0; outIdx < toL.length; outIdx++) {
        const b = toL[outIdx];
        for (let inIdx = 0; inIdx < inCount; inIdx++) {
          const a = fromL[inIdx];
          const w = wFlat ? Number(wFlat[outIdx * inCount + inIdx]) || 0 : 0;
          if (Math.abs(w) < settings.edgeThreshold) continue;
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const lenSq = dx * dx + dy * dy;
          if (lenSq < 1) continue;
          const t = clamp(((mx - a.x) * dx + (my - a.y) * dy) / lenSq, 0, 1);
          const dist = Math.hypot(mx - (a.x + t * dx), my - (a.y + t * dy));
          if (dist < bestDist) {
            bestDist = dist;
            bestEdge = {
              kind: "edge",
              l,
              inIdx,
              outIdx,
              text: `w L${l}:${inIdx + 1} → L${l + 1}:${outIdx + 1} = ${w >= 0 ? "+" : "−"}${Math.abs(w).toFixed(3)}`,
            };
          }
        }
      }
    }
    return bestEdge;
  }

  function drawSignalMeters(ctx, coords, acts, radius, p) {
    const ev = state.currentEvent;
    if (!ev || state.isProxy) return;
    const last = coords.length - 1;
    for (const layer of [0, last]) {
      const input = layer === 0;
      if (!input && !Array.isArray(ev.probs)) continue;
      for (const [i, node] of coords[layer].entries()) {
        const raw = input ? ev.activations?.[layer]?.[i] : ev.probs[i]?.value;
        if (!Number.isFinite(raw)) continue;
        const width = 26;
        const x = input ? node.x - radius - width - 8 : node.x + radius + 8;
        const value = input ? acts[layer][i] : raw;
        const bar = width * clamp(Math.abs(value), 0, 1);
        ctx.fillStyle = p.grid;
        ctx.fillRect(x, node.y - 2, width, 4);
        ctx.fillStyle = rgba(input ? (value < 0 ? p.neg : p.pos) : (i % 2 ? p.neg : p.pos), 0.9);
        ctx.fillRect(input ? x + width - bar : x, node.y - 2, bar, 4);
      }
    }
  }

  function drawOperatorGraph(ctx, width, height, camera, p) {
    const model = state.model;
    const active = model.byId.get(state.layerId);
    const columns = clamp(Math.floor((width - 36) / 146), 1, 5);
    const rows = clamp(Math.floor((height - 118) / 66), 1, 5);
    const capacity = columns * rows;
    const cache = state.operatorView;
    if (!cache || cache.model !== model || cache.active !== active || cache.width !== width || cache.height !== height) {
      const related = new Set(model.edges.filter((edge) => edge.source === active?.id || edge.target === active?.id)
        .flatMap((edge) => [edge.source, edge.target]));
      const include = new Set((model.nodes.length > capacity
        ? [...(active ? [active] : []), ...model.nodes.filter((node) => node !== active && related.has(node.id)),
          ...model.nodes.filter((node) => node !== active && !related.has(node.id))]
        : model.nodes).slice(0, capacity));
      const visible = model.nodes.filter((node) => include.has(node));
      const boardCols = Math.min(columns, visible.length);
      const boardRows = Math.ceil(visible.length / boardCols);
      const cardW = Math.min(150, width / boardCols - 24);
      const stepX = width / boardCols;
      const stepY = Math.min(100, (height - 122) / boardRows);
      const offsetY = (height - boardRows * stepY) / 2 + 10;
      const coords = new Map(visible.map((node, i) => [node.id, {
        x: stepX * ((i % boardCols) + 0.5), y: offsetY + stepY * (Math.floor(i / boardCols) + 0.5),
      }]));
      const edges = model.edges.filter((edge) => coords.has(edge.source) && coords.has(edge.target));
      state.operatorView = { model, active, width, height, coords, edges, cardW };
    }
    const { coords, edges, cardW } = state.operatorView;
    const cardH = 52;
    const mx = (state.pointer.x - camera.x) / camera.zoom;
    const my = (state.pointer.y - camera.y) / camera.zoom;
    const hovered = state.pointer.active && Array.from(coords).find(([, { x, y }]) =>
      Math.abs(mx - x) < cardW / 2 && Math.abs(my - y) < cardH / 2);
    const hit = hovered ? model.byId.get(hovered[0]) : null;
    acceptGraphSelection(hit ? { kind: "operator", id: hit.id } : null);
    els.hoverReadout.textContent = hit ? hit.label + " · " + formatShape(hit.shape)
      : coords.size < model.nodes.length ? "Showing " + coords.size + " of " + model.nodes.length + " operators"
        : "Select an operator";
    ctx.translate(camera.x, camera.y);
    ctx.scale(camera.zoom, camera.zoom);
    for (const edge of edges) {
      const start = coords.get(edge.source);
      const end = coords.get(edge.target);
      const highlighted = edge.source === active?.id || edge.target === active?.id;
      const dimmed = state.focusLayer && active && !highlighted;
      const loop = start === end;
      const vertical = !loop && start.x === end.x;
      const dir = Math.sign(vertical ? end.y - start.y : end.x - start.x) || 1;
      const x1 = start.x + (vertical ? 0 : dir * cardW / 2);
      const y1 = start.y + (vertical ? dir * cardH / 2 : loop ? -13 : 0);
      const x2 = loop ? x1 : end.x - (vertical ? 0 : dir * cardW / 2);
      const y2 = loop ? y1 + 26 : end.y - (vertical ? dir * cardH / 2 : 0);
      const bypass = !loop && !vertical && start.y === end.y && Math.abs(x1 - x2) > cardW;
      const curveY = bypass ? y1 - 58 : y2;
      const mid = (x1 + x2) / 2;
      const c1 = loop ? [x1 + 28, y1 - 30] : vertical ? [x1, y1] : [mid, bypass ? curveY : y1];
      const c2 = loop ? [x1 + 28, y1 + 52] : vertical ? [x2, y2] : [mid, curveY];
      const color = highlighted ? rgba(p.pos, 0.85) : dimmed ? p.grid : p.axis;
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = highlighted ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.bezierCurveTo(...c1, ...c2, x2, y2);
      ctx.stroke();
      const angle = vertical ? dir * Math.PI / 2 : Math.atan2(y2 - c2[1], x2 - c2[0]);
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - Math.cos(angle - 0.52) * 7, y2 - Math.sin(angle - 0.52) * 7);
      ctx.lineTo(x2 - Math.cos(angle + 0.52) * 7, y2 - Math.sin(angle + 0.52) * 7);
      ctx.fill();
      if (!dimmed && settings.showPulses && !prefersReducedMotion && !state.paused && !state.scrubbing) {
        const phase = (state.cameraTime * 1.6) % 1;
        for (const [value, t, rgb] of [[edge.activity, phase, p.pos], [edge.grad_norm, 1 - phase, p.neg]]) {
          if (!Number.isFinite(value) || value === 0) continue;
          const s = 1 - t;
          const cubic = (a, b, c, d) => s ** 3 * a + 3 * s * s * t * b + 3 * s * t * t * c + t ** 3 * d;
          ctx.beginPath();
          ctx.arc(cubic(x1, c1[0], c2[0], x2), cubic(y1, c1[1], c2[1], y2),
            2 + 2 * Math.min(1, Math.abs(value)), 0, Math.PI * 2);
          ctx.fillStyle = rgba(rgb, 0.85);
          ctx.fill();
        }
      }
    }
    for (const [id, { x, y }] of coords) {
      const node = model.byId.get(id);
      const selected = id === active?.id;
      ctx.beginPath();
      ctx.roundRect(x - cardW / 2, y - cardH / 2, cardW, cardH, 7);
      ctx.fillStyle = selected ? p.selection : p.panel;
      ctx.strokeStyle = selected || id === hit?.id ? rgba(p.pos, 0.95) : p.axis;
      ctx.lineWidth = selected ? 2 : 1;
      ctx.fill();
      ctx.stroke();
      ctx.textAlign = "left";
      ctx.font = `600 12px ${palette().sans}`;
      ctx.fillStyle = p.text;
      ctx.fillText(node.label, x - cardW / 2 + 10, y - 2, cardW - 20);
      ctx.font = `11px ${palette().mono}`;
      ctx.fillStyle = p.textMuted;
      const detail = node.shape ? node.kind + " · " + formatShape(node.shape) : node.kind;
      ctx.fillText(detail, x - cardW / 2 + 10, y + 14, cardW - 20);
    }
  }

  function renderNetworkFrame(now) {
    if (!state.renderActive) {
      rafId = null;
      return;
    }

    const dt = state.lastFrameTs ? Math.min(0.05, (now - state.lastFrameTs) / 1000) : 0.016;
    state.lastFrameTs = now;
    if (dt > 0) state.fpsSmooth = lerp(state.fpsSmooth, 1 / dt, 0.08);

    if (!state.paused && !state.scrubbing) {
      state.cameraTime += dt;
      ensureDisplayBuffers();
      const smooth = clamp(dt * 10, 0.06, 0.38);
      for (let l = 0; l < state.displayActivations.length; l++) {
        for (let i = 0; i < state.displayActivations[l].length; i++) {
          state.displayActivations[l][i] = lerp(
            state.displayActivations[l][i],
            state.targetActivations[l][i],
            smooth
          );
        }
      }
      if (state.displayWeights && state.targetWeights) {
        for (let l = 0; l < state.displayWeights.length; l++) {
          for (let k = 0; k < state.displayWeights[l].length; k++) {
            state.displayWeights[l][k] = lerp(
              state.displayWeights[l][k],
              state.targetWeights[l][k],
              smooth
            );
          }
        }
      }
      for (let i = state.pulses.length - 1; i >= 0; i--) {
        const pulse = state.pulses[i];
        pulse.t += pulse.dir * pulse.speed * dt;
        if (pulse.t < 0 || pulse.t > 1) state.pulses.splice(i, 1);
      }
    }

    const { ctx, width, height, dpr } = resizeCanvas(els.netCanvas);
    const p = palette();
    if (ctx) {
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      const camera = { x: 0, y: 0, zoom: 1 };
      if (settings.autoPan && !prefersReducedMotion) {
        const t = state.cameraTime;
        const zoom = 1.015 + 0.03 * Math.sin(t * 0.22);
        const panX = Math.sin(t * 0.16) * width * 0.016;
        const panY = Math.cos(t * 0.12) * height * 0.016;
        camera.x = width / 2 * (1 - zoom) + panX;
        camera.y = height / 2 * (1 - zoom) + panY;
        camera.zoom = zoom;
      }

      if (!state.currentEvent) {
        ctx.font = `12px ${palette().sans}`;
        ctx.textAlign = "center";
        ctx.fillStyle = p.textMuted;
        ctx.fillText("Awaiting telemetry", width / 2, height / 2);
        ctx.restore();
        rafId = window.requestAnimationFrame(renderNetworkFrame);
        return;
      }
      if (state.isProxy) {
        if (els.stagePanel.dataset.view !== "loop") els.stagePanel.dataset.view = "loop";
        els.hoverReadout.textContent = "Log model_graph (torch_model_graph) to see the architecture";
        drawTrainingLoop(ctx, width, height, {
          ev: state.currentEvent, regime: state.regime, p,
          t: state.cameraTime, animate: settings.showPulses && !prefersReducedMotion && !state.paused && !state.scrubbing,
        });
        ctx.restore();
        els.fpsReadout.textContent = Math.round(state.fpsSmooth) + " FPS";
        rafId = window.requestAnimationFrame(renderNetworkFrame);
        return;
      }
      const operatorOverview = state.model.type === "dense" && state.model.nodes.length > Math.max(4, Math.floor(width / 66));
      const view = operatorOverview ? "graph" : state.model.type;
      if (els.stagePanel.dataset.view !== view) els.stagePanel.dataset.view = view;
      if (state.model.type === "graph" || state.model.type === "layers" || operatorOverview) {
        drawOperatorGraph(ctx, width, height, camera, p);
        ctx.restore();
        els.fpsReadout.textContent = Math.round(state.fpsSmooth) + " FPS";
        rafId = window.requestAnimationFrame(renderNetworkFrame);
        return;
      }
      const coords = computeNodeLayout(width, height);
      const weights = state.displayWeights;
      const acts = state.displayActivations || state.targetActivations;
      const maxLayerSize = Math.max(...state.layers, 4);
      const baseRadius = clamp(Math.min(width, height) / (maxLayerSize * 4.5), 9, 16);
      const hovered = findHoveredElement(coords, acts, weights, baseRadius, camera);
      const activeLayer = state.model.byId.get(state.layerId)?.index;
      const focus = state.focusLayer && activeLayer !== undefined;
      const nearHeader = state.pointer.active && state.pointer.y >= 42
        && state.pointer.y < (window.innerWidth <= 900 ? 98 : 70);
      const headerLayer = nearHeader ? coords.findIndex((col) =>
        Math.abs(col[0].x * camera.zoom + camera.x - state.pointer.x) < 24) : -1;
      acceptGraphSelection(hovered || (headerLayer >= 0 ? { kind: "layer", l: headerLayer } : null));

      els.hoverReadout.textContent = hovered ? hovered.text : "Hover a unit or weight";

      if (focus) {
        const selectedX = coords[activeLayer][0].x * camera.zoom + camera.x;
        ctx.beginPath();
        ctx.roundRect(selectedX - 31, 41, 62, height - 73, 7);
        ctx.fillStyle = p.selection;
        ctx.fill();
      }

      // 1. Layer column headers + per-layer norm tags
      ctx.textAlign = "center";
      for (let l = 0; l < coords.length; l++) {
        const x = coords[l][0].x * camera.zoom + camera.x;
        const labelY = window.innerWidth <= 900 ? 77 : 54;
        const name = l === 0 ? "Input" : l === coords.length - 1 ? "Output" : `Hidden ${l}`;
        // Narrow stages have no room for the width; the chip above the graph still lists it.
        const label = width / coords.length < 100 ? name : `${name} · ${state.layers[l]}`;
        ctx.font = `600 12px ${palette().sans}`;
        ctx.fillStyle = focus && l === activeLayer ? p.text : p.textMuted;
        ctx.fillText(label, x, labelY);

        if (state.layerStats && state.layerStats[l] && Number(state.layerStats[l].weight_norm) > 0) {
          ctx.font = `11px ${palette().mono}`;
          ctx.fillStyle = p.textDim;
          ctx.fillText(`‖W‖ ${Number(state.layerStats[l].weight_norm).toFixed(2)}`, x, labelY + 14);
        }
      }
      ctx.translate(camera.x, camera.y);
      ctx.scale(camera.zoom, camera.zoom);

      // 2. Weighted connections (filtered by edge threshold)
      for (let l = 0; l < coords.length - 1; l++) {
        const fromLayer = coords[l];
        const toLayer = coords[l + 1];
        const wFlat = weights && weights[l] ? weights[l] : null;
        const inCount = fromLayer.length;

        for (let outIdx = 0; outIdx < toLayer.length; outIdx++) {
          const to = toLayer[outIdx];
          for (let inIdx = 0; inIdx < inCount; inIdx++) {
            const from = fromLayer[inIdx];
            const w = wFlat ? Number(wFlat[outIdx * inCount + inIdx]) || 0 : Math.sin(inIdx * 1.3 + outIdx * 2.1 + l);
            const absW = Math.abs(w);
            if (absW < settings.edgeThreshold) continue;

            const isHighlighted =
              (hovered?.kind === "edge" && hovered.l === l && hovered.inIdx === inIdx && hovered.outIdx === outIdx) ||
              (hovered?.kind === "node" && ((hovered.l === l && hovered.i === inIdx) || (hovered.l === l + 1 && hovered.i === outIdx)));

            const mag = clamp(absW, 0.05, 1.8);
            const rgb = w >= 0 ? p.pos : p.neg;
            const related = !focus || l === activeLayer || l + 1 === activeLayer;
            const alpha = isHighlighted ? 0.9 : related
              ? clamp(0.12 + mag * 0.3, 0.11, 0.58) : 0.055;

            ctx.beginPath();
            ctx.moveTo(from.x, from.y);
            ctx.lineTo(to.x, to.y);
            ctx.strokeStyle = rgba(rgb, alpha);
            ctx.lineWidth = isHighlighted ? 2.6 : clamp(0.6 + mag * 1.35, 0.6, 2.5);
            ctx.stroke();
          }
        }
      }

      // 3. Forward & Backprop signal pulses
      if (settings.showPulses) {
        for (const pulse of state.pulses) {
          if (!coords[pulse.layer] || !coords[pulse.layer + 1]) continue;
          if (focus && pulse.layer !== activeLayer && pulse.layer + 1 !== activeLayer) continue;
          const from = coords[pulse.layer][pulse.fromIdx];
          const to = coords[pulse.layer + 1][pulse.toIdx];
          if (!from || !to) continue;
          const weight = weights?.[pulse.layer]?.[pulse.toIdx * coords[pulse.layer].length + pulse.fromIdx];
          if (!Number.isFinite(weight) || Math.abs(weight) < settings.edgeThreshold) continue;
          const px = lerp(from.x, to.x, pulse.t);
          const py = lerp(from.y, to.y, pulse.t);
          // Ink, not data colour: blue/orange already mean weight sign.
          // Forward = filled dot, backward = hollow ring.
          ctx.beginPath();
          ctx.arc(px, py, pulse.dir > 0 ? 2.4 : 3, 0, Math.PI * 2);
          if (pulse.dir > 0) {
            ctx.fillStyle = rgba(p.textRgb, 0.75 * pulse.intensity);
            ctx.fill();
          } else {
            ctx.strokeStyle = rgba(p.textRgb, 0.7 * pulse.intensity);
            ctx.lineWidth = 1.2;
            ctx.stroke();
          }
        }
      }

      drawSignalMeters(ctx, coords, acts, baseRadius, p);

      // 4. Neurons with signed activation fill and selection ring
      for (let l = 0; l < coords.length; l++) {
        const layerCoords = coords[l];
        const layerActs = acts[l] || [];
        for (let i = 0; i < layerCoords.length; i++) {
          const { x, y } = layerCoords[i];
          const act = clamp(Number(layerActs[i]) || 0, -1, 1);
          const measured = state.isProxy || Number.isFinite(state.model.nodes[l]?.activations?.[i]);
          const mag = Math.abs(act);
          const rgb = act >= 0 ? p.posBright : p.negBright;
          const coreRgb = act >= 0 ? p.pos : p.neg;
          const isHov = hovered?.kind === "node" && hovered.l === l && hovered.i === i;
          const r = baseRadius * (isHov ? 1.15 : 0.94 + mag * 0.16);

          if (activeLayer === l && state.inspectedUnit === i) {
            ctx.beginPath();
            ctx.arc(x, y, r + 4, 0, Math.PI * 2);
            ctx.strokeStyle = p.text;
            ctx.lineWidth = 1;
            ctx.stroke();
          }

          ctx.beginPath();
          ctx.arc(x, y, r, 0, Math.PI * 2);
          ctx.fillStyle = p.panel;
          ctx.fill();

          ctx.beginPath();
          ctx.arc(x, y, r * 0.82, 0, Math.PI * 2);
          ctx.fillStyle = measured ? rgba(coreRgb, 0.08 + mag * 0.31) : p.bg;
          ctx.fill();

          ctx.beginPath();
          ctx.arc(x, y, r, 0, Math.PI * 2);
          ctx.strokeStyle = isHov ? p.text : measured ? rgba(rgb, 0.62 + mag * 0.35) : p.axis;
          ctx.lineWidth = isHov ? 2.0 : 1.4;
          ctx.stroke();

          if (settings.showNodeValues && measured && baseRadius >= 10) {
            ctx.fillStyle = p.text;
            ctx.font = `600 9px ${palette().mono}`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(act.toFixed(1), x, y + 0.5);
          }
        }
      }

      ctx.restore();
    }

    els.fpsReadout.textContent = `${Math.round(state.fpsSmooth)} FPS`;
    rafId = window.requestAnimationFrame(renderNetworkFrame);
  }

  function startRenderLoop() {
    if (rafId === null && state.renderActive) {
      state.lastFrameTs = 0;
      rafId = window.requestAnimationFrame(renderNetworkFrame);
    }
  }

  function stopRenderLoop() {
    if (rafId !== null) {
      window.cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function setConnectionState(kind, text) {
    els.connPill.classList.remove("connected", "disconnected");
    if (kind) els.connPill.classList.add(kind);
    els.connText.textContent = text;
  }

  function highlightDatasetButton(ds) {
    const btns = els.datasetButtons.querySelectorAll(".seg-btn");
    btns.forEach((b) => b.classList.toggle("is-active", b.dataset.dataset === ds));
  }

  async function sendDemoControl(payload) {
    if (state.serverMode !== "demo") return;
    try {
      await fetch("/api/demo/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch (_err) {
      // Ignore transient network errors
    }
  }

  function applyStatus(status) {
    if (!status) return;
    state.serverMode = String(status.mode || "demo");
    document.body.dataset.serverMode = state.serverMode;
    if (status.run_name) els.runName.textContent = status.run_name;
    document.dispatchEvent(new CustomEvent("nt:status", { detail: status }));

    const badge = String(status.source_badge || "AMBIENT").toUpperCase();
    els.sourceBadge.textContent = badge;
    els.sourceBadge.className = "badge";
    if (badge === "LIVE") els.sourceBadge.classList.add("badge-live");
    else if (badge === "HEI-RESEARCH") {
      els.sourceBadge.classList.add("badge-hei");
      loadHeiRuns(status.active_hei_run);
    } else els.sourceBadge.classList.add("badge-ambient");

    const isDemo = state.serverMode === "demo";
    els.benchControls.hidden = !isDemo;
    els.btnStep.disabled = !isDemo;
    els.btnReset.disabled = !isDemo;
    els.benchModeTag.textContent = isDemo ? "Interactive" : "Read-only";
    els.benchControls.querySelectorAll("button, input").forEach((el) => {
      el.disabled = !isDemo;
    });
  }

  async function loadHeiRuns(activeId) {
    try {
      const resp = await fetch("/api/hei/runs");
      if (!resp.ok) return;
      const data = await resp.json();
      const runs = Array.isArray(data.runs) ? data.runs : [];
      if (runs.length === 0) {
        els.heiSelect.classList.add("hidden");
        return;
      }
      els.heiSelect.textContent = "";
      runs.forEach((run) => {
        const opt = document.createElement("option");
        opt.value = run.run_id;
        opt.textContent = `${run.run_id} (${run.name || "run"})`;
        if (run.run_id === activeId) opt.selected = true;
        els.heiSelect.appendChild(opt);
      });
      els.heiSelect.classList.remove("hidden");
    } catch (_err) {
      // Ignore optional discovery errors
    }
  }

  function connectSSE() {
    setConnectionState("", "Connecting");
    const source = new EventSource("/events");
    source.addEventListener("open", () => setConnectionState("connected", state.paused ? "Paused" : "Connected"));
    source.addEventListener("status", (evt) => {
      try {
        // The server replays its history after every status message, also when reconnecting.
        state.buffer = [];
        state.scrubbing = false;
        applyStatus(JSON.parse(evt.data));
      } catch (_err) {
        // ignore
      }
    });
    source.addEventListener("telemetry", (evt) => {
      try {
        ingestEvent(JSON.parse(evt.data));
      } catch (_err) {
        // ignore
      }
    });
    source.onerror = () => setConnectionState("disconnected", "Reconnecting");
  }

  function updateControlsUI() {
    // Pause/Resume switches label, so intentionally no aria-pressed attribute.
    els.btnPause.textContent = state.paused ? "Resume" : "Pause";
    els.btnPause.classList.toggle("is-active", state.paused);
    els.cameraChip.textContent = settings.autoPan ? "Auto-pan" : "Fixed view";
    els.stagePanel.classList.toggle("no-grid", !settings.showGrid);
    document.body.classList.toggle("cb-mode", settings.colorblind);
    els.btnAudio.setAttribute("aria-pressed", String(state.audioPlaying));
    els.btnAudio.textContent = state.audioPlaying ? "Mute" : state.audioLoaded ? "Play" : "Load file";
    els.btnLive.classList.toggle("is-active", !state.scrubbing);
  }

  // Event listeners
  els.btnPause.addEventListener("click", () => {
    state.paused = !state.paused;
    if (state.serverMode === "demo") {
      sendDemoControl({ action: state.paused ? "pause" : "resume" });
    } else if (!state.paused && !state.scrubbing) {
      els.btnLive.click();
    }
    setConnectionState("connected", state.paused ? "Paused" : "Connected");
    updateControlsUI();
  });

  els.btnStep.addEventListener("click", () => {
    state.paused = true;
    state.scrubbing = false;
    sendDemoControl({ action: "step" });
    setConnectionState("connected", "Stepped");
    updateControlsUI();
  });

  els.btnReset.addEventListener("click", () => {
    state.buffer = [];
    state.scrubbing = false;
    state.sessionStartMs = Date.now();
    sendDemoControl({ action: "reset" });
    updateControlsUI();
  });

  els.btnSettings.addEventListener("click", () => {
    els.settingsDialog.showModal();
  });

  els.datasetButtons.addEventListener("click", (evt) => {
    const btn = evt.target.closest(".seg-btn");
    if (!btn || btn.disabled) return;
    const ds = btn.dataset.dataset;
    state.buffer = [];
    state.scrubbing = false;
    highlightDatasetButton(ds);
    sendDemoControl({ dataset: ds });
  });

  els.ctrlLr.addEventListener("input", () => {
    const val = Number(els.ctrlLr.value);
    els.ctrlLrVal.textContent = val.toFixed(4);
    sendDemoControl({ lr: val });
  });

  els.ctrlSpeed.addEventListener("input", () => {
    const hz = Number(els.ctrlSpeed.value);
    els.ctrlSpeedVal.textContent = `${hz} Hz`;
    sendDemoControl({ speed_hz: hz });
  });

  els.scrubber.addEventListener("input", () => {
    const idx = Number(els.scrubber.value);
    if (idx < state.buffer.length - 1) {
      state.scrubbing = true;
      state.scrubIndex = idx;
      showHistorySample(idx);
    } else {
      els.btnLive.click();
    }
    updateControlsUI();
  });

  els.btnLive.addEventListener("click", () => {
    state.scrubbing = false;
    els.scrubber.value = String(Math.max(0, state.buffer.length - 1));
    els.scrubberReadout.textContent = "Live";
    if (state.buffer.length > 0) {
      const last = state.buffer[state.buffer.length - 1];
      displayEvent(last);
    }
    updateControlsUI();
  });

  els.runSeries.addEventListener("change", () => {
    state.chartView = els.runSeries.value;
    drawConvergenceChart();
  });
  const nearestSample = (canvas, event) => {
    const points = state.chartHitPoints.get(canvas);
    if (!points?.length) return null;
    const x = event.clientX - canvas.getBoundingClientRect().left;
    return points.reduce((best, point) => Math.abs(point.x - x) < Math.abs(best.x - x) ? point : best).sample;
  };
  let hoverFrame = null;
  const setHover = (sample) => {
    if (state.hoverSample === sample) return;
    state.hoverSample = sample;
    if (hoverFrame === null) {
      hoverFrame = requestAnimationFrame(() => {
        hoverFrame = null;
        drawConvergenceChart();
      });
    }
  };
  for (const canvas of [els.convCanvas, els.layerGradCanvas, els.layerActivationCanvas]) {
    canvas.addEventListener("click", (event) => {
      const sample = nearestSample(canvas, event);
      if (sample) showHistorySample(state.buffer.indexOf(sample));
    });
    canvas.addEventListener("pointermove", (event) => setHover(nearestSample(canvas, event)));
    canvas.addEventListener("pointerleave", () => setHover(null));
  }
  els.trendSmooth.addEventListener("input", () => {
    settings.smoothing = Number(els.trendSmooth.value);
    els.trendSmoothVal.textContent = settings.smoothing.toFixed(2);
    drawConvergenceChart();
  });
  els.trendLog.addEventListener("change", () => {
    settings.logScale = els.trendLog.checked;
    drawConvergenceChart();
  });

  // Settings listeners
  els.btnTheme.addEventListener("click", () => {
    setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
  els.setTheme.addEventListener("change", () => setTheme(els.setTheme.value));
  els.setHistory.addEventListener("change", () => {
    settings.chartSamples = Number(els.setHistory.value);
    drawConvergenceChart();
  });
  systemTheme.addEventListener("change", () => {
    if (theme === "system") applyTheme();
  });
  els.inspectLayer.addEventListener("change", () => selectLayer(els.inspectLayer.value));
  els.layerList.addEventListener("click", (event) => {
    const button = event.target.closest("[data-layer]");
    if (button) selectLayer(button.dataset.layer);
  });
  els.inspectUnit.addEventListener("change", () => selectLayer(state.layerId, Number(els.inspectUnit.value)));
  els.btnFocus.addEventListener("click", () => {
    state.focusLayer = !state.focusLayer;
    els.btnFocus.setAttribute("aria-pressed", String(state.focusLayer));
  });
  els.netCanvas.addEventListener("click", (event) => {
    const rect = els.netCanvas.getBoundingClientRect();
    state.pointer = { x: event.clientX - rect.left, y: event.clientY - rect.top, active: true };
    state.graphSelectionRequested = true;
  });
  els.setEdgeThresh.addEventListener("input", () => {
    settings.edgeThreshold = Number(els.setEdgeThresh.value);
    els.setEdgeThreshVal.textContent = settings.edgeThreshold.toFixed(2);
  });
  els.setNodeVals.addEventListener("change", () => {
    settings.showNodeValues = els.setNodeVals.checked;
  });
  els.setPulses.checked = settings.showPulses;
  els.setPulses.disabled = prefersReducedMotion; // the system setting wins
  els.setPulses.addEventListener("change", () => {
    settings.showPulses = els.setPulses.checked;
    if (!settings.showPulses) state.pulses = [];
  });
  els.setGrid.addEventListener("change", () => {
    settings.showGrid = els.setGrid.checked;
    updateControlsUI();
  });
  els.setAutopan.addEventListener("change", () => {
    settings.autoPan = els.setAutopan.checked;
    updateControlsUI();
  });
  els.setColorblind.addEventListener("change", () => {
    settings.colorblind = els.setColorblind.checked;
    updateControlsUI();
    applyTheme();
  });

  els.btnAudio.addEventListener("click", () => {
    if (!state.audioLoaded) {
      els.audioInput.click();
      return;
    }
    if (state.audioPlaying) {
      els.audioEl.pause();
      state.audioPlaying = false;
    } else {
      els.audioEl.play().then(() => {
        state.audioPlaying = true;
        updateControlsUI();
      }).catch(() => {
        state.audioPlaying = false;
        updateControlsUI();
      });
    }
    updateControlsUI();
  });

  els.audioInput.addEventListener("change", () => {
    const file = els.audioInput.files && els.audioInput.files[0];
    if (!file) return;
    els.audioEl.src = URL.createObjectURL(file);
    els.audioEl.volume = 0.35;
    state.audioLoaded = true;
    els.audioEl.play().then(() => {
      state.audioPlaying = true;
      updateControlsUI();
    }).catch(() => {
      state.audioPlaying = false;
      updateControlsUI();
    });
  });

  els.heiSelect.addEventListener("change", async () => {
    const runId = els.heiSelect.value;
    if (!runId) return;
    state.buffer = [];
    state.scrubbing = false;
    state.layerId = null;
    state.chartView = null;
    try {
      const resp = await fetch(`/api/hei/select?run_id=${encodeURIComponent(runId)}`);
      if (resp.ok) {
        const data = await resp.json();
        if (data.status) applyStatus(data.status);
      }
    } catch (_err) {
      // ignore
    }
  });

  // Hover inspection on topology canvas
  els.netCanvas.addEventListener("pointermove", (evt) => {
    const rect = els.netCanvas.getBoundingClientRect();
    state.pointer.x = evt.clientX - rect.left;
    state.pointer.y = evt.clientY - rect.top;
    state.pointer.active = true;
  });
  els.netCanvas.addEventListener("pointerleave", () => {
    state.pointer.active = false;
  });

  window.addEventListener("keydown", (evt) => {
    if (evt.target && ["INPUT", "SELECT", "TEXTAREA"].includes(evt.target.tagName)) return;
    if (evt.ctrlKey || evt.metaKey || evt.altKey) return;
    if (evt.code === "Space") {
      if (evt.target?.closest?.("button, a, dialog")) return; // Space presses the focused control
      evt.preventDefault();
      els.btnPause.click();
    } else if (evt.key === ",") {
      if (!els.settingsDialog.open) els.settingsDialog.showModal();
    } else if ((evt.key === "[" || evt.key === "]") && state.buffer.length) {
      const current = state.buffer.indexOf(state.currentEvent);
      const from = current < 0 ? state.buffer.length - 1 : current;
      const next = clamp(from + (evt.key === "]" ? 1 : -1), 0, state.buffer.length - 1);
      if (next === state.buffer.length - 1) els.btnLive.click();
      else showHistorySample(next);
    } else if (evt.key === "l" || evt.key === "L") {
      els.btnLive.click();
    }
  });

  // Pause rendering when hidden or skipped by content-visibility: auto
  els.stagePanel.addEventListener("contentvisibilityautostatechange", (event) => {
    state.renderActive = !event.skipped && !document.hidden;
    if (state.renderActive) startRenderLoop();
    else stopRenderLoop();
  });
  let activeView = "run";
  document.addEventListener("nt:view", (event) => {
    activeView = event.detail.view;
    state.renderActive = activeView === "run" && !document.hidden;
    if (state.renderActive) {
      startRenderLoop();
      requestAnimationFrame(redrawCharts); // canvases were 0x0 while hidden
    } else stopRenderLoop();
  });
  document.addEventListener("nt:run-selected", (event) => {
    state.buffer = [];
    state.scrubbing = false;
    state.layerId = null;
    state.chartView = null;
    if ([...els.heiSelect.options].some((o) => o.value === event.detail.id)) els.heiSelect.value = event.detail.id;
  });
  document.addEventListener("visibilitychange", () => {
    state.renderActive = !document.hidden && activeView === "run";
    if (state.renderActive) startRenderLoop();
    else stopRenderLoop();
  });

  window.addEventListener("resize", redrawCharts);

  // Bootstrap
  updateControlsUI();
  applyTheme();
  updateInspection();
  ensureDisplayBuffers();
  startRenderLoop();
  connectSSE();
})();
