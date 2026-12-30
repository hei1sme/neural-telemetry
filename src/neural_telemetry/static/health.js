// Run-health rules: rules of thumb on reported telemetry, never guarantees.
// No DOM access here, so benchmarks/ and tests/ run exactly the rules the page shows.

import { metricLike } from "./regime.js";

/** A reported number, or NaN. A NaN or infinite value is stored as null, which must not read as 0. */
export function reading(value) {
  return value === null || value === undefined ? NaN : Number(value);
}

function median(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return NaN;
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function slope(values) {
  // Least-squares slope per sample, normalised by mean magnitude.
  const pts = values.map((v, i) => [i, v]).filter(([, v]) => Number.isFinite(v));
  if (pts.length < 6) return NaN;
  const n = pts.length;
  const mx = pts.reduce((a, [i]) => a + i, 0) / n;
  const my = pts.reduce((a, [, v]) => a + v, 0) / n;
  let num = 0, den = 0;
  for (const [i, v] of pts) { num += (i - mx) * (v - my); den += (i - mx) ** 2; }
  return den && my ? (num / den) * n / Math.abs(my) : 0;
}

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

function fmt(value, digits) {
  return Math.abs(value) > 0 && Math.abs(value) < 0.0001 ? value.toExponential(1) : value.toFixed(digits);
}

export function fmtStep(step) {
  const abs = Math.abs(step);
  if (abs >= 1e6) return Number((step / 1e6).toPrecision(3)) + "M";
  if (abs >= 1e4) return Number((step / 1e3).toPrecision(3)) + "k";
  return String(Math.round(step));
}

export function fmtValue(value) {
  if (!Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 1e-3 || abs >= 1e5)) return value.toExponential(2);
  return Number(value.toPrecision(4)).toString();
}

export const GRADIENT_SPIKE = { ratio: 5, window: 40, warmup: 25 };

export const LAYER_RULES = {
  samples: 5, // consecutive samples before a silent or unchanging layer is flagged
  // A healthy ReLU network can keep 60% of a layer's units inactive, so a fixed low limit cries wolf.
  // Flag a sudden rise over the layer's own usual share, or a layer that is almost entirely inactive.
  deadRise: 0.25,
  deadFraction: 0.9,
  deadHistory: 10,
  gradientRatio: 1e-4, // weakest layer gradient relative to the strongest
};

/** Checks that need `layer_stats`: which layer stopped learning, not only that something did. */
export function layerChecks(history, model) {
  const window = history.slice(-LAYER_RULES.samples);
  // Rows without weights (such as a network's input) cannot learn, so they are left out.
  const names = new Map();
  const rows = window.map((s) => new Map((Array.isArray(s.layer_stats) ? s.layer_stats : [])
    .map((row, i) => [row?.id ?? row?.name, row, i])
    .filter(([id, row]) => typeof id === "string" && (row.weight_norm === null || row.weight_norm > 0))
    .map(([id, row, i]) => {
      names.set(id, model?.byId?.get(id)?.label ?? (model?.type === "dense" ? model.nodes[i]?.label : null) ?? id);
      return [id, row];
    })));
  const now = rows.at(-1);
  if (!now?.size) return [];
  const checks = [];
  const label = (id) => names.get(id) ?? id;
  const flag = (level, name, value, ids, note) => checks.push([level, name, value,
    `${ids.slice(0, 3).map(label).join(", ")}${ids.length > 3 ? ` +${ids.length - 3}` : ""}. ${note}`]);
  const ids = [...now.keys()];

  const broken = ids.filter((id) => now.get(id).grad_norm === null || now.get(id).weight_norm === null);
  if (broken.length) flag("crit", "Layer values", "Non-finite", broken, "Gradient or weight is NaN or infinite");

  // The next checks compare layers, so they need a full window and at least one working layer.
  if (window.length === LAYER_RULES.samples) {
    const noGradient = (id) => rows.every((row) => row.has(id) && !broken.includes(id) && !(row.get(id).grad_norm > 0));
    const silent = ids.filter(noGradient);
    if (silent.length && silent.length < ids.length) {
      flag("warn", "Layer gradient", "None", silent, "Expected only for a layer you froze");
    }
    const fixed = ids.filter((id) => !silent.includes(id) && rows.every((row) => {
      const norm = row.get(id)?.weight_norm;
      return Number.isFinite(norm) && norm === now.get(id).weight_norm;
    }));
    if (fixed.length && fixed.length + silent.length < ids.length) {
      flag("warn", "Layer update", "Not changing", fixed, "It has a gradient; check the optimizer's parameters");
    }
    const flow = ids.map((id) => [id, median(rows.map((row) => reading(row.get(id)?.grad_norm)))])
      .filter(([, value]) => value > 0);
    const strongest = Math.max(...flow.map(([, value]) => value));
    const faint = flow.filter(([, value]) => value < strongest * LAYER_RULES.gradientRatio).map(([id]) => id);
    if (faint.length) flag("warn", "Gradient flow", "Vanishing", faint, "Under 1/10,000 of the strongest layer's gradient");
  }

  const inactive = ids.filter((id) => Number.isFinite(now.get(id).dead_frac)).map((id) => {
    const past = history.map((s) => s.layer_stats?.find?.((row) => (row?.id ?? row?.name) === id)?.dead_frac)
      .filter(Number.isFinite).sort((a, b) => a - b);
    const usual = past.length > LAYER_RULES.deadHistory ? past[Math.floor((past.length - 1) / 4)] : NaN;
    const share = now.get(id).dead_frac;
    const flagged = share > LAYER_RULES.deadFraction || share - usual > LAYER_RULES.deadRise;
    return { id, share, usual, flagged };
  }).sort((a, b) => b.flagged - a.flagged || b.share - a.share)[0];
  if (inactive) {
    const { id, share, usual, flagged } = inactive;
    checks.push([flagged ? "warn" : "ok", "Inactive units", `${(share * 100).toFixed(0)}%`,
      `${flagged ? "" : "Highest: "}${label(id)}. Zero for every example in the batch${
        flagged && share - usual > LAYER_RULES.deadRise ? `; usually ${(usual * 100).toFixed(0)}%` : ""}`]);
  }
  return checks;
}

/**
 * Check the newest sample of `history` (oldest first) against the samples before it.
 * Returns rows of [level, name, value, note] with level ok, info, warn or crit.
 */
export function healthChecks(history, model) {
  const ev = history.at(-1);
  const checks = [];
  if (!ev) return checks;
  const recent = history.slice(-40);
  const series = (get) => recent.map((s) => reading(get(s)));

  const loss = series((s) => s.loss);
  if (loss.some(Number.isFinite)) {
    const lastLoss = history.at(-1)?.loss;
    if (history.at(-1) && Object.hasOwn(history.at(-1), "loss") && !Number.isFinite(lastLoss)) {
      checks.push(["crit", "Loss", "Non-finite", "The latest loss is NaN or infinite"]);
    } else {
      const trend = slope(loss);
      if (!Number.isFinite(trend)) checks.push(["info", "Loss trend", "Collecting", "Needs 6 or more samples"]);
      else if (trend > 0.15) checks.push(["warn", "Loss trend", "Rising", `${(trend * 100).toFixed(0)}% over ${recent.length} samples`]);
      else if (trend < -0.02) checks.push(["ok", "Loss trend", "Falling", `${(trend * 100).toFixed(0)}% over ${recent.length} samples`]);
      else checks.push(["ok", "Loss trend", "Plateau", `Within ±${Math.max(2, Math.abs(trend * 100)).toFixed(0)}% over ${recent.length} samples`]);
    }
  }

  const val = series((s) => s.val_loss);
  if (val.filter(Number.isFinite).length >= 6 && loss.filter(Number.isFinite).length >= 6) {
    const vTrend = slope(val);
    const tTrend = slope(loss);
    const gap = (ev.val_loss - ev.loss) / Math.abs(ev.loss || 1);
    if (vTrend > 0.05 && tTrend < 0) {
      checks.push(["warn", "Generalization", "Diverging", "Validation loss rises while train loss falls"]);
    } else {
      const pct = Math.round(gap * 100);
      checks.push([gap > 0.5 ? "warn" : "ok", "Generalization",
        Number.isFinite(gap) ? `Gap ${pct < 0 ? "−" : pct > 0 ? "+" : ""}${Math.abs(pct)}%` : "—",
        "Validation loss relative to train loss"]);
    }
  }

  // Gradients often grow a lot when learning takes off, so a spike needs a settled past to stand out.
  const grads = history.slice(-GRADIENT_SPIKE.window - 1).map((s) => reading(s.grad_norm));
  if (ev.grad_norm === null) {
    checks.push(["crit", "Gradient norm", "Non-finite", "The latest gradient norm is NaN or infinite"]);
  }
  if (Number.isFinite(ev.grad_norm)) {
    const before = grads.slice(0, -1).filter(Number.isFinite);
    const typical = history.length > GRADIENT_SPIKE.warmup ? median(before) : NaN;
    if (ev.grad_norm < 1e-7) checks.push(["warn", "Gradient norm", "Vanishing", fmt(ev.grad_norm, 2)]);
    else if (Number.isFinite(typical) && typical > 0 && ev.grad_norm > typical * GRADIENT_SPIKE.ratio) {
      checks.push(["warn", "Gradient norm", `Spike ×${(ev.grad_norm / typical).toFixed(1)}`, "Relative to the recent median"]);
    } else if (!Number.isFinite(typical)) checks.push(["info", "Gradient norm", "Collecting", `Needs ${GRADIENT_SPIKE.warmup} samples`]);
    else checks.push(["ok", "Gradient norm", "Stable", "Within 5× of the recent median"]);
  }

  if (Number.isFinite(ev.update_ratio) && ev.update_ratio > 0) {
    const exp = Math.log10(ev.update_ratio);
    const state_ = exp > -1.5 || exp < -4.5 ? "warn" : "ok";
    checks.push([state_, "Update ratio", ev.update_ratio.toExponential(1),
      exp > -1.5 ? "Large steps; around 1e-3 is typical" : exp < -4.5 ? "Very small steps; around 1e-3 is typical" : "Near the 1e-3 rule of thumb"]);
  }

  const saturated = (model?.nodes || [])
    .filter((node) => Number.isFinite(node.stats?.sat_frac))
    .sort((a, b) => b.stats.sat_frac - a.stats.sat_frac)[0];
  if (saturated) {
    const frac = saturated.stats.sat_frac;
    checks.push([frac > 0.4 ? "warn" : "ok", "Saturation", `${(frac * 100).toFixed(0)}%`,
      `Highest: ${saturated.label}`]);
  }

  checks.push(...layerChecks(history, model));

  // Named-metric checks: RL-style signals from any producer (PPO, SAC, MORL, ...).
  const named = (pattern) => {
    const hit = metricLike(ev, pattern);
    return hit ? [hit[0], history.map((s) => reading(s.metrics?.[hit[0]]))] : null;
  };
  const ret = named(/return|reward/);
  if (ret && !loss.some(Number.isFinite)) {
    const trend = slope(ret[1].slice(-40));
    if (Number.isFinite(trend)) {
      checks.push([trend < -0.15 ? "warn" : "ok", `${ret[0]} trend`, trend > 0.02 ? "Rising" : trend < -0.15 ? "Falling" : "Flat",
        "Least-squares slope over recent samples"]);
    }
  }
  const entropy = named(/entropy/);
  if (entropy && !Number.isFinite(ev.loss)) {
    const values = entropy[1].filter(Number.isFinite);
    const peak = Math.max(...values);
    const now = values.at(-1);
    if (values.length >= 3 && peak > 0) {
      const collapsed = now < peak * 0.15;
      checks.push([collapsed ? "warn" : "ok", "Policy entropy", collapsed ? "Collapsing" : `${Math.round((now / peak) * 100)}% of peak`,
        collapsed ? "Exploration may have stopped early" : `Peak ${fmtValue(peak)} this run`]);
    }
  }
  const throughput = named(/sps|fps|steps_per_s|tok.*s$/);
  if (throughput) {
    const values = throughput[1].filter(Number.isFinite);
    const typical = median(values.slice(0, -1));
    const now = values.at(-1);
    if (values.length >= 3 && typical > 0) {
      const drop = now < typical * 0.5;
      checks.push([drop ? "warn" : "ok", "Throughput", drop ? `Drop to ${Math.round((now / typical) * 100)}%` : fmtValue(now),
        drop ? `${throughput[0]} below half the recent median` : `${throughput[0]}, median ${fmtValue(typical)}`]);
    }
  }
  const total = Number(ev.meta?.total_steps);
  if (Number.isFinite(total) && total > 0) {
    const frac = clamp(ev.step / total, 0, 1);
    const rate = throughput ? Number(ev.metrics[throughput[0]]) : NaN;
    const eta = rate > 0 ? (total - ev.step) / rate / 60 : NaN;
    checks.push(["info", "Progress", `${(frac * 100).toFixed(0)}%`,
      Number.isFinite(eta) ? `ETA ${eta >= 90 ? (eta / 60).toFixed(1) + " h" : Math.max(1, Math.round(eta)) + " min"} at the current rate` : `${fmtStep(ev.step)} of ${fmtStep(total)} steps`]);
  }
  return checks;
}
