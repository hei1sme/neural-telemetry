// Runs the page's own health checks over the recorded fault runs and writes results/faults.json.
// node benchmarks/check_faults.mjs [RUNS_DIR]
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { healthChecks } from "../src/neural_telemetry/static/health.js";
import { readModel } from "../src/neural_telemetry/static/model.js";

const here = dirname(fileURLToPath(import.meta.url));
const dir = process.argv[2] ?? join(here, "runs/faults");
const index = JSON.parse(readFileSync(join(dir, "index.json"), "utf8"));
const GROUPS = {
  "loss checks": ["Loss", "Loss trend"],
  "gradient check": ["Gradient norm"],
  "layer checks": ["Layer values", "Layer gradient", "Layer update", "Gradient flow", "Inactive units"],
};
const median = (v) => { const s = [...v].sort((a, b) => a - b); const m = s.length >> 1;
  return s.length ? (s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2) : null; };

const load = (run) => readFileSync(join(dir, run.file), "utf8").trim().split("\n").map(JSON.parse);
const runs = index.runs.map((run) => ({ ...run, events: load(run) }));
const mean3 = (events, i) => {
  const last = events.slice(Math.max(0, i - 2), i + 1).map((e) => e.loss);
  return last.some((v) => v === null) ? Infinity : last.reduce((a, b) => a + b, 0) / last.length;
};

// How many robust standard deviations the recent loss is above the 40 samples before it.
function lossExcess(events, i) {
  const before = events.slice(Math.max(0, i - 42), Math.max(0, i - 2)).map((e) => e.loss).filter(Number.isFinite);
  const recent = mean3(events, i);
  if (!Number.isFinite(recent)) return Infinity;
  if (before.length < 10) return -Infinity;
  const mid = median(before);
  return (recent - mid) / Math.max(1e-9, 1.4826 * median(before.map((v) => Math.abs(v - mid))));
}

const first = index.onset / index.every;
const k = {};
for (const model of ["mlp", "cnn"]) {
  const peaks = runs.filter((r) => r.model === model && r.seed >= 100)
    .map((r) => Math.max(...r.events.map((_, i) => (i >= first ? lossExcess(r.events, i) : -Infinity))))
    .sort((a, b) => b - a);
  k[model] = peaks[Math.floor(peaks.length * 0.05)]; // at most 5% of the calibration runs lie above it
}

/** Alarm state of every signal at sample i, from samples 0..i only. */
function states(run, i) {
  const history = run.events.slice(Math.max(0, i - 239), i + 1);
  const raised = healthChecks(history, readModel(history.at(-1)))
    .filter(([level]) => level === "warn" || level === "crit").map(([, name]) => name);
  const out = { "loss rule": lossExcess(run.events, i) > k[run.model] };
  for (const [group, names] of Object.entries(GROUPS)) out[group] = names.some((n) => raised.includes(n));
  out.names = raised;
  return out;
}

const SIGNALS = ["loss rule", ...Object.keys(GROUPS)];
const twins = new Map(runs.filter((r) => r.case === "constant").map((r) => [`${r.model}-${r.seed}`, r]));
const HEALTHY = ["constant", "lr_drop", "dropout"];
// Seeds that were not used to set or change any rule; see PLAN.md.
const unseen = ({ case: kind, seed }) => (HEALTHY.includes(kind) ? seed >= 20 && seed < 40 : seed >= 10 && seed < 20);
const rows = [];
for (const run of runs.filter(unseen)) {
  const onset = run.case === "vanishing" ? 0 : first;
  const all = run.events.map((_, i) => states(run, i));
  const delay = {}, by = {};
  for (const signal of SIGNALS) {
    // Newly raised: a check that was already raised just before the start counts only after it cleared.
    const newly = (on) => {
      const from = onset > 0 && on(all[onset - 1]) ? all.findIndex((s, i) => i >= onset && !on(s)) : onset;
      return from < 0 ? -1 : all.findIndex((s, i) => i >= from && on(s));
    };
    const found = (GROUPS[signal]?.map((name) => newly((s) => s.names.includes(name))) ?? [newly((s) => s[signal])])
      .filter((i) => i >= 0);
    const at = found.length ? Math.min(...found) : -1;
    delay[signal] = at < 0 ? null : (at - onset) * index.every;
    if (at >= 0 && GROUPS[signal]) by[signal] = GROUPS[signal].filter((n) => all[at].names.includes(n));
  }
  const twin = twins.get(`${run.model}-${run.seed}`);
  const ideal = run.events.findIndex((_, i) => i >= onset && (() => {
    const a = mean3(run.events, i), b = mean3(twin.events, i);
    return a === Infinity || (a > b * 1.2 && a > b + 0.05);
  })());
  delay["ideal loss curve"] = run.case === "constant" || ideal < 0 ? null : (ideal - onset) * index.every;
  const share = {};
  for (const signal of SIGNALS) share[signal] = all.filter((s) => s[signal]).length / all.length;
  rows.push({ model: run.model, case: run.case, seed: run.seed, test_accuracy: run.test_accuracy,
    twin_accuracy: twin.test_accuracy, delay, raised_by: by, share_of_samples_raised: share });
}

const wilson = (hits, n) => { const z = 1.96, p = hits / n, d = 1 + z * z / n;
  const c = (p + z * z / (2 * n)) / d, w = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
  return [Math.max(0, c - w), Math.min(1, c + w)].map((v) => +v.toFixed(3)); };
const summary = [];
for (const model of ["mlp", "cnn"]) for (const kind of [...new Set(rows.map((r) => r.case))]) {
  const group = rows.filter((r) => r.model === model && r.case === kind);
  const cell = { model, case: kind, runs: group.length,
    median_test_accuracy: median(group.map((r) => r.test_accuracy)),
    median_twin_accuracy: median(group.map((r) => r.twin_accuracy)), signals: {} };
  for (const signal of [...SIGNALS, "ideal loss curve"]) {
    const delays = group.map((r) => r.delay[signal]).filter((d) => d !== null);
    cell.signals[signal] = { raised: delays.length, share_95: wilson(delays.length, group.length),
      median_delay_steps: median(delays),
      runs_ever_raised: group.filter((r) => r.share_of_samples_raised[signal] > 0).length,
      mean_share_of_samples_raised: +(group.reduce((a, r) => a + (r.share_of_samples_raised[signal] ?? 0), 0) / group.length).toFixed(3) };
  }
  summary.push(cell);
}
const { runs: _, ...setup } = index;
writeFileSync(join(here, "results/faults.json"),
  JSON.stringify({ setup, loss_rule_k: k, summary, rows }, null, 1) + "\n");
console.log("loss rule k", k);
for (const c of summary) console.log(c.model, c.case.padEnd(17), `acc ${c.median_test_accuracy.toFixed(2)}/${c.median_twin_accuracy.toFixed(2)}`,
  Object.entries(c.signals).map(([s, v]) => `${s}: ${v.raised}/${c.runs} @${v.median_delay_steps ?? "–"} (${v.runs_ever_raised} ever)`).join(" | "));
