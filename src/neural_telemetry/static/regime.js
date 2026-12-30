// Training-regime detection and the "training loop" figure shown when a run
// reports metrics but no model internals. Nothing here invents measurements:
// every number drawn comes from the selected telemetry sample.

export const REGIMES = {
  morl: { label: "Multi-objective RL", short: "MORL" },
  rl: { label: "Reinforcement learning", short: "RL" },
  llm: { label: "Language modelling", short: "LM" },
  supervised: { label: "Supervised learning", short: "Supervised" },
  generic: { label: "Training run", short: "Run" },
};

const TASK_ALIASES = [
  ["morl", "morl"], ["multi-objective", "morl"], ["multi_objective", "morl"],
  ["rl", "rl"], ["reinforcement", "rl"],
  ["llm", "llm"], ["lm", "llm"], ["language", "llm"], ["nlp", "llm"],
  ["supervised", "supervised"], ["classification", "supervised"], ["regression", "supervised"],
  ["vision", "supervised"], ["cv", "supervised"],
];

const RL_METRICS = /(^|_)(return|reward|episode|eps|entropy|sps|actor_upd|actor|critic|value_loss|policy_loss|approx_kl|kl|clip_frac|explained_var)($|_)/;
const RL_CONTEXT = /(gym|lander|cartpole|atari|minecart|mujoco|halfcheetah|hopper|procgen|env-v\d)/;
const MORL_METRICS = /(utility|hypervolume|pareto|regret)/;
const MORL_CONTEXT = /(^|[\s|/])mo-|morl|simplex|vertex=/;
const LLM_METRICS = /(perplexity|ppl|tokens|tok_s|tokens_per|bleu|rouge)/;
const SUPERVISED_METRICS = /(acc|f1|auc|mae|rmse|mse|iou|dice|val_loss|precision|recall)/;

/** Classify a telemetry sample. An explicit `task` (top level or meta) always wins. */
export function detectRegime(ev) {
  if (!ev) return "generic";
  const explicit = String(ev.task ?? ev.meta?.task ?? "").toLowerCase().trim();
  if (explicit) {
    const hit = TASK_ALIASES.find(([alias]) => explicit === alias || explicit.startsWith(alias + "-")
      || explicit.startsWith(alias + "_") || explicit.startsWith(alias + " "));
    if (hit) return hit[1];
  }
  const mode = String(ev.mode ?? "").toLowerCase();
  if (mode === "classification" || mode === "regression") return "supervised";
  const names = Object.keys(ev.metrics ?? {}).map((name) => name.toLowerCase());
  const context = `${ev.run_name ?? ""} ${ev.meta?.dataset ?? ""} ${mode}`.toLowerCase();
  const morl = mode === "morl_simplex" || names.some((n) => MORL_METRICS.test(n)) || MORL_CONTEXT.test(context);
  const rl = names.some((n) => RL_METRICS.test(n)) || RL_CONTEXT.test(context);
  if (morl) return "morl";
  if (rl) return "rl";
  if (names.some((n) => LLM_METRICS.test(n))) return "llm";
  if (Number.isFinite(ev.loss) || Number.isFinite(ev.metric) || names.some((n) => SUPERVISED_METRICS.test(n))) {
    return "supervised";
  }
  return "generic";
}

const PRIORITY = {
  morl: [/utility|hypervolume|regret/, /return|reward/, /entropy/, /^eps$|episode/, /sps|fps|throughput/, /kl/, /loss/],
  rl: [/return|reward/, /entropy/, /^eps$|episode/, /sps|fps|throughput/, /kl/, /loss/],
  llm: [/perplexity|ppl/, /loss/, /tok/, /lr/],
  supervised: [/acc|f1|auc|iou|dice/, /loss/, /mae|rmse|mse/],
  generic: [],
};

/** Order named metrics so the regime's headline signals reach the KPI strip first. */
export function rankMetrics(named, regime) {
  const rules = PRIORITY[regime] ?? [];
  const rank = (name) => {
    const index = rules.findIndex((rule) => rule.test(name.toLowerCase()));
    return index < 0 ? rules.length : index;
  };
  return named.map((entry, i) => [entry, rank(entry[0]), i])
    .sort((a, b) => a[1] - b[1] || a[2] - b[2])
    .map(([entry]) => entry);
}

/** First reported metric whose name matches. Returns [name, value] or null. */
export function metricLike(ev, pattern) {
  for (const [name, value] of Object.entries(ev?.metrics ?? {})) {
    if (pattern.test(name.toLowerCase()) && Number.isFinite(value)) return [name, value];
  }
  return null;
}

// ── Training-loop figure ────────────────────────────────────────────────────

const num = (value, digits = 4) => {
  if (!Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs >= 1e6) return (value / 1e6).toPrecision(3) + "M";
  if (abs >= 1e4) return Math.round(value).toLocaleString();
  if (abs !== 0 && abs < 1e-3) return value.toExponential(2);
  return Number(value.toPrecision(digits)).toString();
};

function environmentName(ev) {
  const source = String(ev.meta?.dataset ?? ev.run_name ?? "");
  return source.split("|")[0].trim() || "Environment";
}

function preferenceLabel(ev) {
  const source = `${ev.meta?.dataset ?? ""} ${ev.run_name ?? ""}`;
  const vertex = source.match(/vertex=(\d+)/);
  if (vertex) return `preference vertex ${vertex[1]}`;
  const weights = ev.meta?.preference ?? ev.meta?.weights;
  if (Array.isArray(weights)) return "ω = [" + weights.map((w) => num(w, 2)).join(", ") + "]";
  return "preference ω";
}

function layoutFor(regime, ev) {
  const m = (pattern) => metricLike(ev, pattern);
  const entropy = m(/entropy/);
  const episodes = m(/^eps$|episode/);
  const sps = m(/sps|fps|steps_per_s|throughput/);
  const updates = m(/actor_upd|update/);
  const ret = m(/return|reward/);
  const lossLike = Number.isFinite(ev.loss) ? ["loss", ev.loss] : m(/loss/);
  if (regime === "rl" || regime === "morl") {
    const nodes = {
      env: { x: 0.2, y: 0.32, title: environmentName(ev), sub: episodes ? `${num(episodes[1])} episodes` : "environment" },
      policy: { x: 0.8, y: 0.32, title: "Policy πθ", sub: entropy ? `entropy ${num(entropy[1])}` : "actor" },
      buffer: { x: 0.2, y: 0.74, title: "Rollout buffer", sub: ret ? `${ret[0]} ${num(ret[1])}` : "trajectories" },
      update: { x: 0.8, y: 0.74, title: "Policy update", sub: updates ? `${num(updates[1])} updates` : lossLike ? `${lossLike[0]} ${num(lossLike[1])}` : "gradient step" },
    };
    const edges = [
      { from: "env", to: "policy", bend: -0.16, label: regime === "morl" ? "observation, reward vector" : "observation, reward" },
      { from: "policy", to: "env", bend: -0.16, label: "action a ~ πθ" },
      { from: "env", to: "buffer", bend: 0, label: sps ? `${num(sps[1])} steps/s` : "transitions" },
      { from: "update", to: "policy", bend: 0, label: "θ ← θ − η∇L" },
    ];
    if (regime === "morl") {
      nodes.scalar = { x: 0.5, y: 0.74, title: "Scalarize", sub: preferenceLabel(ev) };
      edges.push({ from: "buffer", to: "scalar", bend: 0, label: "r" }, { from: "scalar", to: "update", bend: 0, label: "ω · r" });
    } else {
      edges.push({ from: "buffer", to: "update", bend: 0, label: "minibatches" });
    }
    return { nodes, edges };
  }
  if (regime === "llm") {
    const ppl = m(/perplexity|ppl/);
    const tokens = m(/tok/);
    return {
      nodes: {
        data: { x: 0.16, y: 0.36, title: "Token stream", sub: tokens ? `${tokens[0]} ${num(tokens[1])}` : "sequences" },
        model: { x: 0.5, y: 0.36, title: "Model fθ", sub: ev.meta?.params ? `${num(Number(ev.meta.params))} params` : "language model" },
        loss: { x: 0.84, y: 0.36, title: "Next-token loss", sub: ppl ? `ppl ${num(ppl[1])}` : lossLike ? `loss ${num(lossLike[1])}` : "cross-entropy" },
        opt: { x: 0.5, y: 0.76, title: "Optimizer", sub: Number.isFinite(ev.lr) ? `lr ${num(ev.lr, 3)}` : "update" },
      },
      edges: [
        { from: "data", to: "model", bend: 0, label: "context" },
        { from: "model", to: "loss", bend: 0, label: "logits" },
        { from: "loss", to: "opt", bend: 0.12, label: "∇L" },
        { from: "opt", to: "model", bend: 0, label: "θ update" },
      ],
    };
  }
  if (regime === "supervised") {
    const metric = Number.isFinite(ev.metric) ? [ev.metric_name || "metric", ev.metric] : m(/acc|f1|auc|iou|dice|mae|rmse/);
    return {
      nodes: {
        data: { x: 0.16, y: 0.34, title: "Training data", sub: String(ev.meta?.dataset ?? "batches") },
        model: { x: 0.5, y: 0.34, title: "Model fθ", sub: ev.meta?.params ? `${num(Number(ev.meta.params))} params` : "network" },
        loss: { x: 0.84, y: 0.34, title: "Loss", sub: lossLike ? num(lossLike[1]) : "objective" },
        opt: { x: 0.67, y: 0.76, title: "Optimizer", sub: Number.isFinite(ev.lr) ? `lr ${num(ev.lr, 3)}` : String(ev.meta?.optimizer ?? "update") },
        val: { x: 0.25, y: 0.76, title: "Held-out evaluation", sub: Number.isFinite(ev.val_loss) ? `val loss ${num(ev.val_loss)}` : metric ? `${metric[0]} ${num(metric[1])}` : "validation" },
      },
      edges: [
        { from: "data", to: "model", bend: 0, label: "x" },
        { from: "model", to: "loss", bend: 0, label: "ŷ" },
        { from: "loss", to: "opt", bend: 0.1, label: "∇L" },
        { from: "opt", to: "model", bend: 0, label: "θ update" },
        { from: "model", to: "val", bend: 0, label: "periodic", dashed: true },
      ],
    };
  }
  const first = Object.entries(ev.metrics ?? {})[0];
  return {
    nodes: {
      producer: { x: 0.3, y: 0.5, title: "Training process", sub: String(ev.run_name ?? "producer") },
      metrics: { x: 0.7, y: 0.5, title: "Reported metrics", sub: first ? `${first[0]} ${num(first[1])}` : "scalars" },
    },
    edges: [{ from: "producer", to: "metrics", bend: 0, label: "telemetry.jsonl" }],
  };
}

function rgba(rgb, alpha) {
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha})`;
}

/**
 * Draw the regime's training loop. `info`: { ev, regime, p (palette), t (seconds), animate }.
 * Returns the progress fraction drawn (or null) so the caller can label it.
 */
export function drawTrainingLoop(ctx, width, height, info) {
  const { ev, regime, p, t, animate } = info;
  const { nodes, edges } = layoutFor(regime, ev);
  const top = 70;
  const bottom = 64;
  const areaH = Math.max(160, height - top - bottom);
  const boxW = Math.min(220, Math.max(140, width * 0.2));
  const boxH = 56;
  const at = (node) => ({ x: 24 + node.x * (width - 48), y: top + node.y * areaH });

  // Edges first, clipped to box borders.
  const clipToBox = (from, to) => {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const scale = Math.min(dx ? (boxW / 2 + 6) / Math.abs(dx) : Infinity, dy ? (boxH / 2 + 6) / Math.abs(dy) : Infinity);
    return { x: from.x + dx * scale, y: from.y + dy * scale };
  };
  ctx.lineCap = "round";
  for (const edge of edges) {
    const a = at(nodes[edge.from]);
    const b = at(nodes[edge.to]);
    const start = clipToBox(a, b);
    const end = clipToBox(b, a);
    const mx = (start.x + end.x) / 2;
    const my = (start.y + end.y) / 2;
    const len = Math.hypot(end.x - start.x, end.y - start.y) || 1;
    const nx = -(end.y - start.y) / len;
    const ny = (end.x - start.x) / len;
    const cx = mx + nx * edge.bend * len;
    const cy = my + ny * edge.bend * len;
    ctx.strokeStyle = rgba(p.textRgb, 0.5);
    ctx.lineWidth = 1.3;
    ctx.setLineDash(edge.dashed ? [4, 4] : []);
    ctx.beginPath();
    ctx.moveTo(start.x, start.y);
    ctx.quadraticCurveTo(cx, cy, end.x, end.y);
    ctx.stroke();
    ctx.setLineDash([]);
    const angle = Math.atan2(end.y - cy, end.x - cx);
    ctx.fillStyle = rgba(p.textRgb, 0.6);
    ctx.beginPath();
    ctx.moveTo(end.x, end.y);
    ctx.lineTo(end.x - Math.cos(angle - 0.45) * 8, end.y - Math.sin(angle - 0.45) * 8);
    ctx.lineTo(end.x - Math.cos(angle + 0.45) * 8, end.y - Math.sin(angle + 0.45) * 8);
    ctx.closePath();
    ctx.fill();

    // Illustrative flow marker (ink, like pulses elsewhere).
    if (animate) {
      const u = (t * 0.45 + edges.indexOf(edge) * 0.17) % 1;
      const s = 1 - u;
      const px = s * s * start.x + 2 * s * u * cx + u * u * end.x;
      const py = s * s * start.y + 2 * s * u * cy + u * u * end.y;
      ctx.fillStyle = rgba(p.textRgb, 0.7);
      ctx.beginPath();
      ctx.arc(px, py, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }

    if (edge.label) {
      const lx = 0.25 * start.x + 0.5 * cx + 0.25 * end.x;
      const ly = 0.25 * start.y + 0.5 * cy + 0.25 * end.y;
      ctx.font = `12px ${p.sans}`;
      const tw = ctx.measureText(edge.label).width + 12;
      ctx.fillStyle = p.bg;
      ctx.beginPath();
      ctx.roundRect(lx - tw / 2, ly - 10, tw, 20, 4);
      ctx.fill();
      ctx.fillStyle = p.textMuted;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(edge.label, lx, ly + 0.5);
    }
  }

  for (const node of Object.values(nodes)) {
    const { x, y } = at(node);
    ctx.beginPath();
    ctx.roundRect(x - boxW / 2, y - boxH / 2, boxW, boxH, 8);
    ctx.fillStyle = p.panel;
    ctx.fill();
    ctx.strokeStyle = p.axis;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillStyle = p.text;
    ctx.font = `600 13px ${p.sans}`;
    ctx.fillText(node.title, x - boxW / 2 + 12, y - 4, boxW - 24);
    ctx.fillStyle = p.textMuted;
    ctx.font = `12px ${p.mono}`;
    ctx.fillText(node.sub, x - boxW / 2 + 12, y + 15, boxW - 24);
  }

  // Run progress, when the producer reports a step budget.
  const total = Number(ev.meta?.total_steps);
  if (Number.isFinite(total) && total > 0 && Number.isFinite(ev.step)) {
    const frac = Math.max(0, Math.min(1, ev.step / total));
    const sps = metricLike(ev, /sps|fps|steps_per_s/)?.[1];
    const remaining = Number.isFinite(sps) && sps > 0 ? (total - ev.step) / sps : null;
    const barX = 24;
    const barW = width - 48;
    const barY = height - 44;
    ctx.fillStyle = p.grid;
    ctx.fillRect(barX, barY, barW, 4);
    ctx.fillStyle = p.text;
    ctx.fillRect(barX, barY, barW * frac, 4);
    ctx.font = `12px ${p.mono}`;
    ctx.fillStyle = p.textMuted;
    ctx.textAlign = "left";
    ctx.fillText(`${num(ev.step)} / ${num(total)} steps · ${(frac * 100).toFixed(1)}%`, barX, barY - 8);
    if (remaining !== null) {
      ctx.textAlign = "right";
      const mins = remaining / 60;
      ctx.fillText(`ETA ${mins >= 90 ? (mins / 60).toFixed(1) + " h" : Math.max(1, Math.round(mins)) + " min"} at current rate`, barX + barW, barY - 8);
    }
    return frac;
  }
  return null;
}
