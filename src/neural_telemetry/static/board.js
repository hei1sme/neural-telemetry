// Board and System views: a read-only window onto the hei-research registry.
// Columns and pipeline stages are derived from registry states; nothing is written back.

const POLL_MS = 5000;
const VIEWS = ["run", "board", "system", "project"];
const LIVE = new Set(["queued", "running", "unknown"]);
const DONE = new Set(["completed", "failed", "interrupted"]);
// Agents that work through hei-research (slugs recorded by `hei-research --agent`).
const AGENTS = [
  ["claude-code", "Claude Code", "CC"],
  ["codex", "Codex", "CX"],
  ["antigravity", "Antigravity", "AG"],
];
const agentName = (slug) => AGENTS.find(([s]) => s === slug)?.[1] ?? (slug || "Unattributed");
const agentMark = (slug) => AGENTS.find(([s]) => s === slug)?.[2] ?? (slug ? slug.slice(0, 2).toUpperCase() : "—");

const els = {
  tabs: [...document.querySelectorAll(".tab[data-view]")],
  views: Object.fromEntries(VIEWS.map((v) => [v, document.getElementById(`view-${v}`)])),
  boardSub: document.getElementById("board-sub"),
  systemSub: document.getElementById("system-sub"),
  group: document.getElementById("board-group"),
  agent: document.getElementById("board-agent"),
  agentStrip: document.getElementById("agent-strip"),
  recent: document.getElementById("board-recent"),
  cols: Object.fromEntries([...document.querySelectorAll(".board-col")].map((c) => [c.dataset.col, c])),
  pipeline: document.getElementById("pipeline"),
  lifecycle: document.getElementById("lifecycle"),
  backendBody: document.querySelector("#backend-table tbody"),
  mode: document.getElementById("board-mode"),
  budget: document.getElementById("budget"),
  budgetChecked: document.getElementById("budget-checked"),
  projectTitle: document.getElementById("project-title"),
  projectSub: document.getElementById("project-sub"),
  projectPub: document.getElementById("project-pub-state"),
  projectPhase: document.getElementById("project-phase-badge"),
  projClaims: document.getElementById("proj-claims-list"),
  projClaimsCount: document.getElementById("proj-claims-count"),
  projBlockers: document.getElementById("proj-blockers-list"),
  projDecisionsCount: document.getElementById("proj-decisions-count"),
  projExps: document.getElementById("proj-exps-list"),
  projExpsCount: document.getElementById("proj-exps-count"),
};

let snapshot = null;
let projectSnapshot = null;
let timer = null;
let current = "run";
let mode = null; // "tasks" | "runs"; chosen automatically until the user picks one

const COLUMN_HELP = {
  tasks: {
    backlog: "Ideas waiting for your approval",
    todo: "Approved and ready for an agent to claim",
    doing: "Claimed under a lease by an agent",
    done: "Finished, with the agent's result",
  },
  runs: {
    backlog: "Recipes on disk never submitted",
    todo: "Reserved in the registry, waiting for a slot or provider",
    doing: "Running, or unknown until reconciled",
    done: "Completed, failed or interrupted",
  },
};

// ── Formatting ──────────────────────────────────────────────────────────────

const h = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
};

function ago(seconds) {
  const s = Math.max(0, Date.now() / 1000 - seconds);
  if (s < 90) return `${Math.round(s)} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 172800) return `${(s / 3600).toFixed(1)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

function duration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds < 90) return `${Math.round(seconds)} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}

function compact(value) {
  if (!Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs >= 1e6) return Number((value / 1e6).toPrecision(3)) + "M";
  if (abs >= 1e4) return Number((value / 1e3).toPrecision(3)) + "k";
  if (abs !== 0 && abs < 1e-3) return value.toExponential(2);
  return Number(value.toPrecision(4)).toString();
}

function headlineMetric(metrics) {
  const entries = Object.entries(metrics || {});
  for (const pattern of [/utility|hypervolume|accuracy|^acc|f1|auc|return|reward/i, /loss/i]) {
    const hit = entries.find(([name]) => pattern.test(name));
    if (hit) return hit;
  }
  return entries[0] || null;
}

const serverMode = () => document.body.dataset.serverMode || "";

// ── Tabs ────────────────────────────────────────────────────────────────────

function show(view, { focus = false } = {}) {
  if (!VIEWS.includes(view)) view = "run";
  current = view;
  for (const tab of els.tabs) {
    const selected = tab.dataset.view === view;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    if (selected && focus) tab.focus();
  }
  for (const [name, panel] of Object.entries(els.views)) panel.hidden = name !== view;
  if (location.hash.slice(1) !== view) history.replaceState(null, "", view === "run" ? location.pathname + location.search : `#${view}`);
  document.dispatchEvent(new CustomEvent("nt:view", { detail: { view } }));
  clearInterval(timer);
  timer = null;
  if (view !== "run") {
    refresh();
    timer = setInterval(refresh, POLL_MS);
  }
}

for (const tab of els.tabs) {
  tab.addEventListener("click", () => show(tab.dataset.view));
  tab.addEventListener("keydown", (event) => {
    const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    event.preventDefault();
    const shown = els.tabs.filter((item) => !item.hidden);
    show(shown[(shown.indexOf(tab) + step + shown.length) % shown.length].dataset.view, { focus: true });
  });
}
// Board, System and Project need their own local data; without it there is only the Run view.
document.addEventListener("nt:status", (event) => {
  const views = event.detail.views ?? {};
  for (const tab of els.tabs) tab.hidden = tab.dataset.view !== "run" && !views[tab.dataset.view];
  els.tabs[0].parentElement.hidden = els.tabs.every((tab) => tab.hidden || tab.dataset.view === "run");
});
window.addEventListener("hashchange", () => show(location.hash.slice(1) || "run"));
document.addEventListener("nt:show-view", (event) => show(event.detail.view));

// ── Data ────────────────────────────────────────────────────────────────────

async function refresh() {
  try {
    const [boardResp, projResp] = await Promise.all([
      fetch("/api/hei/board", { cache: "no-store" }),
      fetch("/api/hei/project", { cache: "no-store" }),
    ]);
    if (!boardResp.ok) throw new Error(`HTTP ${boardResp.status}`);
    snapshot = { tasks: [], budget: null, ...(await boardResp.json()) };
    projectSnapshot = projResp.ok ? await projResp.json() : { available: false };
  } catch (error) {
    snapshot = { available: false, error: String(error.message || error), runs: [], backlog: [], tasks: [], budget: null };
    projectSnapshot = { available: false };
  }
  render();
}

// A card belongs to an agent if that agent launched it or it is assigned to them.
const owners = (item) => [item.agent, item.assignee?.agent].filter(Boolean);

function matchesAgent(item) {
  const wanted = els.agent.value;
  if (!wanted) return true;
  const mine = owners(item);
  return wanted === "none" ? !mine.length : mine.includes(wanted);
}

function filtered() {
  const group = els.group.value;
  const cutoff = els.recent.checked ? Date.now() / 1000 - 7 * 86400 : -Infinity;
  const runs = snapshot.runs.filter((r) => (!group || r.compatibility === group)
    && (LIVE.has(r.state) || r.updated >= cutoff) && matchesAgent(r));
  const backlog = snapshot.backlog.filter((b) => (!group || b.compatibility === group) && matchesAgent(b));
  return { runs, backlog };
}

function agentLine(item) {
  const parts = [];
  if (item.agent) {
    parts.push(h("span", { class: "agent-tag", title: item.agent_source ? `Recorded from ${item.agent_source}` : "" },
      h("span", { class: "agent-mark", "aria-hidden": "true" }, agentMark(item.agent)), `by ${agentName(item.agent)}`));
  }
  if (item.assignee && item.assignee.agent !== item.agent) {
    const note = item.assignee.note ? ` · ${item.assignee.note}` : "";
    parts.push(h("span", { class: "agent-tag agent-assigned", title: item.assignee.by ? `Assigned by ${agentName(item.assignee.by)}${note}` : note.slice(3) },
      h("span", { class: "agent-mark", "aria-hidden": "true" }, agentMark(item.assignee.agent)), `assigned to ${agentName(item.assignee.agent)}`));
  }
  if (!parts.length) parts.push(h("span", { class: "agent-tag agent-none" }, item.state ? "Unattributed" : "Unassigned"));
  return h("div", { class: "card-agents" }, ...parts);
}

function renderAgentStrip() {
  const tasksMode = mode === "tasks";
  const all = tasksMode ? snapshot.tasks : [...snapshot.runs, ...snapshot.backlog];
  const ownersOf = tasksMode ? (t) => [t.agent].filter(Boolean) : owners;
  const tiles = [...AGENTS.map(([slug]) => slug), "none"].map((slug) => {
    const mine = all.filter((item) => (slug === "none" ? !ownersOf(item).length : ownersOf(item).includes(slug)));
    if (slug === "none" && !mine.length) return null;
    const doing = tasksMode ? mine.filter((t) => t.status === "doing").length
      : mine.filter((r) => r.state === "running" || r.state === "unknown").length;
    const done = tasksMode ? mine.filter((t) => t.status === "done").length : mine.filter((r) => DONE.has(r.state)).length;
    const claimed = tasksMode ? snapshot.tasks.filter((t) => t.created_by === slug).length : mine.filter((r) => !r.state).length;
    const pressed = els.agent.value === slug;
    return h("button", { type: "button", class: "agent-tile", "aria-pressed": String(pressed), dataset: { agent: slug } },
      h("span", { class: "agent-mark agent-mark-lg", "aria-hidden": "true" }, slug === "none" ? "—" : agentMark(slug)),
      h("span", { class: "agent-tile-name" }, slug === "none" ? "Unattributed" : agentName(slug)),
      h("span", { class: "agent-tile-stats mono" },
        `${doing} doing · ${claimed} ${tasksMode ? "created" : slug === "none" ? "unassigned" : "claimed"} · ${done} done`));
  });
  els.agentStrip.replaceChildren(...tiles.filter(Boolean));
}

function render() {
  if (!snapshot) return;
  const stamp = new Date((snapshot.generated || Date.now() / 1000) * 1000).toLocaleTimeString();
  const unavailable = !snapshot.available;
  const snapMeta = snapshot.snapshot || {};
  const snapLabel = snapMeta.mode === "verified_snapshot"
    ? "verified snapshot"
    : snapMeta.mode === "static_readonly_backup"
      ? "static read-only (unverified)"
      : snapMeta.mode || "unavailable";
  const reason = snapshot.error
    ? `Board data unavailable: ${snapshot.error}`
    : "No hei-research registry found. Start with --hei-research or set HEI_RESEARCH_STATE_DIR.";
  els.boardSub.textContent = unavailable ? reason : `hei-research (${snapLabel}) · ${snapshot.runs.length} runs · updated ${stamp}`;
  els.systemSub.textContent = unavailable ? reason
    : "How a recipe becomes verified evidence, with each live job placed at its current stage";
  syncGroups();
  if (current === "board") renderBoard();
  if (current === "system") renderSystem();
  if (current === "project") renderProject();
}

function renderProject() {
  const p = projectSnapshot;
  if (!p || !p.available) {
    els.projectTitle.textContent = "Project";
    els.projectSub.textContent = p?.reason || "No project directory configured (--project-dir or HEI_PROJECT_DIR).";
    els.projectPub.textContent = "—";
    els.projectPhase.textContent = "—";
    els.projClaims.replaceChildren(h("p", { class: "col-empty" }, "No project loaded."));
    els.projBlockers.replaceChildren(h("p", { class: "col-empty" }, "No blockers or decisions."));
    els.projExps.replaceChildren(h("p", { class: "col-empty" }, "No experiments."));
    return;
  }
  els.projectTitle.textContent = p.project || "Project";
  els.projectSub.textContent = p.research_question || p.project_dir || "Read-only project snapshot";
  els.projectPub.textContent = p.publication_state || "unknown";
  els.projectPhase.textContent = p.active_phase ? `${p.active_phase.id}: ${p.active_phase.status}` : "—";

  const claims = p.claims || [];
  els.projClaimsCount.textContent = String(claims.length);
  els.projClaims.replaceChildren(...(claims.length
    ? claims.map((c) => h("div", { class: "card" },
        h("div", { class: "card-head" }, h("span", { class: "card-name" }, c.id), stateChip(c.status || "hypothesis")),
        h("p", { class: "card-meta" }, c.title || ""),
        h("div", { class: "card-foot" }, h("span", { class: "mono" }, `novelty=${c.novelty_verdict || "—"}`),
          h("span", { class: "mono" }, `${(c.evidence || []).length} evidence`))))
    : [h("p", { class: "col-empty" }, "No claims registered.")]));

  const blockers = p.open_blockers || [];
  const decisions = p.decisions || [];
  els.projDecisionsCount.textContent = `${blockers.length} blockers · ${decisions.length} decisions`;
  const bdItems = [
    ...blockers.map((b) => h("div", { class: "card" },
      h("div", { class: "card-head" }, h("span", { class: "card-name" }, b.id || "blocker"), stateChip("failed")),
      h("p", { class: "card-meta" }, b.description || ""))),
    ...decisions.slice().reverse().map((d) => h("div", { class: "card" },
      h("div", { class: "card-head" }, h("span", { class: "card-name" }, d.kind || "DECISION"), stateChip("completed")),
      h("p", { class: "card-meta" }, `${d.human_id || "human"}: ${d.rationale || ""}`))),
  ];
  els.projBlockers.replaceChildren(...(bdItems.length ? bdItems : [h("p", { class: "col-empty" }, "No open blockers or decisions.")]));

  const exps = p.experiments || [];
  els.projExpsCount.textContent = String(exps.length);
  els.projExps.replaceChildren(...(exps.length
    ? exps.map((e) => h("div", { class: "card" },
        h("div", { class: "card-head" }, h("span", { class: "card-name" }, e.id), stateChip(e.status || "planned")),
        h("p", { class: "card-meta" }, e.title || ""),
        h("div", { class: "card-foot" }, h("span", { class: "mono" }, e.protocol || "—"))))
    : [h("p", { class: "col-empty" }, "No experiments registered.")]));
}

function syncGroups() {
  const groups = [...new Set([...snapshot.runs, ...snapshot.backlog].map((r) => r.compatibility).filter(Boolean))].sort();
  const key = groups.join("\n");
  if (els.group.dataset.key === key) return;
  const value = els.group.value;
  els.group.replaceChildren(new Option("All groups", ""), ...groups.map((g) => new Option(g, g)));
  els.group.value = groups.includes(value) ? value : "";
  els.group.dataset.key = key;
}

els.group.addEventListener("change", render);
els.recent.addEventListener("change", render);
els.agent.addEventListener("change", render);
els.agentStrip.addEventListener("click", (event) => {
  const tile = event.target.closest("[data-agent]");
  if (!tile) return;
  els.agent.value = els.agent.value === tile.dataset.agent ? "" : tile.dataset.agent;
  render();
});

// ── Board ───────────────────────────────────────────────────────────────────

function stateChip(state) {
  return h("span", { class: "chip", dataset: { state } }, state);
}

function progressBlock(run) {
  const progress = run.progress;
  if (!progress?.total) {
    const remote = run.backend !== "local";
    return h("p", { class: "card-note" }, remote ? `Executing on ${run.backend}; progress arrives with results` : "No progress lines yet");
  }
  const frac = Math.min(1, progress.step / progress.total);
  const sps = Object.entries(progress.metrics || {}).find(([k]) => /sps|fps|steps_per_s/i.test(k))?.[1];
  const eta = sps > 0 ? (progress.total - progress.step) / sps : NaN;
  return h("div", { class: "card-progress" },
    h("div", { class: "meter", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.round(frac * 100)), "aria-label": "Run progress" },
      h("span", { style: `width:${(frac * 100).toFixed(1)}%` })),
    h("p", { class: "card-note mono" }, `${compact(progress.step)} / ${compact(progress.total)} · ${(frac * 100).toFixed(0)}%${Number.isFinite(eta) ? ` · ETA ${duration(eta)}` : ""}`));
}

function runCard(run) {
  const openable = serverMode() === "hei";
  const metric = headlineMetric(run.metrics);
  const card = h("li", { class: "card", dataset: { state: run.state } },
    h("div", { class: "card-top" },
      h("span", { class: "chip chip-backend" }, run.backend),
      DONE.has(run.state) || run.state === "unknown" ? stateChip(run.state) : null,
      h("span", { class: "card-time" }, DONE.has(run.state) ? duration(run.updated - run.created) : ago(run.created))),
    h("h4", { class: "card-title", title: run.name }, run.name),
    run.dataset ? h("p", { class: "card-sub", title: run.dataset }, run.dataset) : null,
    agentLine(run),
    run.state === "running" || run.state === "unknown" ? progressBlock(run) : null,
    run.state === "unknown" && run.detail ? h("p", { class: "card-note card-warn" }, run.detail) : null,
    run.state === "failed" && run.detail ? h("p", { class: "card-note card-crit", title: run.detail }, run.detail) : null,
    metric && run.state === "completed" ? h("p", { class: "card-metric" }, h("span", {}, metric[0]), h("strong", { class: "mono" }, compact(metric[1]))) : null,
    h("div", { class: "card-foot" },
      h("span", { class: "mono" }, run.id),
      openable ? h("button", { type: "button", class: "btn btn-xs", dataset: { open: run.id } }, "Open in Run") : null));
  return card;
}

function backlogCard(item) {
  return h("li", { class: "card card-backlog" },
    h("div", { class: "card-top" },
      h("span", { class: "chip chip-backend" }, item.device || "recipe"),
      h("span", { class: "card-time" }, Number.isFinite(item.estimated_seconds) ? `est. ${duration(item.estimated_seconds)}` : "")),
    h("h4", { class: "card-title", title: item.name }, item.name),
    item.dataset ? h("p", { class: "card-sub", title: item.dataset }, item.dataset) : null,
    agentLine(item),
    h("div", { class: "card-foot" }, h("span", { class: "mono" }, `${item.folder}/`)));
}

function fillColumn(col, cards, empty) {
  const list = els.cols[col].querySelector(".cards");
  els.cols[col].querySelector(".col-count").textContent = String(cards.length);
  list.replaceChildren(...(cards.length ? cards : [h("li", { class: "empty-note col-empty" }, empty)]));
}

function syncMode() {
  if (!mode) mode = snapshot.tasks?.length ? "tasks" : "runs";
  for (const button of els.mode.querySelectorAll("[data-mode]")) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  }
  els.group.disabled = mode === "tasks";
  for (const [col, panel] of Object.entries(els.cols)) panel.querySelector(".col-def").textContent = COLUMN_HELP[mode][col];
}

function leaseText(task) {
  if (task.stale) return "lease expired · reclaimable";
  const left = (task.lease_until || 0) - Date.now() / 1000;
  return `lease ${duration(left)} left`;
}

function taskCard(task) {
  const runsById = new Map(snapshot.runs.map((r) => [r.id, r]));
  const linked = task.runs.map((id) => runsById.get(id) || { id, state: "unknown", name: id });
  const lastNote = task.notes.at(-1);
  return h("li", { class: "card card-task", dataset: { status: task.status, stale: task.stale ? "true" : "false" } },
    h("div", { class: "card-top" },
      h("span", { class: "chip" }, task.kind),
      h("span", { class: "chip chip-priority", dataset: { priority: String(task.priority) } }, `P${task.priority}`),
      h("span", { class: "card-time" }, ago(task.updated))),
    h("h4", { class: "card-title", title: task.title }, task.title),
    h("div", { class: "card-agents" },
      task.agent
        ? h("span", { class: "agent-tag" }, h("span", { class: "agent-mark", "aria-hidden": "true" }, agentMark(task.agent)), agentName(task.agent))
        : h("span", { class: "agent-tag agent-none" }, "Unclaimed"),
      task.created_by ? h("span", { class: "agent-tag" }, `created by ${agentName(task.created_by)}`) : null),
    task.status === "doing" ? h("p", { class: `card-note${task.stale ? " card-warn" : ""}` }, leaseText(task)) : null,
    task.blocked_by.length && task.status !== "done" ? h("p", { class: "card-note card-warn" }, `Blocked by ${task.blocked_by.join(", ")}`) : null,
    ...linked.map((run) => h("div", { class: "task-run" },
      h("span", { class: "mono" }, run.id),
      h("span", { class: "chip", dataset: { state: run.state } }, run.state),
      run.progress?.total ? h("div", { class: "meter", role: "progressbar", "aria-label": `${run.id} progress`, "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.round((run.progress.step / run.progress.total) * 100)) },
        h("span", { style: `width:${Math.min(100, (run.progress.step / run.progress.total) * 100).toFixed(1)}%` })) : null)),
    task.status === "done" && task.result ? h("p", { class: "card-result" }, task.result) : null,
    lastNote && task.status !== "done" ? h("p", { class: "card-note", title: lastNote.text }, `${agentName(lastNote.agent)}: ${lastNote.text}`) : null,
    h("div", { class: "card-foot" }, h("span", { class: "mono" }, task.id),
      task.recipe ? h("span", { class: "mono", title: task.recipe }, task.recipe.split("/").at(-1)) : null));
}

function renderTasks() {
  const wanted = els.agent.value;
  const tasks = snapshot.tasks.filter((t) => !wanted || (wanted === "none" ? !t.agent : t.agent === wanted || t.created_by === wanted));
  const by = (status) => tasks.filter((t) => t.status === status).map(taskCard);
  const none = !snapshot.tasks.length;
  fillColumn("backlog", by("backlog"), none ? "No tasks yet. Agents propose them with hei-research task add --backlog" : "No ideas waiting");
  fillColumn("todo", by("todo"), "Nothing ready to claim");
  fillColumn("doing", by("doing"), "No agent is working on a task");
  fillColumn("done", by("done"), "No finished tasks");
}

els.mode.addEventListener("click", (event) => {
  const button = event.target.closest("[data-mode]");
  if (!button) return;
  mode = button.dataset.mode;
  render();
});

function renderBoard() {
  syncMode();
  renderAgentStrip();
  if (mode === "tasks") return renderTasks();
  const { runs, backlog } = filtered();
  fillColumn("backlog", backlog.map(backlogCard), "Every discovered recipe has been submitted");
  fillColumn("todo", runs.filter((r) => r.state === "queued").map(runCard), "Nothing waiting");
  fillColumn("doing", runs.filter((r) => r.state === "running" || r.state === "unknown").map(runCard), "No live jobs");
  fillColumn("done", runs.filter((r) => DONE.has(r.state)).map(runCard), "No finished runs in this view");
}

document.getElementById("board-cols").addEventListener("click", async (event) => {
  const button = event.target.closest("[data-open]");
  if (!button) return;
  button.disabled = true;
  try {
    const response = await fetch(`/api/hei/select?run_id=${encodeURIComponent(button.dataset.open)}`);
    if (response.ok) {
      document.dispatchEvent(new CustomEvent("nt:run-selected", { detail: { id: button.dataset.open } }));
      show("run");
    }
  } finally {
    button.disabled = false;
  }
});

// ── System ──────────────────────────────────────────────────────────────────

// Stage descriptions paraphrase hei-research-compute's README ("Architecture and controls").
const STAGES = [
  { id: "agents", title: "Agents", body: "Claude Code, Codex and Antigravity in Orca terminals call hei-research with --agent." },
  { id: "recipe", title: "Recipe", body: "TOML manifest: dataset and split, seed, compatibility key, runtime and VRAM budget." },
  { id: "route", title: "Plan & route", body: "Prefers local GPU; Kaggle and Colab only with --allow-remote, under quota guards." },
  { id: "reserve", title: "Reserve", body: "SQLite registry serializes slots and rejects duplicate fingerprints." },
  { id: "execute", title: "Execute", body: "Local Conda env, official Kaggle CLI, or a named Colab session." },
  { id: "verify", title: "Verify", body: "Atomic result.json (schema 1) with SHA-256 hashes for every artifact." },
  { id: "record", title: "Record", body: "Terminal state and metrics written back to the registry." },
  { id: "compare", title: "Compare & report", body: "compare --pareto across compatible runs; report emits evidence." },
];

const ARROW = () => {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 12");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", "M1 6 H21 M16 1.5 L21.5 6 L16 10.5");
  svg.append(path);
  return h("li", { class: "stage-link", "aria-hidden": "true" }, svg);
};

function stat(label, value, state) {
  return h("div", { class: "stage-stat", dataset: state ? { state } : {} }, h("strong", { class: "mono" }, String(value)), h("span", {}, label));
}

function activeJob(run) {
  return h("div", { class: "lane-job", dataset: { state: run.state } },
    h("span", { class: "lane-job-name", title: run.name }, run.name),
    run.progress?.total
      ? h("div", { class: "meter", role: "progressbar", "aria-label": `${run.name} progress`, "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.round((run.progress.step / run.progress.total) * 100)) },
        h("span", { style: `width:${Math.min(100, (run.progress.step / run.progress.total) * 100).toFixed(1)}%` }))
      : null,
    h("span", { class: "lane-job-note mono" }, run.state === "unknown" ? "unknown · reconcile"
      : run.progress?.total ? `${((run.progress.step / run.progress.total) * 100).toFixed(0)}% · ${run.id}` : `remote · ${run.id}`));
}

function renderSystem() {
  const runs = snapshot.runs;
  const count = (state) => runs.filter((r) => r.state === state).length;
  const backends = ["local", "kaggle", "colab"];
  const live = runs.filter((r) => r.state === "running" || r.state === "unknown");
  const groups = Object.entries(runs.filter((r) => r.state === "completed").reduce((acc, r) => {
    if (r.compatibility) acc[r.compatibility] = (acc[r.compatibility] || 0) + 1;
    return acc;
  }, {})).sort((a, b) => b[1] - a[1]);

  const body = {
    agents: [
      ...AGENTS.map(([slug, name]) => {
        const active = live.filter((r) => r.agent === slug).length;
        const total = runs.filter((r) => r.agent === slug).length;
        return h("div", { class: "group-row", dataset: { active: active ? "true" : "false" } },
          h("span", {}, name), h("strong", { class: "mono" }, active ? `${active} live` : String(total)));
      }),
      h("div", { class: "group-row" }, h("span", {}, "Unattributed"), h("strong", { class: "mono" }, String(runs.filter((r) => !r.agent).length))),
    ],
    recipe: [stat("not yet submitted", snapshot.backlog.length), stat("submitted", runs.length)],
    route: backends.map((b) => stat(`routed to ${b}`, runs.filter((r) => r.backend === b).length)),
    reserve: [stat("queued", count("queued"), count("queued") ? "live" : null)],
    execute: backends.map((b) => {
      const jobs = live.filter((r) => r.backend === b);
      return h("div", { class: "lane", dataset: { active: jobs.length ? "true" : "false" } },
        h("div", { class: "lane-head" }, h("span", {}, b === "local" ? "Local GPU" : b[0].toUpperCase() + b.slice(1)), h("span", { class: "mono" }, String(jobs.length))),
        ...jobs.map(activeJob));
    }),
    verify: [stat("verified results", count("completed"))],
    record: [stat("completed", count("completed"), "completed"), stat("failed", count("failed"), count("failed") ? "failed" : null),
      stat("interrupted", count("interrupted"), count("interrupted") ? "interrupted" : null)],
    compare: groups.length
      ? groups.slice(0, 4).map(([g, n]) => h("div", { class: "group-row" }, h("span", { title: g }, g), h("strong", { class: "mono" }, String(n))))
      : [h("p", { class: "empty-note" }, "No completed runs yet")],
  };
  const activeStage = { agents: live.some((r) => r.agent), reserve: count("queued") > 0, execute: live.length > 0 };

  const items = [];
  STAGES.forEach((stage, i) => {
    if (i) items.push(ARROW());
    items.push(h("li", { class: "stage", dataset: { stage: stage.id, active: activeStage[stage.id] ? "true" : "false" } },
      h("div", { class: "stage-head" }, h("span", { class: "stage-index mono" }, String(i + 1)), h("h3", {}, stage.title)),
      h("p", { class: "stage-body" }, stage.body),
      h("div", { class: "stage-data" }, ...body[stage.id])));
  });
  els.pipeline.replaceChildren(...items);
  renderLifecycle(count);
  renderBackends(runs);
  renderBudget();
}

function quotaRow(label, used, total, unit, detail) {
  const frac = total > 0 ? Math.min(1, used / total) : 0;
  return h("div", { class: "budget-row" },
    h("div", { class: "budget-head" }, h("span", {}, label),
      h("strong", { class: "mono" }, total > 0 ? `${compact(used)} / ${compact(total)} ${unit}` : `${compact(used)} ${unit}`)),
    total > 0 ? h("div", { class: "meter", dataset: { level: frac > 0.85 ? "crit" : frac > 0.6 ? "warn" : "ok" }, role: "progressbar", "aria-label": `${label} used`, "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(Math.round(frac * 100)) },
      h("span", { style: `width:${(frac * 100).toFixed(1)}%` })) : null,
    detail ? h("p", { class: "budget-detail" }, detail) : null);
}

function renderBudget() {
  const budget = snapshot.budget;
  if (!budget) {
    els.budget.replaceChildren(h("p", { class: "empty-note" }, "No budget data"));
    return;
  }
  const quota = budget.quota_snapshot;
  const rows = [];
  const kaggle = quota?.kaggle?.gpu;
  const spent = budget.backends;
  rows.push(kaggle
    ? quotaRow("Kaggle GPU this week", kaggle.used_hours, kaggle.total_hours, "h",
      `${compact(kaggle.remaining_hours)} h left${kaggle.refresh_at ? ` · refreshes ${kaggle.refresh_at}` : ""} · registry counts ${compact(spent.kaggle.gpu_hours_7d)} h over 7 days`)
    : quotaRow("Kaggle GPU, 7 days", spent.kaggle.gpu_hours_7d, 0, "h", "Provider quota unknown: run hei-research --json quota"));
  const colab = quota?.colab;
  rows.push(Number.isFinite(colab?.balance)
    ? quotaRow("Colab compute units", colab.balance, 0, "units", `${Number.isFinite(colab.reserve) ? `reserve ${compact(colab.reserve)} units · ` : ""}${compact(spent.colab.gpu_hours_7d)} GPU h over 7 days`)
    : quotaRow("Colab GPU, 7 days", spent.colab.gpu_hours_7d, 0, "h", "Balance unknown: run hei-research --json quota"));
  rows.push(quotaRow("Local GPU, 7 days", spent.local.gpu_hours_7d, 0, "h", `${spent.local.runs_7d} runs · ${spent.local.live} live · free of provider quota`));
  els.budget.replaceChildren(...rows);
  els.budgetChecked.textContent = quota?.checked ? `Quota checked ${ago(quota.checked)}` : "No quota snapshot yet";
}

function renderLifecycle(count) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = els.lifecycle;
  svg.setAttribute("viewBox", "0 0 640 210");
  const nodes = {
    queued: [70, 70], running: [250, 70], unknown: [250, 170],
    completed: [500, 30], failed: [500, 100], interrupted: [500, 170],
  };
  const edges = [["queued", "running"], ["running", "completed"], ["running", "failed"], ["running", "interrupted"], ["running", "unknown"], ["unknown", "interrupted"]];
  const el = (tag, attrs) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    return node;
  };
  const defs = el("defs", {});
  const marker = el("marker", { id: "lc-arrow", viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" });
  marker.append(el("path", { d: "M0 0 L10 5 L0 10 z", class: "lc-arrowhead" }));
  defs.append(marker);
  const parts = [defs];
  const W = 116;
  const H = 34;
  for (const [a, b] of edges) {
    const [x1, y1] = nodes[a];
    const [x2, y2] = nodes[b];
    const vertical = x1 === x2;
    parts.push(el("path", {
      d: vertical ? `M${x1} ${y1 + H / 2} L${x2} ${y2 - H / 2 - 2}`
        : `M${x1 + W / 2} ${y1} C${(x1 + x2) / 2} ${y1}, ${(x1 + x2) / 2} ${y2}, ${x2 - W / 2 - 2} ${y2}`,
      class: "lc-edge", "marker-end": "url(#lc-arrow)",
    }));
  }
  for (const [state, [x, y]] of Object.entries(nodes)) {
    const g = el("g", { class: "lc-node", "data-state": state, "data-active": count(state) ? "true" : "false" });
    g.append(el("rect", { x: x - W / 2, y: y - H / 2, width: W, height: H, rx: 6 }));
    const label = el("text", { x: x - W / 2 + 12, y: y + 4.5, class: "lc-label" });
    label.textContent = state;
    const n = el("text", { x: x + W / 2 - 12, y: y + 4.5, class: "lc-count", "text-anchor": "end" });
    n.textContent = String(count(state));
    g.append(label, n);
    parts.push(g);
  }
  svg.replaceChildren(...parts);
}

function renderBackends(runs) {
  const rows = ["local", "kaggle", "colab"].map((backend) => {
    const mine = runs.filter((r) => r.backend === backend);
    const gpu = mine.reduce((sum, r) => sum + (Number.isFinite(r.metrics?.gpu_hours) ? r.metrics.gpu_hours : 0), 0);
    const sps = mine.map((r) => r.metrics?.train_sps).filter(Number.isFinite).sort((a, b) => a - b);
    const median = sps.length ? sps[Math.floor((sps.length - 1) / 2)] : NaN;
    const cell = (value) => h("td", { class: "mono" }, value);
    return h("tr", {},
      h("th", { scope: "row" }, backend),
      cell(String(mine.length)),
      cell(String(mine.filter((r) => r.state === "completed").length)),
      cell(String(mine.filter((r) => r.state === "failed").length)),
      cell(gpu ? gpu.toFixed(2) : "—"),
      cell(Number.isFinite(median) ? compact(median) : "—"));
  });
  els.backendBody.replaceChildren(...rows);
}

show(location.hash.slice(1) || "run");
