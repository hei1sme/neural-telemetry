const models = new WeakMap();

const textOr = (value, fallback) => typeof value === "string" && value.trim() ? value : fallback;
const activationValues = (stats) => Array.isArray(stats?.activations) ? stats.activations : [];

export function namedMetrics(event) {
  return Object.entries(event?.metrics ?? {}).filter(([name, value]) => name.trim() && Number.isFinite(value));
}

export function readModel(event) {
  if (!event) return null;
  if (models.has(event)) return models.get(event);

  const reportedStats = Array.isArray(event.layer_stats) ? event.layer_stats : [];
  const statsById = new Map(reportedStats.filter((row) => typeof row?.id === "string").map((row) => [row.id, row]));
  const graph = event.model_graph;
  const nodes = new Map();
  let edges = [];
  let type = "summary";

  if (Array.isArray(graph?.nodes)) {
    for (const node of graph.nodes) {
      if (typeof node?.id !== "string" || !node.id.trim() || nodes.has(node.id)) continue;
      const stats = statsById.get(node.id);
      nodes.set(node.id, {
        id: node.id,
        label: textOr(node.label, node.id),
        kind: textOr(node.kind, "Operator"),
        shape: node.shape,
        stats,
        activations: activationValues(stats),
      });
    }
    if (nodes.size) type = "graph";
    if (Array.isArray(graph.edges)) {
      edges = graph.edges.filter((edge) => nodes.has(edge?.source) && nodes.has(edge?.target));
    }
  }

  const widths = event.layers;
  if (!nodes.size && !event.proxy && Array.isArray(widths) && widths.length >= 2
      && widths.every((width) => Number.isSafeInteger(width) && width > 0)) {
    type = "dense";
    widths.forEach((width, index) => {
      const kind = index === 0 ? "Input" : index === widths.length - 1 ? "Output" : "Dense";
      const id = `dense:${index}`;
      nodes.set(id, {
        id, index, width, kind, shape: [width],
        label: kind === "Dense" ? `Hidden ${index}` : kind,
        stats: reportedStats[index],
        activations: Array.isArray(event.activations?.[index]) ? event.activations[index] : [],
      });
    });
    edges = [...nodes.values()].slice(1).map(({ id, index }) => ({
      source: "dense:" + (index - 1), target: id,
    }));
  }

  if (!nodes.size && !event.proxy) {
    for (const row of reportedStats) {
      const id = row?.id || row?.name;
      if (typeof id !== "string" || !id.trim() || nodes.has(id)) continue;
      nodes.set(id, {
        id, label: textOr(row.name, id), kind: textOr(row.kind, "Layer"),
        shape: row.shape ?? (Number.isFinite(row.units) ? [row.units] : undefined),
        stats: row, activations: activationValues(row),
      });
      type = "layers";
    }
  }

  const ordered = type === "graph" ? graphOrder(nodes, edges) : [...nodes.values()];
  const model = { type, nodes: ordered, byId: nodes, edges };
  models.set(event, model);
  return model;
}

function graphOrder(nodes, edges) {
  const degree = new Map([...nodes.keys()].map((id) => [id, 0]));
  const next = new Map();
  for (const { source, target } of edges) {
    if (source === target) continue;
    degree.set(target, degree.get(target) + 1);
    if (!next.has(source)) next.set(source, []);
    next.get(source).push(target);
  }
  const ordered = [...nodes.keys()].filter((id) => degree.get(id) === 0);
  for (let i = 0; i < ordered.length; i++) {
    for (const id of next.get(ordered[i]) || []) {
      degree.set(id, degree.get(id) - 1);
      if (degree.get(id) === 0) ordered.push(id);
    }
  }
  const visited = new Set(ordered);
  for (const id of nodes.keys()) if (!visited.has(id)) ordered.push(id);
  return ordered.map((id) => nodes.get(id));
}

function shapeDimensions(shape) {
  return shape.map((dimension) => dimension == null ? "?" : String(dimension)).join(" × ");
}

export function formatShape(shape) {
  if (!Array.isArray(shape)) return typeof shape === "string" ? shape : "—";
  if (!shape.length) return "Scalar";
  if (shape.every(Array.isArray)) return shape.map(shapeDimensions).join(" / ");
  return shapeDimensions(shape);
}

export function layerGradient(layer) {
  return layer?.stats?.grad_norm;
}

export function layerActivation(layer) {
  return layer?.stats?.act_mean;
}
