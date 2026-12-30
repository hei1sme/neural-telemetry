// node --test tests/health.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { healthChecks, reading } from "../src/neural_telemetry/static/health.js";
import { readModel } from "../src/neural_telemetry/static/model.js";

const layer = (id, grad, weight, extra = {}) => ({ id, grad_norm: grad, weight_norm: weight, ...extra });
const run = (n, stats, extra = {}) => Array.from({ length: n }, (_, i) => ({
  step: i, loss: 1 - i / 100, grad_norm: 1, layer_stats: stats(i), ...extra }));
const raised = (history) => healthChecks(history, readModel(history.at(-1)))
  .filter(([level]) => level === "warn" || level === "crit").map(([, name, value]) => `${name}: ${value}`);
const healthy = (i) => [layer("a", 1, 2 + i / 1000), layer("b", 0.5, 3 + i / 1000)];

test("a recorded NaN is not read as zero", () => {
  assert.ok(Number.isNaN(reading(null)));
  assert.equal(reading(0), 0);
});

test("a healthy run raises nothing", () => {
  assert.deepEqual(raised(run(10, healthy)), []);
  assert.deepEqual(healthChecks([], null), []);
});

test("a NaN loss, gradient and layer are critical", () => {
  const history = run(10, healthy);
  history.push({ step: 10, loss: null, grad_norm: null, layer_stats: [layer("a", null, 2), layer("b", 1, 3)] });
  assert.deepEqual(raised(history), ["Loss: Non-finite", "Gradient norm: Non-finite", "Layer values: Non-finite"]);
});

test("a layer without gradient is named, but only when others learn", () => {
  const stats = (i) => [{ id: "a", weight_norm: 2 }, layer("b", 1, 3 + i / 1000)];
  const rows = healthChecks(run(5, stats), readModel(run(5, stats).at(-1)));
  assert.match(rows.find(([, name]) => name === "Layer gradient")[3], /^a\. /);
  assert.deepEqual(raised(run(4, stats)), [], "needs five samples");
  assert.deepEqual(raised(run(9, () => [{ id: "a", weight_norm: 2 }])), [], "no gradients were reported at all");
});

test("a layer the optimizer does not update is named", () => {
  assert.deepEqual(raised(run(6, (i) => [layer("a", 1, 2), layer("b", 1, 3 + i / 1000)])), ["Layer update: Not changing"]);
  assert.deepEqual(raised(run(6, () => [layer("a", 1, 2), layer("b", 1, 3)])), [], "a zero learning rate is not a layer fault");
});

test("vanishing gradients and inactive units", () => {
  assert.deepEqual(raised(run(6, (i) => [layer("a", 1e-6, 2 + i), layer("b", 1, 3 + i)])), ["Gradient flow: Vanishing"]);
  assert.deepEqual(raised(run(6, (i) => [layer("a", 1, 2 + i, { dead_frac: 0.95 })])), ["Inactive units: 95%"]);
  assert.deepEqual(raised(run(30, (i) => [layer("a", 1, 2 + i, { dead_frac: 0.6 })])), [], "a steady share is normal");
  assert.deepEqual(raised(run(30, (i) => [layer("a", 1, 2 + i, { dead_frac: i < 20 ? 0.1 : 0.6 })])), ["Inactive units: 60%"]);
});

test("a gradient spike needs a settled past", () => {
  const grads = (n, last) => run(n, healthy).map((s, i) => ({ ...s, grad_norm: i === n - 1 ? last : 1 }));
  assert.deepEqual(raised(grads(40, 6)), ["Gradient norm: Spike ×6.0"]);
  assert.deepEqual(raised(grads(40, 4)), []);
  assert.deepEqual(raised(grads(12, 6)), [], "learning may just be taking off");
});

test("metrics-only and malformed samples do not throw", () => {
  for (const ev of [{ step: 1, metrics: { reward: 1 } }, { step: 1, layer_stats: "x" }, { step: 1, loss: "x", layer_stats: [null, 3] }]) {
    healthChecks([ev], readModel(ev));
  }
});
