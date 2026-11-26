import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  advanceCompositeAmrGpuResident,
  resolveCompositeTimeStep,
} from "../src/CompositeAmrStepper.js";

const dt = resolveCompositeTimeStep({
  base: { dx: 1 },
  finestDx: 0.25,
  patches: [{ dx: 0.5 }, { dx: 0.25 }],
}, {
  dt: 1,
  inletSpeed: 2,
  cflTarget: 0.5,
});
assert.equal(dt, 0.0625);

const events = [];
const queue = {
  waits: 0,
  async onSubmittedWorkDone() { this.waits += 1; },
};
const device = { queue };

class FakeSolver {
  constructor(id, stepDt = 0.01) {
    this.id = id;
    this.dt = stepDt;
    this.stepCount = 0;
    this.timeSeconds = 0;
    this.device = device;
    this.options = { massConservationEnabled: false };
  }

  copyFieldsFromSolverGpu(parent, options) {
    events.push(`halo:${parent.id}->${this.id}:${options.haloCells}`);
  }

  restrictFieldsFromSolverGpu(child) {
    events.push(`restrict:${child.id}->${this.id}`);
  }

  refluxFieldsFromSolverGpu(child) {
    events.push(`reflux:${child.id}->${this.id}`);
  }

  async advanceAsync(steps) {
    assert.equal(steps, 1);
    this.stepCount += 1;
    this.timeSeconds += this.dt;
    events.push(`advance:${this.id}`);
  }

  async enforceMassConservation({ wait }) {
    assert.equal(wait, false);
    events.push(`pressure:${this.id}`);
  }
}

const base = new FakeSolver("base");
const level1 = new FakeSolver("level-1");
const level2 = new FakeSolver("level-2");
const plan = {
  adaptive: true,
  patches: [
    { id: "level-1", parentId: "adaptive-base", level: 1, haloCells: 2 },
    { id: "level-2", parentId: "level-1", level: 2, haloCells: 2 },
  ],
};
const runtimeCache = {
  solvers: new Map([
    ["level-1", { solver: level1 }],
    ["level-2", { solver: level2 }],
  ]),
};

const result = await advanceCompositeAmrGpuResident({
  plan,
  runtimeCache,
  baseSolver: base,
  steps: 3,
  correctionCycles: 2,
  completedGlobalSteps: 7,
  targetGlobalSteps: 10,
  advanceBaseResident: async (steps, state) => {
    assert.equal(steps, 1);
    assert.equal(state.completedSteps, base.stepCount + 7);
    await base.advanceAsync(1);
  },
});

assert.equal(base.stepCount, 3);
assert.equal(level1.stepCount, 3);
assert.equal(level2.stepCount, 3);
assert.equal(base.timeSeconds, level1.timeSeconds);
assert.equal(level1.timeSeconds, level2.timeSeconds);
assert.equal(queue.waits, 1);
assert.equal(result.synchronizedTimeIntegration, true);
assert.equal(result.haloExchangeIntervalSteps, 1);
assert.equal(result.fluxRefluxIntervalSteps, 1);
assert.equal(result.pressureCoupling, "per-block-primary-pcg+post-projection-face-flux-match");
assert.equal(result.correctionCycles, 1);
assert.equal(result.requestedCorrectionCycles, 2);
assert.equal(result.haloPasses, 6);
assert.equal(result.restrictionPasses, 6);
assert.equal(result.refluxPasses, 6);
assert.equal(result.primaryPressureProjectionPasses, 9);
assert.equal(result.redundantMassCleanupPasses, 0);
assert.equal(events.filter((event) => event === "advance:base").length, 3);
assert.equal(events.filter((event) => event === "advance:level-1").length, 3);
assert.equal(events.filter((event) => event === "advance:level-2").length, 3);
assert.equal(events.filter((event) => event.startsWith("reflux:")).length, 6);
assert.equal(events.filter((event) => event.startsWith("pressure:")).length, 0);

for (let step = 0; step < 3; step += 1) {
  const start = step * 9;
  assert.equal(events[start], "halo:base->level-1:2");
  assert.equal(events[start + 1], "halo:level-1->level-2:2");
  assert.equal(events[start + 2], "advance:base");
  assert.equal(events[start + 3], "advance:level-1");
  assert.equal(events[start + 4], "advance:level-2");
  assert.equal(events[start + 5], "restrict:level-2->level-1");
  assert.equal(events[start + 6], "reflux:level-2->level-1");
  assert.equal(events[start + 7], "restrict:level-1->base");
  assert.equal(events[start + 8], "reflux:level-1->base");
}

events.length = 0;
queue.waits = 0;
const overlapBase = new FakeSolver("overlap-base");
const overlapParentA = new FakeSolver("overlap-parent-a");
const overlapParentB = new FakeSolver("overlap-parent-b");
const overlapChild = new FakeSolver("overlap-child");
const overlapPlan = {
  adaptive: true,
  patches: [
    {
      id: "overlap-parent-a",
      parentId: "adaptive-base",
      level: 1,
      dx: 0.5,
      haloCells: 2,
      grid: { x: 4, y: 4, z: 4 },
      domain: { origin: { x: 0, y: 0, z: 0 } },
    },
    {
      id: "overlap-parent-b",
      parentId: "adaptive-base",
      level: 1,
      dx: 0.5,
      haloCells: 2,
      grid: { x: 4, y: 4, z: 4 },
      domain: { origin: { x: 1, y: 0, z: 0 } },
    },
    {
      id: "overlap-child",
      parentId: "overlap-parent-a",
      level: 2,
      dx: 0.25,
      haloCells: 2,
      grid: { x: 2, y: 4, z: 4 },
      domain: { origin: { x: 1.25, y: 0.5, z: 0.5 } },
    },
  ],
};
const overlapRuntimeCache = {
  solvers: new Map([
    ["overlap-parent-a", { solver: overlapParentA }],
    ["overlap-parent-b", { solver: overlapParentB }],
    ["overlap-child", { solver: overlapChild }],
  ]),
};
const overlapResult = await advanceCompositeAmrGpuResident({
  plan: overlapPlan,
  runtimeCache: overlapRuntimeCache,
  baseSolver: overlapBase,
  steps: 1,
  advanceBaseResident: async () => overlapBase.advanceAsync(1),
});
assert.ok(events.includes("restrict:overlap-child->overlap-parent-a"));
assert.ok(events.includes("restrict:overlap-child->overlap-parent-b"));
assert.ok(events.includes("reflux:overlap-child->overlap-parent-a"));
assert.ok(events.includes("reflux:overlap-child->overlap-parent-b"));
assert.equal(overlapResult.restrictionPasses, 4);
assert.equal(overlapResult.refluxPasses, 4);
assert.equal(overlapResult.overlapParentSynchronizationPasses, 1);

const root = new URL("../", import.meta.url);
const [solverSource, shader, config] = await Promise.all([
  readFile(new URL("src/WebGPUFluidSolver.js", root), "utf8"),
  readFile(new URL("shaders/amrRefluxVelocity.wgsl", root), "utf8"),
  readFile(new URL("src/config.js", root), "utf8"),
]);
assert.match(solverSource, /refluxFieldsFromSolverGpu/);
assert.match(solverSource, /area-weighted-2-to-1-gpu-face-flux-reflux/);
assert.match(shader, /fineFlux/);
assert.match(shader, /parentArea/);
assert.match(config, /amrRefluxVelocity/);

const finalized = [];
class CompositeFakeSolver extends FakeSolver {
  async advancePredictorAsync() {}
  async completeExternalProjectionAsync(options) { finalized.push(options); }
}
const projectedBase = new CompositeFakeSolver('projected-base');
const projectedChild = new CompositeFakeSolver('projected-child');
const projector = {
  solveCount: 1, setOptions() {},
  async synchronizeLocalCopies() { return { applied: true, sameLevelHaloCopies: 0 }; },
  async project() { return { converged: true }; },
  async readPcgState() { return { converged: true }; },
};
const projectedCache = { solvers: new Map([['child', { solver: projectedChild }]]), compositePressureProjector: projector };
for (const preserve of [true, false]) {
  projectedBase.options.compositePreserveProjectedVelocity = preserve;
  finalized.length = 0;
  await advanceCompositeAmrGpuResident({
    plan: { adaptive: true, patches: [{ id: 'child', level: 1, haloCells: 2 }] },
    runtimeCache: projectedCache, baseSolver: projectedBase, advanceBaseResident: async () => {},
  });
  assert.equal(finalized.length, 2);
  for (const options of finalized) {
    assert.equal(options.preserveProjectedVelocity, preserve);
    assert.equal(options.applyIbm, false);
  }
}

console.log("GPU-resident coupled AMR scheduling, synchronized primary pressure projection, and face-flux reflux verified.");
