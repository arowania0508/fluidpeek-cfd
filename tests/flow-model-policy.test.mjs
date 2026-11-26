import assert from "node:assert/strict";
import {
  flowModelDisplayName,
  selectAutomaticFlowModel,
} from "../src/FlowModelPolicy.js";

const steady = selectAutomaticFlowModel({
  analysisMode: "steady",
  allocatedCells: 4_000_000,
  wakeRefinement: true,
  wakeBlockCount: 8,
  characteristicLength: 1,
  finestCellSize: 0.01,
});
assert.equal(steady.model, "sst-rans");
assert.equal(steady.lesEligible, false);
assert.equal(steady.displayName, "k-omega SST RANS");

const ordinaryUnsteady = selectAutomaticFlowModel({
  analysisMode: "unsteady",
  allocatedCells: 750_000,
  wakeRefinement: true,
  wakeBlockCount: 4,
  wakeCells: 100_000,
  characteristicLength: 1,
  finestCellSize: 0.01,
  cflTarget: 0.6,
});
assert.equal(ordinaryUnsteady.model, "sst-urans");
assert.ok(ordinaryUnsteady.unmetLesRequirements.includes("cellBudget"));

const resolvedWake = selectAutomaticFlowModel({
  analysisMode: "unsteady",
  allocatedCells: 1_250_000,
  wakeRefinement: true,
  wakeBlockCount: 6,
  wakeCells: 260_000,
  characteristicLength: 1.2,
  finestCellSize: 0.02,
  cflTarget: 0.6,
  estimatedGpuBytes: 165_000_000,
  availableGpuBytes: 300_000_000,
});
assert.equal(resolvedWake.model, "wale");
assert.equal(resolvedWake.lesModel, "wale");
assert.equal(resolvedWake.lesEligible, true);
assert.deepEqual(resolvedWake.unmetLesRequirements, []);

const noWake = selectAutomaticFlowModel({
  analysisMode: "unsteady",
  allocatedCells: 2_000_000,
  wakeRefinement: false,
  characteristicLength: 1,
  finestCellSize: 0.01,
  cflTarget: 0.5,
});
assert.equal(noWake.model, "sst-urans");
assert.ok(noWake.unmetLesRequirements.includes("wakeMesh"));

const memoryLimited = selectAutomaticFlowModel({
  analysisMode: "unsteady",
  allocatedCells: 1_500_000,
  wakeRefinement: true,
  wakeBlockCount: 3,
  characteristicLength: 1,
  finestCellSize: 0.01,
  cflTarget: 0.5,
  estimatedGpuBytes: 200_000_000,
  availableGpuBytes: 210_000_000,
});
assert.equal(memoryLimited.model, "sst-urans");
assert.ok(memoryLimited.unmetLesRequirements.includes("memoryHeadroom"));
assert.equal(flowModelDisplayName("sst-urans"), "k-omega SST URANS");

console.log("flow-model-policy.test.mjs passed");

