import assert from "node:assert/strict";
import {
  finalizeAutomaticCartesianPlan,
  validateTwoToOneBalance,
} from "../src/AutomaticCartesianMesher.js";

const base = {
  grid: { x: 32, y: 24, z: 16 },
  dx: 0.1,
  cellCount: 32 * 24 * 16,
  domain: {
    origin: { x: 0, y: 0, z: 0 },
    center: { x: 1.6, y: 1.2, z: 0.8 },
    size: { x: 3.2, y: 2.4, z: 1.6 },
    cellSize: 0.1,
    unit: "m",
  },
};
const child = {
  id: "adaptive-L1-000",
  parentId: "adaptive-base",
  level: 1,
  ratioToParent: 2,
  dx: 0.05,
  grid: { x: 16, y: 16, z: 16 },
  domain: {
    origin: { x: 0.8, y: 0.6, z: 0.4 },
    center: { x: 1.2, y: 1.0, z: 0.8 },
    size: { x: 0.8, y: 0.8, z: 0.8 },
    cellSize: 0.05,
    unit: "m",
  },
  focus: "surface+near-wake",
};

const plan = finalizeAutomaticCartesianPlan({
  adaptive: true,
  method: "test",
  budgetCells: 250000,
  allocatedCells: base.cellCount + child.grid.x * child.grid.y * child.grid.z,
  base,
  patches: [child],
});

assert.equal(plan.topology.balance.valid, true);
assert.equal(plan.topology.levelCount, 2);
assert.ok(plan.topology.blockCount > 2);
assert.equal(plan.topology.blocks[0].morton.length, 16);
assert.ok(plan.topology.blocks.every((block) => block.coreCellCount <= 16 ** 3));
assert.equal(plan.memoryModel.persistentBytesPerAllocatedCell, 132);
assert.equal(plan.memoryModel.estimatedPersistentBytes, plan.allocatedCells * 132);
assert.equal(plan.memoryModel.compositeProjectionPersistentBytesPerCell, 456);
assert.equal(plan.memoryModel.compositeProjectionDirectedFacesPerLeaf, 9);
assert.equal(plan.memoryModel.compositeProjectionMappingBytesPerAllocatedCell, 8);
assert.equal(
  plan.memoryModel.estimatedCompositeProjectionBytes,
  plan.effectiveLeafCells * 456 + plan.allocatedCells * 8,
);
assert.equal(
  plan.memoryModel.estimatedTotalPersistentBytes,
  plan.memoryModel.estimatedPersistentBytes + plan.memoryModel.estimatedCompositeProjectionBytes,
);
assert.equal(plan.estimatedGpuBytes, plan.memoryModel.estimatedTotalPersistentBytes);
assert.equal(plan.memoryModel.transportedTurbulencePersistentBytesPerCell, 32);
assert.equal(plan.memoryModel.wallModelPersistentBytesPerCell, 0);
assert.equal(plan.memoryModel.restrictionPersistentBytesPerCell, 0);
assert.deepEqual([...plan.topology.blocks].sort((a, b) => (
  a.level - b.level || a.morton.localeCompare(b.morton)
)), plan.topology.blocks);

const sibling = {
  ...child,
  id: "adaptive-L1-001",
  domain: {
    ...child.domain,
    origin: { x: 1.6, y: 0.6, z: 0.4 },
    center: { x: 2.0, y: 1.0, z: 0.8 },
  },
};
const multiBlock = finalizeAutomaticCartesianPlan({
  adaptive: true,
  method: "test-multiblock",
  budgetCells: 250000,
  allocatedCells: base.cellCount + 2 * child.grid.x * child.grid.y * child.grid.z,
  base,
  patches: [child, sibling],
});
assert.equal(multiBlock.topology.levelCount, 2);
assert.equal(multiBlock.topology.patchCount, 2);
assert.equal(multiBlock.topology.balance.valid, true);
assert.equal(new Set(multiBlock.topology.levels.slice(1).map((level) => level.level)).size, 1);

const invalid = validateTwoToOneBalance([
  plan.topology.levels[0],
  { ...plan.topology.levels[1], level: 2, dx: 0.025 },
]);
assert.equal(invalid.valid, false);
assert.match(invalid.issues.join(" "), /not 2:1/);

console.log("Validated Cartesian AMR topology, 2:1 balance, and zero-storage accuracy features.");
