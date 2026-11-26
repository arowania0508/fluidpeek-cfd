import assert from "node:assert/strict";
import {
  assignBlocksToWorkers,
  createBlockDecomposition,
  decompositionSummary,
  extractPatchField,
} from "../src/distributed/BlockDecomposer.js";

const grid = { x: 48, y: 32, z: 20 };
const decomposition = createBlockDecomposition(grid, {
  targetCoreCells: 6000,
  haloCells: 2,
  focusBounds: {
    min: { x: 16, y: 10, z: 6 },
    max: { x: 32, y: 22, z: 14 },
  },
});

assert.ok(decomposition.blockCount > 1);
assert.equal(decomposition.totalCoreCells, grid.x * grid.y * grid.z);
assert.ok(decomposition.totalStorageCells > decomposition.totalCoreCells);
for (const block of decomposition.blocks) {
  assert.ok(block.storage.min.x <= block.core.min.x);
  assert.ok(block.storage.max.x >= block.core.max.x);
  assert.ok(block.neighbors.length > 0);
}

const assignments = assignBlocksToWorkers(decomposition, [
  { id: "slow", capacity: 1 },
  { id: "fast", capacity: 2 },
]);
assert.equal(assignments.length, 2);
assert.equal(
  assignments.reduce((sum, worker) => sum + worker.blockIds.length, 0),
  decomposition.blockCount,
);

const scalar = new Float32Array(grid.x * grid.y * grid.z);
for (let i = 0; i < scalar.length; i += 1) scalar[i] = i;
const first = decomposition.blocks[0];
const extracted = extractPatchField(scalar, grid, first, 1);
assert.equal(extracted.length, first.storageCellCount);
assert.equal(
  extracted[0],
  first.storage.min.x + grid.x * (first.storage.min.y + grid.y * first.storage.min.z),
);

const summary = decompositionSummary(decomposition);
assert.equal(summary.blockCount, decomposition.blockCount);
assert.ok(summary.overlapRatio > 1);

console.log(JSON.stringify(summary, null, 2));
