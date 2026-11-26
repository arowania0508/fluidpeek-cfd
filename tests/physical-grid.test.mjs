import assert from "node:assert/strict";
import {
  createPhysicalCartesianGrid,
  lengthUnitScale,
} from "../src/PhysicalGrid.js";

assert.equal(lengthUnitScale("m"), 1);
assert.equal(lengthUnitScale("cm"), 0.01);
assert.equal(lengthUnitScale("mm"), 0.001);

const mesh = createPhysicalCartesianGrid({
  domain: {
    center: { x: 0.2, y: 0, z: 0 },
    size: { x: 1.6, y: 0.8, z: 0.4 },
  },
  objectSize: { x: 0.2, y: 0.08, z: 0.04 },
  targetCells: 100000,
  maxCells: 140000,
});

assert.equal(mesh.grid.x % 8, 0);
assert.equal(mesh.grid.y % 4, 0);
assert.equal(mesh.grid.z % 4, 0);
assert.ok(mesh.cellCount <= 140000);
assert.ok(mesh.domain.size.x >= 1.6);
assert.ok(mesh.domain.size.y >= 0.8);
assert.ok(mesh.domain.size.z >= 0.4);
assert.ok(Math.abs(mesh.domain.size.x / mesh.grid.x - mesh.dx) < 1e-12);
assert.ok(Math.abs(mesh.domain.size.y / mesh.grid.y - mesh.dx) < 1e-12);
assert.ok(Math.abs(mesh.domain.size.z / mesh.grid.z - mesh.dx) < 1e-12);
assert.ok(mesh.quality.characteristicCells > 0);

console.log(JSON.stringify(mesh));
