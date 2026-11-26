import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { computeConservationDiagnostics } from "../src/ConservationDiagnostics.js";
import {
  alignPressureGaugeToParent,
  applyConservativeFluxReflux,
  projectCompositeGrid,
  synchronizeChildInterface,
} from "../src/CompositeGridSolver.js";
import { runOperatorValidationSuite, validateSimulationFields } from "../src/ValidationSuite.js";

function fields(grid, domain, velocityValue = [1, 0, 0]) {
  const count = grid.x * grid.y * grid.z;
  const velocity = new Float32Array(count * 4);
  for (let id = 0; id < count; id += 1) {
    velocity[id * 4] = velocityValue[0];
    velocity[id * 4 + 1] = velocityValue[1];
    velocity[id * 4 + 2] = velocityValue[2];
  }
  return {
    grid,
    domain,
    velocity,
    pressure: new Float32Array(count),
    mask: new Float32Array(count).fill(1),
    sdf: new Float32Array(count).fill(10),
  };
}

const base = fields(
  { x: 4, y: 4, z: 4 },
  { origin: { x: 0, y: 0, z: 0 }, size: { x: 4, y: 4, z: 4 }, cellSize: 1 },
);
const balance = computeConservationDiagnostics(base, { density: 1.2, flow: "+x" });
assert.equal(balance.valid, true);
assert.ok(Math.abs(balance.massIn - 19.2) < 1e-6);
assert.ok(Math.abs(balance.massOut - 19.2) < 1e-6);
assert.ok(balance.relativeMassImbalance < 1e-12);
assert.ok(balance.divergenceL2 < 1e-12);

const child = fields(
  { x: 4, y: 4, z: 4 },
  { origin: { x: 1, y: 1, z: 1 }, size: { x: 2, y: 2, z: 2 }, cellSize: 0.5 },
  [2, 0.25, -0.5],
);
const reflux = applyConservativeFluxReflux(child, base);
assert.equal(reflux.applied, true);
assert.ok(reflux.correctedFaces >= 24);
assert.ok(reflux.mismatchBefore > 0);
assert.ok(reflux.mismatchAfter < 1e-7);
assert.equal(reflux.conservative, true);
assert.equal(reflux.persistentBytesPerCell, 0);

const gaugeParent = fields(
  { x: 6, y: 6, z: 6 },
  { origin: { x: 0, y: 0, z: 0 }, size: { x: 6, y: 6, z: 6 }, cellSize: 1 },
  [1, 0, 0],
);
const gaugeChild = fields(
  { x: 8, y: 8, z: 8 },
  { origin: { x: 1, y: 1, z: 1 }, size: { x: 4, y: 4, z: 4 }, cellSize: 0.5 },
  [5, 0, 0],
);
gaugeChild.pressure.fill(25);
const gauge = alignPressureGaugeToParent(gaugeChild, gaugeParent, { widthCells: 3 });
assert.equal(gauge.applied, true);
assert.ok(Math.abs(gauge.offset - 25) < 1e-6);
assert.ok(gaugeChild.pressure.every((value) => Math.abs(value) < 1e-6));
const interfaceSync = synchronizeChildInterface(gaugeChild, gaugeParent, { widthCells: 3 });
assert.equal(interfaceSync.applied, true);
assert.ok(interfaceSync.velocityMismatchAfterL2 < interfaceSync.velocityMismatchBeforeL2);
assert.ok(Math.abs(gaugeChild.velocity[0] - 1) < 1e-6);

for (let k = 0; k < base.grid.z; k += 1) {
  for (let j = 0; j < base.grid.y; j += 1) {
    for (let i = 0; i < base.grid.x; i += 1) {
      const id = i + base.grid.x * (j + base.grid.y * k);
      base.velocity[id * 4] += i * 0.08;
    }
  }
}
const projection = projectCompositeGrid([
  { id: "base", parentId: null, level: 0, fields: base },
  { id: "child", parentId: "base", level: 1, fields: child },
], { dt: 0.02, cycles: 2, smoothingIterations: 12 });
assert.equal(projection.applied, true);
assert.equal(projection.cycles, 2);
assert.equal(projection.persistentBytesPerCell, 0);
assert.ok(projection.peakTransientBytes <= child.pressure.length * 8);
assert.ok(projection.reflux.some((entry) => entry.applied));
assert.ok(projection.interfaceSynchronization.some((entry) => entry.applied));
assert.equal(typeof projection.conservationAccepted, "boolean");

const suite = runOperatorValidationSuite({ resolution: 20 });
assert.equal(suite.passed, true, JSON.stringify(suite, null, 2));
assert.equal(suite.cases.length, 4);
const runtime = validateSimulationFields(base, {
  flow: "+x",
  validationMassTolerance: 10,
  validationDivergenceTolerance: 10,
});
assert.equal(runtime.finite, true);

const root = new URL("../", import.meta.url);
const [divergenceShader, pressureShader, adaptiveSolver] = await Promise.all([
  readFile(new URL("shaders/divergence.wgsl", root), "utf8"),
  readFile(new URL("shaders/jacobiPressure.wgsl", root), "utf8"),
  readFile(new URL("src/StaticAdaptiveRefinementSolver.js", root), "utf8"),
]);
assert.match(divergenceShader, /max\(centerFraction, 0\.125\)/);
assert.match(pressureShader, /max\(diagonal, 0\.125\)/);
assert.match(adaptiveSolver, /conservativeCompositeProjection:\s*!collectResidentOnly/);
assert.match(adaptiveSolver, /final-cpu-reprojection-would-overwrite-the-converged-gpu-state/);
assert.match(adaptiveSolver, /projectCompositeGrid/);

console.log("Conservative AMR reflux, composite projection, cut-cell stabilization, conservation diagnostics, and validation suite verified.");
