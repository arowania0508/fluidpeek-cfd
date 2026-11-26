import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  buildCompositeLeafTopology,
  COMPOSITE_EDGE_KINDS,
  COMPOSITE_INVALID_INDEX,
} from "../src/CompositeLeafTopology.js";

function makeSolver(grid, origin, dx) {
  const count = grid.x * grid.y * grid.z;
  return {
    grid,
    domain: {
      origin,
      size: { x: grid.x * dx, y: grid.y * dx, z: grid.z * dx },
      cellSize: dx,
    },
    options: { dx, flow: "+x" },
    currentMask: new Float32Array(count).fill(1),
    currentSdf: new Float32Array(count).fill(dx * 8),
  };
}

const patch = {
  id: "fine-patch",
  parentId: "base",
  level: 1,
  dx: 0.5,
  haloCells: 2,
  grid: { x: 4, y: 4, z: 4 },
  domain: {
    origin: { x: 1, y: 0, z: 0 },
    size: { x: 2, y: 2, z: 2 },
    cellSize: 0.5,
  },
  surfaceBlock: true,
};
const topology = buildCompositeLeafTopology({
  plan: { adaptive: true, patches: [patch] },
  runtimeCache: { solvers: new Map([[patch.id, { solver: makeSolver({ x: 8, y: 8, z: 8 }, { x: 0, y: -1, z: -1 }, 0.5) }]]) },
  baseSolver: makeSolver({ x: 4, y: 2, z: 2 }, { x: 0, y: 0, z: 0 }, 1),
  flow: "+x",
});
const count = topology.cellCount;
const centers = topology.cells.map((cell) => ({
  x: (cell.i + 0.5) * cell.dx,
  y: (cell.j + 0.5) * cell.dx,
  z: (cell.k + 0.5) * cell.dx,
}));
const dirichlet = Uint8Array.from(topology.cells, (cell) => Number(cell.pressureDirichlet));
const velocity = new Float64Array(count * 3);
for (let cell = 0; cell < count; cell += 1) velocity[cell * 3] = 2;

function axisOf(edge) { return edge.meta & 3; }
function orientationOf(edge) { return (edge.meta & 4) !== 0 ? 1 : -1; }
function kindOf(edge) { return (edge.meta >> 3) & 3; }

function buildRhsFaceFlux(cellVelocity, previous = null, skipDirichletRows = false) {
  const flux = previous ? previous.slice() : new Float64Array(topology.edgeCount);
  const rhs = new Float64Array(count);
  for (const cell of topology.cells) {
    const id = cell.globalIndex;
    if (skipDirichletRows && dirichlet[id]) continue;
    let net = 0;
    for (let edgeIndex = topology.edgeOffsets[id]; edgeIndex < topology.edgeOffsets[id + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      const axis = axisOf(edge);
      let faceVelocity = cellVelocity[id * 3 + axis];
      if (kindOf(edge) === COMPOSITE_EDGE_KINDS.INTERIOR && edge.neighbor !== COMPOSITE_INVALID_INDEX) {
        faceVelocity = 0.5 * (faceVelocity + cellVelocity[edge.neighbor * 3 + axis]);
      } else if (kindOf(edge) === COMPOSITE_EDGE_KINDS.SOLID_BOUNDARY) {
        faceVelocity = 0;
      }
      const outwardFlux = orientationOf(edge) * edge.fluxArea * faceVelocity;
      flux[edgeIndex] = outwardFlux;
      net += outwardFlux;
    }
    rhs[id] = dirichlet[id] ? 0 : -net;
  }
  return { flux, rhs };
}

function pressureCorrect(flux, pressure, dt = 0.05) {
  const corrected = flux.slice();
  for (const cell of topology.cells) {
    const id = cell.globalIndex;
    for (let edgeIndex = topology.edgeOffsets[id]; edgeIndex < topology.edgeOffsets[id + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      if (edge.neighbor === COMPOSITE_INVALID_INDEX || !(edge.conductance > 0)) continue;
      corrected[edgeIndex] -= dt * edge.conductance * (pressure[edge.neighbor] - pressure[id]);
    }
  }
  return corrected;
}

function reconstructCellVelocity(flux) {
  const integral = new Float64Array(count * 3);
  const area = new Float64Array(count * 3);
  for (const cell of topology.cells) {
    const id = cell.globalIndex;
    for (let edgeIndex = topology.edgeOffsets[id]; edgeIndex < topology.edgeOffsets[id + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      const axis = axisOf(edge);
      integral[id * 3 + axis] += orientationOf(edge) * flux[edgeIndex];
      area[id * 3 + axis] += edge.fluxArea;
    }
  }
  for (let index = 0; index < integral.length; index += 1) {
    integral[index] /= Math.max(area[index], 1e-30);
  }
  return integral;
}

function pairFluxMismatch(flux) {
  let max = 0;
  let sum = 0;
  let pairs = 0;
  for (const cell of topology.cells) {
    const id = cell.globalIndex;
    for (let edgeIndex = topology.edgeOffsets[id]; edgeIndex < topology.edgeOffsets[id + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      if (edge.neighbor === COMPOSITE_INVALID_INDEX || id >= edge.neighbor) continue;
      const neighbor = topology.cells[edge.neighbor];
      let reverse = -1;
      for (let candidate = topology.edgeOffsets[neighbor.globalIndex]; candidate < topology.edgeOffsets[neighbor.globalIndex + 1]; candidate += 1) {
        if (topology.edges[candidate].neighbor === id) { reverse = candidate; break; }
      }
      assert.notEqual(reverse, -1, "every interior face needs a reverse directed edge");
      const mismatch = Math.abs(flux[edgeIndex] + flux[reverse]);
      max = Math.max(max, mismatch);
      sum += mismatch;
      pairs += 1;
    }
  }
  return { pairs, max, sum };
}

function cellNetFlux(flux) {
  const net = new Float64Array(count);
  for (const cell of topology.cells) {
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      net[cell.globalIndex] += flux[edgeIndex];
    }
  }
  return net;
}

function divergenceMax(flux, onlyActive = false) {
  const net = cellNetFlux(flux);
  let maximum = 0;
  for (const cell of topology.cells) {
    if (onlyActive && dirichlet[cell.globalIndex]) continue;
    const normalized = Math.abs(net[cell.globalIndex]) * cell.dx / (2 * cell.dx ** 3);
    maximum = Math.max(maximum, normalized);
  }
  return maximum;
}

function integratedMomentum(cellVelocity) {
  return topology.cells.reduce((sum, cell) => (
    sum + cell.dx ** 3 * cellVelocity[cell.globalIndex * 3]
  ), 0);
}

function normalizedFluxDrift(next, previous) {
  let errorSquared = 0;
  let referenceSquared = 0;
  for (let edgeIndex = 0; edgeIndex < topology.edgeCount; edgeIndex += 1) {
    errorSquared += (next[edgeIndex] - previous[edgeIndex]) ** 2;
    referenceSquared += previous[edgeIndex] ** 2;
  }
  return Math.sqrt(errorSquared / Math.max(referenceSquared, 1e-30));
}

const dirichletCount = dirichlet.reduce((sum, value) => sum + value, 0);
assert.ok(dirichletCount > 0, "the +X outlet must contain pressure-Dirichlet cells");

// Reproduce the old RHS early-return path for comparison with the fixed shader.
const currentRhs = buildRhsFaceFlux(velocity, null, true);
const currentAfterProjection = pressureCorrect(currentRhs.flux, new Float64Array(count));
const currentProjectedVelocity = reconstructCellVelocity(currentAfterProjection);
const currentNextRhs = buildRhsFaceFlux(currentProjectedVelocity, currentAfterProjection, true);

// Candidate behavior: initialize every face flux, but keep RHS=0 for fixed-pressure rows.
const completeRhs = buildRhsFaceFlux(velocity);
const completeAfterProjection = pressureCorrect(completeRhs.flux, new Float64Array(count));
const completeProjectedVelocity = reconstructCellVelocity(completeAfterProjection);
const completeNextRhs = buildRhsFaceFlux(completeProjectedVelocity, completeAfterProjection, false);
const staleFaceFlux = new Float64Array(topology.edgeCount).fill(3.25);
const currentRhsWithStaleFlux = buildRhsFaceFlux(velocity, staleFaceFlux, true);
const completeRhsWithStaleFlux = buildRhsFaceFlux(velocity, staleFaceFlux, false);

// Prescribed smooth pressure is used only to test that projection applies equal/opposite corrections.
const prescribedPressure = Float64Array.from(topology.cells, (cell) => (
  cell.pressureDirichlet ? 0 : Math.max(0, 4 - (centers[cell.globalIndex].x + 0.5))
));
const currentWithPressure = pressureCorrect(currentRhs.flux, prescribedPressure);
const completeWithPressure = pressureCorrect(completeRhs.flux, prescribedPressure);

const metrics = {
  cells: count,
  dirichletOutletCells: dirichletCount,
  currentRhsPairMismatch: pairFluxMismatch(currentRhs.flux),
  currentStaleRhsPairMismatch: pairFluxMismatch(currentRhsWithStaleFlux.flux),
  currentProjectedPairMismatch: pairFluxMismatch(currentAfterProjection),
  candidateRhsPairMismatch: pairFluxMismatch(completeRhs.flux),
  candidateStaleRhsPairMismatch: pairFluxMismatch(completeRhsWithStaleFlux.flux),
  candidateProjectedPairMismatch: pairFluxMismatch(completeAfterProjection),
  currentProjectedVelocityMomentum: integratedMomentum(currentProjectedVelocity),
  completeProjectedVelocityMomentum: integratedMomentum(completeProjectedVelocity),
  uniformFieldMomentum: integratedMomentum(velocity),
  currentNextRebuiltPairMismatch: pairFluxMismatch(currentNextRhs.flux),
  candidateNextRebuiltPairMismatch: pairFluxMismatch(completeNextRhs.flux),
  currentNextRebuiltFluxDrift: normalizedFluxDrift(currentNextRhs.flux, currentAfterProjection),
  candidateNextRebuiltFluxDrift: normalizedFluxDrift(completeNextRhs.flux, completeAfterProjection),
  currentNextRebuiltLocalDivergence: divergenceMax(currentNextRhs.flux, true),
  currentRetainedLocalDivergence: divergenceMax(currentAfterProjection, true),
  candidateNextRebuiltLocalDivergence: divergenceMax(completeNextRhs.flux, true),
  candidateRetainedLocalDivergence: divergenceMax(completeAfterProjection, true),
  currentPressureCorrectedPairMismatch: pairFluxMismatch(currentWithPressure),
  candidatePressureCorrectedPairMismatch: pairFluxMismatch(completeWithPressure),
  currentGlobalNetFlux: cellNetFlux(currentAfterProjection).reduce((sum, value) => sum + value, 0),
  candidateGlobalNetFlux: cellNetFlux(completeAfterProjection).reduce((sum, value) => sum + value, 0),
};

assert.ok(metrics.currentRhsPairMismatch.max > 1e-3,
  "skipping a Dirichlet RHS row leaves its internal face flux inconsistent with its neighbor");
assert.ok(metrics.currentStaleRhsPairMismatch.max > 1.0,
  "skipping a Dirichlet RHS row leaves stale face-flux values from the prior projection");
assert.ok(metrics.currentProjectedPairMismatch.max > 1e-3,
  "Poisson projection cannot restore the omitted predicted flux on the skipped row");
assert.ok(metrics.candidateRhsPairMismatch.max < 1e-12);
assert.ok(metrics.candidateStaleRhsPairMismatch.max < 1e-12,
  "the RHS pass must overwrite all face fluxes, including values left by an earlier solve");
assert.ok(metrics.candidateProjectedPairMismatch.max < 1e-12);
assert.ok(metrics.currentProjectedVelocityMomentum < metrics.uniformFieldMomentum,
  "the skipped outlet row loses cell-centered momentum during face-to-cell reconstruction");
assert.ok(Math.abs(metrics.completeProjectedVelocityMomentum - metrics.uniformFieldMomentum) < 1e-10);
assert.ok(metrics.currentNextRebuiltLocalDivergence > metrics.currentRetainedLocalDivergence + 1e-3,
  "rebuilding flux from projected cell centers revives active-cell divergence in the no-op predictor case");
assert.ok(metrics.currentNextRebuiltFluxDrift > 1e-3);
assert.ok(metrics.candidateNextRebuiltFluxDrift < 1e-12,
  "retained corrected flux and a no-op predictor must reproduce the same face field");
assert.ok(metrics.currentPressureCorrectedPairMismatch.max > 1e-3);
assert.ok(metrics.candidatePressureCorrectedPairMismatch.max < 1e-12,
  "pressure correction preserves face-pair symmetry only when both RHS rows supplied the same predicted flux");
assert.ok(metrics.candidateNextRebuiltLocalDivergence < 1e-12);
assert.ok(metrics.candidateRetainedLocalDivergence < 1e-12);
assert.ok(Math.abs(metrics.currentGlobalNetFlux) < 1e-10);
assert.ok(Math.abs(metrics.candidateGlobalNetFlux) < 1e-10);

const [rhsShader, projectionShader] = await Promise.all([
  readFile(new URL("../shaders/compositeBuildRhs.wgsl", import.meta.url), "utf8"),
  readFile(new URL("../shaders/compositeProjectVelocity.wgsl", import.meta.url), "utf8"),
]);
assert.match(rhsShader, /let pressureDirichlet = \(cell\.flags & PRESSURE_DIRICHLET\) != 0u;/);
assert.match(rhsShader, /faceFlux\[edgeIndex\] = outwardFlux;/);
assert.match(rhsShader, /if \(pressureDirichlet\) \{\s*rhs\[id\] = 0\.0;/);
assert.doesNotMatch(rhsShader, /if \(\(cell\.flags & PRESSURE_DIRICHLET\) != 0u\) \{\s*rhs\[id\] = 0\.0;\s*return;/);
assert.match(projectionShader, /let predictedFlux = faceFlux\[edgeIndex\]/);
assert.match(projectionShader, /var correctedFlux = predictedFlux/);

console.log(`Composite outlet flux retention metrics: ${JSON.stringify(metrics)}`);
