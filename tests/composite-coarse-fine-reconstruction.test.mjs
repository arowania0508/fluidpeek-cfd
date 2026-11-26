import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  buildCompositeLeafTopology,
  COMPOSITE_EDGE_KINDS,
  COMPOSITE_INVALID_INDEX,
} from "../src/CompositeLeafTopology.js";

// Historical reconstruction reference on the production topology; not a GPU flow run.
const dt = 0.05;
const referenceSpeed = 2;

function makeSolver(grid, origin, dx) {
  const count = grid.x * grid.y * grid.z;
  return {
    grid: { ...grid },
    domain: {
      origin: { ...origin },
      size: { x: grid.x * dx, y: grid.y * dx, z: grid.z * dx },
      cellSize: dx,
    },
    options: { dx, flow: "+x" },
    currentMask: new Float32Array(count).fill(1),
    currentSdf: new Float32Array(count).fill(dx * 8),
  };
}

const baseSolver = makeSolver(
  { x: 4, y: 2, z: 2 },
  { x: 0, y: 0, z: 0 },
  1,
);
const childSolver = makeSolver(
  { x: 8, y: 8, z: 8 },
  { x: 0, y: -1, z: -1 },
  0.5,
);
const patch = {
  id: "synthetic-fine-patch",
  parentId: "adaptive-base",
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
  runtimeCache: { solvers: new Map([[patch.id, { solver: childSolver }]]) },
  baseSolver,
  flow: "+x",
});

const cellCount = topology.cellCount;
const velocity = new Float64Array(cellCount * 3);
const cellCenters = topology.cells.map((cell) => ({
  x: (cell.i + 0.5) * cell.dx,
  y: (cell.j + 0.5) * cell.dx,
  z: (cell.k + 0.5) * cell.dx,
}));

// This field is divergence-free: u_x varies only in tangential directions.
function exactVelocity(point) {
  return [1 + 0.23 * point.y ** 2 + 0.11 * point.z, 0, 0];
}

for (const cell of topology.cells) {
  const value = exactVelocity(cellCenters[cell.globalIndex]);
  velocity.set(value, cell.globalIndex * 3);
}

function axisOf(edge) {
  return edge.meta & 3;
}

function orientationOf(edge) {
  return (edge.meta & 4) !== 0 ? 1 : -1;
}

function kindOf(edge) {
  return (edge.meta >> 3) & 3;
}

function component(values, cellId, axis) {
  return values[cellId * 3 + axis];
}

function buildFaceFluxes(cellVelocity) {
  const fluxes = new Float64Array(topology.edgeCount);
  for (const cell of topology.cells) {
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      const axis = axisOf(edge);
      let faceVelocity = component(cellVelocity, cell.globalIndex, axis);
      if (kindOf(edge) === COMPOSITE_EDGE_KINDS.INTERIOR && edge.neighbor !== COMPOSITE_INVALID_INDEX) {
        faceVelocity = 0.5 * (faceVelocity + component(cellVelocity, edge.neighbor, axis));
      } else if (kindOf(edge) === COMPOSITE_EDGE_KINDS.SOLID_BOUNDARY) {
        faceVelocity = 0;
      }
      fluxes[edgeIndex] = orientationOf(edge) * edge.fluxArea * faceVelocity;
    }
  }
  return fluxes;
}

function cellNetFluxes(fluxes) {
  const net = new Float64Array(cellCount);
  for (const cell of topology.cells) {
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      net[cell.globalIndex] += fluxes[edgeIndex];
    }
  }
  return net;
}

function solvePinnedCompositePoisson(rhs, gaugeCell) {
  const activeIds = topology.cells
    .map((cell) => cell.globalIndex)
    .filter((id) => id !== gaugeCell);
  const slot = new Int32Array(cellCount).fill(-1);
  activeIds.forEach((id, index) => { slot[id] = index; });
  const count = activeIds.length;
  const diagonal = new Float64Array(count);
  for (const cell of topology.cells) {
    const row = slot[cell.globalIndex];
    if (row < 0) continue;
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      if (kindOf(edge) === COMPOSITE_EDGE_KINDS.INTERIOR && edge.neighbor !== COMPOSITE_INVALID_INDEX) {
        diagonal[row] += edge.conductance;
      }
    }
  }
  const apply = (input) => {
    const output = new Float64Array(count);
    for (const cell of topology.cells) {
      const row = slot[cell.globalIndex];
      if (row < 0) continue;
      let value = diagonal[row] * input[row];
      for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
        const edge = topology.edges[edgeIndex];
        if (kindOf(edge) !== COMPOSITE_EDGE_KINDS.INTERIOR || edge.neighbor === COMPOSITE_INVALID_INDEX) continue;
        const neighborSlot = slot[edge.neighbor];
        if (neighborSlot >= 0) value -= edge.conductance * input[neighborSlot];
      }
      output[row] = value;
    }
    return output;
  };
  const dot = (left, right) => left.reduce((sum, value, index) => sum + value * right[index], 0);
  const x = new Float64Array(count);
  const b = Float64Array.from(activeIds, (id) => rhs[id]);
  const r = b.slice();
  const z = Float64Array.from(r, (value, index) => value / Math.max(diagonal[index], 1e-30));
  const direction = z.slice();
  let rz = dot(r, z);
  const initialResidual = Math.sqrt(dot(r, r));
  const tolerance = Math.max(1e-13, initialResidual * 1e-12);
  let iterations = 0;
  for (; iterations < count * 4 && Math.sqrt(dot(r, r)) > tolerance; iterations += 1) {
    const applied = apply(direction);
    const denominator = dot(direction, applied);
    assert.ok(denominator > 0, "pinned composite Poisson matrix must be positive definite");
    const alpha = rz / denominator;
    for (let index = 0; index < count; index += 1) {
      x[index] += alpha * direction[index];
      r[index] -= alpha * applied[index];
    }
    const nextZ = Float64Array.from(r, (value, index) => value / Math.max(diagonal[index], 1e-30));
    const nextRz = dot(r, nextZ);
    const beta = nextRz / Math.max(rz, 1e-300);
    for (let index = 0; index < count; index += 1) direction[index] = nextZ[index] + beta * direction[index];
    z.set(nextZ);
    rz = nextRz;
  }
  const solution = new Float64Array(cellCount);
  activeIds.forEach((id, index) => { solution[id] = x[index]; });
  const residual = apply(x).map((value, index) => value - b[index]);
  return {
    pressure: solution,
    iterations,
    relativeResidual: Math.sqrt(dot(residual, residual)) / Math.max(initialResidual, 1e-30),
  };
}

function reconstructCellVelocity(fluxes) {
  const integrals = new Float64Array(cellCount * 3);
  const areas = new Float64Array(cellCount * 3);
  for (const cell of topology.cells) {
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      const axis = axisOf(edge);
      integrals[cell.globalIndex * 3 + axis] += orientationOf(edge) * fluxes[edgeIndex];
      areas[cell.globalIndex * 3 + axis] += edge.fluxArea;
    }
  }
  const reconstructed = new Float64Array(cellCount * 3);
  for (let index = 0; index < reconstructed.length; index += 1) {
    reconstructed[index] = integrals[index] / Math.max(areas[index], 1e-30);
  }
  return reconstructed;
}

function correctFaceFluxes(preFluxes, cellPressure) {
  const corrected = preFluxes.slice();
  for (const cell of topology.cells) {
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      if (edge.neighbor === COMPOSITE_INVALID_INDEX || !(edge.conductance > 0)) continue;
      corrected[edgeIndex] -= dt * edge.conductance * (cellPressure[edge.neighbor] - cellPressure[cell.globalIndex]);
    }
  }
  return corrected;
}

function summarizeInterfaceFluxes(actual, expected) {
  let sumErrorSquared = 0;
  let sumReferenceSquared = 0;
  let maximumNormalizedError = 0;
  let pairs = 0;
  for (const cell of topology.cells) {
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      if (edge.neighbor === COMPOSITE_INVALID_INDEX || cell.globalIndex >= edge.neighbor) continue;
      const neighbor = topology.cells[edge.neighbor];
      if (cell.level === neighbor.level) continue;
      pairs += 1;
      const scale = Math.max(referenceSpeed * edge.fluxArea, 1e-30);
      const error = actual[edgeIndex] - (expected ? expected[edgeIndex] : 0);
      sumErrorSquared += error * error;
      sumReferenceSquared += scale * scale;
      maximumNormalizedError = Math.max(maximumNormalizedError, Math.abs(error) / scale);
    }
  }
  return {
    directedPairs: pairs,
    rmsNormalizedError: Math.sqrt(sumErrorSquared / Math.max(sumReferenceSquared, 1e-30)),
    maximumNormalizedError,
  };
}

function exactXFaceFlux(edge, fineCell) {
  const center = cellCenters[fineCell.globalIndex];
  const subfaceVariance = fineCell.dx ** 2 / 12;
  const averageVelocity = 1 + 0.23 * (center.y ** 2 + subfaceVariance) + 0.11 * center.z;
  return orientationOf(edge) * edge.fluxArea * averageVelocity;
}

function coarseFineInterpolationError(fluxes) {
  let errorSquared = 0;
  let referenceSquared = 0;
  let maximumNormalizedError = 0;
  let xNormalFaces = 0;
  for (const cell of topology.cells) {
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      if (edge.neighbor === COMPOSITE_INVALID_INDEX || cell.globalIndex >= edge.neighbor) continue;
      const neighbor = topology.cells[edge.neighbor];
      if (cell.level === neighbor.level || axisOf(edge) !== 0) continue;
      const fineCell = cell.level > neighbor.level ? cell : neighbor;
      const exactFlux = exactXFaceFlux(edge, fineCell);
      const error = fluxes[edgeIndex] - exactFlux;
      const scale = Math.max(Math.abs(exactFlux), referenceSpeed * edge.fluxArea * 1e-6);
      errorSquared += error * error;
      referenceSquared += scale * scale;
      maximumNormalizedError = Math.max(maximumNormalizedError, Math.abs(error) / scale);
      xNormalFaces += 1;
    }
  }
  return {
    xNormalFaces,
    rmsNormalizedError: Math.sqrt(errorSquared / Math.max(referenceSquared, 1e-30)),
    maximumNormalizedError,
  };
}

function compareNormalInterpolationWeights() {
  let arithmeticErrorSquared = 0;
  let weightedErrorSquared = 0;
  let exactSquared = 0;
  let samples = 0;
  for (const cell of topology.cells) {
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      if (edge.neighbor === COMPOSITE_INVALID_INDEX || cell.globalIndex >= edge.neighbor || axisOf(edge) !== 0) continue;
      const neighbor = topology.cells[edge.neighbor];
      if (cell.level === neighbor.level) continue;
      const coarse = cell.level < neighbor.level ? cell : neighbor;
      const fine = cell.level > neighbor.level ? cell : neighbor;
      const coarseX = cellCenters[coarse.globalIndex].x;
      const fineX = cellCenters[fine.globalIndex].x;
      const faceX = cellCenters[cell.globalIndex].x + orientationOf(edge) * cell.dx * 0.5;
      const coarseValue = 1 + 0.37 * coarseX;
      const fineValue = 1 + 0.37 * fineX;
      const exact = 1 + 0.37 * faceX;
      const coarseWeight = fine.dx / (coarse.dx + fine.dx);
      const weighted = coarseWeight * coarseValue + (1 - coarseWeight) * fineValue;
      arithmeticErrorSquared += (0.5 * (coarseValue + fineValue) - exact) ** 2;
      weightedErrorSquared += (weighted - exact) ** 2;
      exactSquared += exact ** 2;
      samples += 1;
    }
  }
  return {
    samples,
    arithmeticRelativeRms: Math.sqrt(arithmeticErrorSquared / Math.max(exactSquared, 1e-30)),
    distanceWeightedRelativeRms: Math.sqrt(weightedErrorSquared / Math.max(exactSquared, 1e-30)),
  };
}

function interfaceAdjacentDivergence(fluxes) {
  const net = cellNetFluxes(fluxes);
  const ids = new Set();
  for (const cell of topology.cells) {
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      if (edge.neighbor === COMPOSITE_INVALID_INDEX) continue;
      if (cell.level !== topology.cells[edge.neighbor].level) {
        ids.add(cell.globalIndex);
        ids.add(edge.neighbor);
      }
    }
  }
  let maximum = 0;
  let rmsSquared = 0;
  for (const id of ids) {
    const cell = topology.cells[id];
    const normalized = net[id] / (cell.dx ** 3) * cell.dx / referenceSpeed;
    maximum = Math.max(maximum, Math.abs(normalized));
    rmsSquared += normalized * normalized;
  }
  return { adjacentCells: ids.size, maximumNormalized: maximum, rmsNormalized: Math.sqrt(rmsSquared / Math.max(1, ids.size)) };
}

function globalNetFlux(fluxes) {
  return cellNetFluxes(fluxes).reduce((sum, value) => sum + value, 0);
}

function integratedCellMomentum(cellVelocity) {
  return topology.cells.reduce((sum, cell) => (
    sum + cell.dx ** 3 * component(cellVelocity, cell.globalIndex, 0)
  ), 0);
}

function integratedFaceMomentum(fluxes) {
  let momentum = 0;
  for (const cell of topology.cells) {
    for (let edgeIndex = topology.edgeOffsets[cell.globalIndex]; edgeIndex < topology.edgeOffsets[cell.globalIndex + 1]; edgeIndex += 1) {
      const edge = topology.edges[edgeIndex];
      if (axisOf(edge) !== 0) continue;
      if (edge.neighbor !== COMPOSITE_INVALID_INDEX) {
        if (cell.globalIndex >= edge.neighbor) continue;
        const neighbor = topology.cells[edge.neighbor];
        const centerDistance = 0.5 * (cell.dx + neighbor.dx);
        momentum += centerDistance * orientationOf(edge) * fluxes[edgeIndex];
      } else if (kindOf(edge) === COMPOSITE_EDGE_KINDS.DOMAIN_BOUNDARY) {
        momentum += 0.5 * cell.dx * orientationOf(edge) * fluxes[edgeIndex];
      }
    }
  }
  return momentum;
}

const preProjectionFlux = buildFaceFluxes(velocity);
const preProjectionNet = cellNetFluxes(preProjectionFlux);
const gaugeCell = topology.cells[0].globalIndex;
const rhs = Float64Array.from(preProjectionNet, (net) => -net / dt);
rhs[gaugeCell] = 0;
const pressureSolve = solvePinnedCompositePoisson(rhs, gaugeCell);
const correctedFlux = correctFaceFluxes(preProjectionFlux, pressureSolve.pressure);
const projectedVelocity = reconstructCellVelocity(correctedFlux);
const rebuiltFlux = buildFaceFluxes(projectedVelocity);

const preDivergence = interfaceAdjacentDivergence(preProjectionFlux);
const projectedDivergence = interfaceAdjacentDivergence(correctedFlux);
const rebuiltDivergence = interfaceAdjacentDivergence(rebuiltFlux);
const projectionFluxDrift = summarizeInterfaceFluxes(correctedFlux, preProjectionFlux);
const reconstructionFluxDrift = summarizeInterfaceFluxes(rebuiltFlux, correctedFlux);
const projectionMomentum = integratedCellMomentum(projectedVelocity);
const representedMomentum = integratedFaceMomentum(correctedFlux);
const rebuiltMomentum = integratedFaceMomentum(rebuiltFlux);
const metrics = {
  cells: cellCount,
  coarseFineDirectedEdges: topology.diagnostics.coarseFineDirectedEdges,
  inputGlobalNetFlux: globalNetFlux(preProjectionFlux),
  correctedGlobalNetFlux: globalNetFlux(correctedFlux),
  rebuiltGlobalNetFlux: globalNetFlux(rebuiltFlux),
  inputInterfaceDivergence: preDivergence,
  postPoissonInterfaceDivergence: projectedDivergence,
  postCellReconstructionInterfaceDivergence: rebuiltDivergence,
  poisson: {
    iterations: pressureSolve.iterations,
    relativeResidual: pressureSolve.relativeResidual,
  },
  correctedVsInputInterfaceFlux: projectionFluxDrift,
  rebuiltVsCorrectedInterfaceFlux: reconstructionFluxDrift,
  initialCoarseFineInterpolationError: coarseFineInterpolationError(preProjectionFlux),
  rebuiltCoarseFineInterpolationError: coarseFineInterpolationError(rebuiltFlux),
  normalInterpolationWeights: compareNormalInterpolationWeights(),
  momentum: {
    preProjectionCellIntegral: integratedCellMomentum(velocity),
    postProjectionCellIntegral: projectionMomentum,
    correctedFluxRepresentation: representedMomentum,
    reconstructionIdentityError: projectionMomentum - representedMomentum,
    nextPredictorFaceRebuildDelta: rebuiltMomentum - representedMomentum,
    normalizedNextPredictorFaceRebuildDelta:
      (rebuiltMomentum - representedMomentum) / Math.max(referenceSpeed * topology.cells.reduce((sum, cell) => sum + cell.dx ** 3, 0), 1e-30),
  },
};

assert.equal(topology.diagnostics.topologyHoles, 0);
assert.equal(topology.diagnostics.asymmetricEdges, 0);
assert.ok(metrics.coarseFineDirectedEdges > 0);
assert.ok(Math.abs(metrics.inputGlobalNetFlux) < 1e-10, "synthetic divergence-free field must have zero global boundary imbalance");
assert.ok(Math.abs(metrics.correctedGlobalNetFlux) < 1e-10);
assert.ok(Math.abs(metrics.rebuiltGlobalNetFlux) < 1e-10,
  "shared internal face fluxes must not create a global mass imbalance");
assert.ok(metrics.initialCoarseFineInterpolationError.xNormalFaces > 0);
assert.ok(metrics.initialCoarseFineInterpolationError.maximumNormalizedError > 1e-5,
  "arithmetic center averaging must differ from the analytic subface-average velocity on a nonuniform 2:1 interface");
assert.ok(metrics.normalInterpolationWeights.arithmeticRelativeRms > 1e-4);
assert.ok(metrics.normalInterpolationWeights.distanceWeightedRelativeRms < 1e-12,
  "distance-weighted interpolation must reproduce a linear velocity along the coarse-fine normal");
assert.ok(pressureSolve.relativeResidual < 1e-9, "composite Poisson reference solve must converge");
assert.ok(projectedDivergence.maximumNormalized < 1e-8, "Poisson correction must remove interface-local divergence");
assert.ok(reconstructionFluxDrift.maximumNormalizedError > 1e-5, "cell-centered reconstruction must expose subface flux loss if present");
assert.ok(rebuiltDivergence.maximumNormalized > projectedDivergence.maximumNormalized + 1e-7,
  "rebuilding interface fluxes from cell centers must be measurably less divergence-free");
assert.ok(Math.abs(metrics.momentum.reconstructionIdentityError) < 1e-10,
  "cell-center reconstruction must conserve the integrated momentum represented by its corrected face fluxes");

const [rhsShader, projectionShader] = await Promise.all([
  readFile(new URL("../shaders/compositeBuildRhs.wgsl", import.meta.url), "utf8"),
  readFile(new URL("../shaders/compositeProjectVelocity.wgsl", import.meta.url), "utf8"),
]);
assert.match(rhsShader, /faceVelocity = 0\.5 \* \(faceVelocity \+ component\(velocity\[edge\.neighbor\]\.xyz, axis\)\)/);
assert.match(projectionShader, /correctedFlux -= params\.numbers\.x \* edge\.conductance/);
assert.match(projectionShader, /velocityIntegral\.x \/ max\(area\.x/);
assert.match(projectionShader, /correctedFlux - predictedFlux/);
assert.match(projectionShader, /velocity\[id\]\.xyz \+ projectedVelocity/);

console.log(`Composite 2:1 coarse/fine reconstruction metrics: ${JSON.stringify(metrics)}`);
