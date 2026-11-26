import { flowToVector } from "./config.js";

export function computeFlowAnalysis(fields, solverOptions, geometryStats = null, surfaceForces = null) {
  const { grid, velocity, pressure, mask } = fields;
  if (!velocity || !mask) {
    return emptyAnalysis();
  }

  const speedStats = computeSpeedStats(grid, velocity, mask);
  const pressureStats = computePressureStats(grid, pressure, mask);
  const forceAvailable = surfaceForces?.valid === true &&
    Number.isFinite(Number(surfaceForces?.coefficients?.cd)) &&
    Number.isFinite(Number(surfaceForces?.coefficients?.cl));
  const force = forceAvailable
    ? surfaceForces.force
    : { x: 0, y: 0, z: 0, boundaryCells: 0, available: false };
  const coefficients = forceAvailable ? surfaceForces.coefficients : null;
  const flow = solverOptions.flow || "+x";

  return {
    speed: speedStats,
    pressure: pressureStats,
    force,
    surfaceForces,
    coefficients,
    coefficientStatus: forceAvailable
      ? {
          available: true,
          reliable: surfaceForces?.reliable === true,
          reason: surfaceForces?.qualityGate?.passed ? null : "surface-force-quality-gate",
        }
      : {
          available: false,
          reliable: false,
          reason: surfaceForces?.reason || "surface-force-integration-unavailable",
        },
    flowVector: flowToVector(flow, solverOptions.inletSpeed || 0),
  };
}

function emptyAnalysis() {
  return {
    speed: { max: 0, mean: 0 },
    pressure: { min: 0, max: 0, mean: 0 },
    force: { x: 0, y: 0, z: 0, boundaryCells: 0, available: false },
    coefficients: null,
    coefficientStatus: { available: false, reliable: false, reason: "field-data-unavailable" },
    flowVector: [0, 0, 0],
  };
}

function computeSpeedStats(grid, velocity, mask) {
  let max = 0;
  let sum = 0;
  let count = 0;
  const total = grid.x * grid.y * grid.z;

  for (let id = 0; id < total; id += 1) {
    if (mask[id] < 0.5) continue;
    const offset = id * 4;
    const u = velocity[offset + 0];
    const v = velocity[offset + 1];
    const w = velocity[offset + 2];
    const speed = Math.sqrt(u * u + v * v + w * w);
    max = Math.max(max, speed);
    sum += speed;
    count += 1;
  }

  return {
    max,
    mean: count > 0 ? sum / count : 0,
  };
}

function computePressureStats(grid, pressure, mask) {
  if (!pressure) {
    return { min: 0, max: 0, mean: 0 };
  }

  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let sum = 0;
  let count = 0;
  const total = grid.x * grid.y * grid.z;

  for (let id = 0; id < total; id += 1) {
    if (mask[id] < 0.5) continue;
    const value = pressure[id];
    min = Math.min(min, value);
    max = Math.max(max, value);
    sum += value;
    count += 1;
  }

  if (count === 0) {
    return { min: 0, max: 0, mean: 0 };
  }

  return { min, max, mean: sum / count };
}

