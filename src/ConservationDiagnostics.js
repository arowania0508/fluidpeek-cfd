import { flowAxisIndex, flowSignPositive } from "./config.js";

const AXES = ["x", "y", "z"];

export function sdfFluidFraction(phi, dx) {
  if (!Number.isFinite(phi)) return 1;
  const halfDiagonal = 0.8660254037844386 * Math.max(dx, 1e-12);
  const t = clamp(0.5 + phi / (2 * halfDiagonal), 0, 1);
  return t * t * (3 - 2 * t);
}

export function computeConservationDiagnostics(fields, {
  density = 1,
  flow = "+x",
  minimumVolumeFraction = 0.125,
} = {}) {
  if (!fields?.grid || !fields?.velocity || !fields?.domain) {
    return { valid: false, reason: "fields-unavailable" };
  }
  const grid = fields.grid;
  const dx = Math.max(Number(fields.domain.cellSize) || 1, 1e-12);
  const rho = Math.max(Number(density) || 1, 1e-12);
  const axis = flowAxisIndex(flow);
  const positive = flowSignPositive(flow) === 1;
  const inletSide = positive ? 0 : 1;
  const outletSide = positive ? 1 : 0;
  const boundaryFluxes = [];
  for (let boundaryAxis = 0; boundaryAxis < 3; boundaryAxis += 1) {
    for (let side = 0; side < 2; side += 1) {
      boundaryFluxes.push(integrateBoundary(fields, boundaryAxis, side, rho, dx));
    }
  }
  const inlet = boundaryFluxes.find((entry) => entry.axis === axis && entry.side === inletSide);
  const outlet = boundaryFluxes.find((entry) => entry.axis === axis && entry.side === outletSide);
  const massIn = Math.max(0, -(inlet?.outwardMassFlux || 0));
  const massOut = Math.max(0, outlet?.outwardMassFlux || 0);
  const netBoundaryMassFlux = boundaryFluxes.reduce((sum, entry) => sum + entry.outwardMassFlux, 0);
  const referenceMassFlux = Math.max(massIn, massOut, 1e-12);
  const divergence = divergenceStatistics(fields, minimumVolumeFraction);
  const momentum = integratedMomentum(fields, rho, dx);
  return {
    valid: true,
    method: "sdf-aperture-boundary-flux-and-volume-balance",
    density: rho,
    flow,
    massIn,
    massOut,
    netBoundaryMassFlux,
    relativeMassImbalance: Math.abs(netBoundaryMassFlux) / referenceMassFlux,
    divergenceL1: divergence.l1,
    divergenceL2: divergence.l2,
    divergenceMax: divergence.max,
    fluidCells: divergence.cells,
    fluidVolume: momentum.fluidVolume,
    momentum: momentum.value,
    boundaryFluxes,
  };
}

export function divergenceStatistics(fields, minimumVolumeFraction = 0.125) {
  const { grid, velocity } = fields;
  const mask = fields.mask;
  const sdf = fields.sdf;
  const dx = Math.max(Number(fields.domain?.cellSize) || 1, 1e-12);
  let sumAbs = 0;
  let sumSquared = 0;
  let maximum = 0;
  let cells = 0;
  for (let k = 0; k < grid.z; k += 1) {
    for (let j = 0; j < grid.y; j += 1) {
      for (let i = 0; i < grid.x; i += 1) {
        const id = index(i, j, k, grid);
        if (mask && mask[id] < 0.5) continue;
        const rawFraction = sdfFluidFraction(sdf?.[id], dx);
        const stableFraction = Math.max(rawFraction, minimumVolumeFraction);
        const divergence = (
          faceFlux(fields, i, j, k, 0, 1, rawFraction) - faceFlux(fields, i, j, k, 0, -1, rawFraction) +
          faceFlux(fields, i, j, k, 1, 1, rawFraction) - faceFlux(fields, i, j, k, 1, -1, rawFraction) +
          faceFlux(fields, i, j, k, 2, 1, rawFraction) - faceFlux(fields, i, j, k, 2, -1, rawFraction)
        ) / (stableFraction * dx);
        const absolute = Math.abs(divergence);
        sumAbs += absolute;
        sumSquared += divergence * divergence;
        maximum = Math.max(maximum, absolute);
        cells += 1;
      }
    }
  }
  return {
    l1: sumAbs / Math.max(cells, 1),
    l2: Math.sqrt(sumSquared / Math.max(cells, 1)),
    max: maximum,
    cells,
  };
}

function integrateBoundary(fields, axis, side, density, dx) {
  const { grid, velocity, mask, sdf } = fields;
  const dimensions = [grid.x, grid.y, grid.z];
  const normal = side === 0 ? -1 : 1;
  const fixed = side === 0 ? 0 : dimensions[axis] - 1;
  const tangential = [0, 1, 2].filter((value) => value !== axis);
  let outwardMassFlux = 0;
  let openArea = 0;
  const coordinate = [0, 0, 0];
  coordinate[axis] = fixed;
  for (let b = 0; b < dimensions[tangential[1]]; b += 1) {
    coordinate[tangential[1]] = b;
    for (let a = 0; a < dimensions[tangential[0]]; a += 1) {
      coordinate[tangential[0]] = a;
      const id = index(coordinate[0], coordinate[1], coordinate[2], grid);
      if (mask && mask[id] < 0.5) continue;
      const aperture = sdfFluidFraction(sdf?.[id], dx);
      const area = aperture * dx * dx;
      outwardMassFlux += density * velocity[id * 4 + axis] * normal * area;
      openArea += area;
    }
  }
  return { axis, axisName: AXES[axis], side, outwardMassFlux, openArea };
}

function integratedMomentum(fields, density, dx) {
  const { grid, velocity, mask, sdf } = fields;
  const value = [0, 0, 0];
  let fluidVolume = 0;
  const cellVolume = dx ** 3;
  const count = grid.x * grid.y * grid.z;
  for (let id = 0; id < count; id += 1) {
    if (mask && mask[id] < 0.5) continue;
    const volume = sdfFluidFraction(sdf?.[id], dx) * cellVolume;
    fluidVolume += volume;
    for (let axis = 0; axis < 3; axis += 1) value[axis] += density * velocity[id * 4 + axis] * volume;
  }
  return { value, fluidVolume };
}

function faceFlux(fields, i, j, k, axis, direction, centerFraction) {
  const { grid, velocity, mask, sdf } = fields;
  const dx = Math.max(Number(fields.domain?.cellSize) || 1, 1e-12);
  const coordinate = [i, j, k];
  const centerId = index(i, j, k, grid);
  coordinate[axis] += direction;
  if (coordinate[axis] < 0 || coordinate[axis] >= [grid.x, grid.y, grid.z][axis]) {
    return centerFraction * velocity[centerId * 4 + axis];
  }
  const neighborId = index(coordinate[0], coordinate[1], coordinate[2], grid);
  if (mask && mask[neighborId] < 0.5) return 0;
  const aperture = Math.min(centerFraction, sdfFluidFraction(sdf?.[neighborId], dx));
  return aperture * 0.5 * (velocity[centerId * 4 + axis] + velocity[neighborId * 4 + axis]);
}

function index(i, j, k, grid) {
  return i + grid.x * (j + grid.y * k);
}

function clamp(value, minimum, maximum) {
  return Math.max(minimum, Math.min(maximum, value));
}
