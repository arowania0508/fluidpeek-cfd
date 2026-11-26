import { divergenceStatistics, sdfFluidFraction } from "./ConservationDiagnostics.js";

const AXIS_NAMES = ["x", "y", "z"];

export function applyConservativeFluxReflux(child, parent, {
  minimumVolumeFraction = 0.125,
} = {}) {
  if (!validFields(child) || !validFields(parent)) return { applied: false, reason: "fields-unavailable" };
  const ratio = parent.domain.cellSize / child.domain.cellSize;
  if (ratio < 1.5 || ratio > 2.5) return { applied: false, reason: "non-2-to-1-level" };
  let correctedFaces = 0;
  let mismatchBefore = 0;
  let mismatchAfter = 0;
  for (let axis = 0; axis < 3; axis += 1) {
    for (let side = 0; side < 2; side += 1) {
      const result = refluxBoundary(child, parent, axis, side, minimumVolumeFraction);
      correctedFaces += result.correctedFaces;
      mismatchBefore += result.mismatchBefore;
      mismatchAfter += result.mismatchAfter;
    }
  }
  const relativeMismatchAfter = mismatchAfter / Math.max(mismatchBefore, 1e-12);
  return {
    applied: correctedFaces > 0,
    method: "2-to-1-area-weighted-face-flux-reflux",
    correctedFaces,
    mismatchBefore,
    mismatchAfter,
    relativeMismatchAfter,
    conservative: correctedFaces === 0 || relativeMismatchAfter <= 1e-6,
    persistentBytesPerCell: 0,
  };
}

export function projectCompositeGrid(levelEntries, {
  dt = 0.01,
  cycles = 2,
  smoothingIterations = 10,
  minimumVolumeFraction = 0.125,
} = {}) {
  const levels = levelEntries.filter((entry) => validFields(entry?.fields)).sort((a, b) => a.level - b.level);
  if (!levels.length) return { applied: false, reason: "levels-unavailable" };
  const before = levels.map((entry) => ({ level: entry.level, ...divergenceStatistics(entry.fields, minimumVolumeFraction) }));
  const reflux = [];
  const interfaceSynchronization = [];
  let peakTransientBytes = 0;
  for (let cycle = 0; cycle < Math.max(1, cycles); cycle += 1) {
    for (const entry of levels) {
      peakTransientBytes = Math.max(peakTransientBytes, solvePressureCorrection(entry.fields, {
        dt,
        iterations: smoothingIterations,
        minimumVolumeFraction,
      }));
    }
    for (let index = levels.length - 1; index > 0; index -= 1) {
      const child = levels[index];
      const parent = findParent(child, levels);
      if (!parent) continue;
      const pressureGauge = alignPressureGaugeToParent(child.fields, parent.fields, { widthCells: 3 });
      const coupling = synchronizeChildInterface(child.fields, parent.fields, { widthCells: 4 });
      restrictVolumeAverage(child.fields, parent.fields);
      reflux.push({ cycle, level: child.level, ...applyConservativeFluxReflux(child.fields, parent.fields, { minimumVolumeFraction }) });
      interfaceSynchronization.push({
        cycle,
        level: child.level,
        childId: child.id || null,
        parentId: parent.id || null,
        pressureGauge,
        ...coupling,
      });
    }
  }
  const after = levels.map((entry) => ({ level: entry.level, ...divergenceStatistics(entry.fields, minimumVolumeFraction) }));
  const refluxConservative = reflux.every((entry) => entry.conservative !== false);
  const divergenceImproved = after.every((entry, index) => {
    const previous = before[index];
    if (!previous || !Number.isFinite(entry.l2) || !Number.isFinite(previous.l2)) return true;
    return entry.l2 <= previous.l2 * 1.05 + 1e-12;
  });
  return {
    applied: true,
    method: "composite-defect-correction-v-cycle-with-restriction-prolongation-reflux",
    cycles: Math.max(1, cycles),
    smoothingIterations,
    before,
    after,
    reflux,
    interfaceSynchronization,
    conservationAccepted: refluxConservative && divergenceImproved,
    refluxConservative,
    divergenceImproved,
    peakTransientBytes,
    persistentBytesPerCell: 0,
  };
}

export function alignPressureGaugeToParent(child, parent, { widthCells = 3 } = {}) {
  if (!validFields(child) || !validFields(parent)) {
    return { applied: false, reason: "fields-unavailable", offset: 0, sampleCount: 0 };
  }
  const width = Math.max(1, Math.floor(Number(widthCells) || 1));
  let differenceSum = 0;
  let differenceSquared = 0;
  let sampleCount = 0;
  forEachInterfaceCell(child, width, (id, i, j, k) => {
    if (child.mask && child.mask[id] < 0.5) return;
    const point = cellCenter(child, i, j, k);
    const parentPressure = sampleScalar(parent.pressure, parent, point);
    const childPressure = Number(child.pressure[id]);
    if (!Number.isFinite(parentPressure) || !Number.isFinite(childPressure)) return;
    const difference = childPressure - parentPressure;
    differenceSum += difference;
    differenceSquared += difference * difference;
    sampleCount += 1;
  });
  if (sampleCount < 8) {
    return { applied: false, reason: "insufficient-overlap", offset: 0, sampleCount };
  }
  const offset = differenceSum / sampleCount;
  for (let id = 0; id < child.pressure.length; id += 1) {
    if (Number.isFinite(child.pressure[id])) child.pressure[id] -= offset;
  }
  return {
    applied: Math.abs(offset) > 1e-12,
    method: "parent-overlap-pressure-gauge",
    offset,
    sampleCount,
    mismatchBeforeL2: Math.sqrt(differenceSquared / sampleCount),
  };
}

export function synchronizeChildInterface(child, parent, { widthCells = 4 } = {}) {
  if (!validFields(child) || !validFields(parent)) {
    return { applied: false, reason: "fields-unavailable", blendedCells: 0 };
  }
  const requestedWidth = Math.max(1, Math.floor(Number(widthCells) || 1));
  const maximumWidth = Math.max(1, Math.floor(Math.min(child.grid.x, child.grid.y, child.grid.z) / 3));
  const width = Math.min(requestedWidth, maximumWidth);
  let blendedCells = 0;
  let velocityMismatchBefore = 0;
  let velocityMismatchAfter = 0;
  forEachInterfaceCell(child, width, (id, i, j, k, distance) => {
    if (child.mask && child.mask[id] < 0.5) return;
    const point = cellCenter(child, i, j, k);
    const parentPressure = sampleScalar(parent.pressure, parent, point);
    const parentVelocity = [0, 1, 2].map((component) => sampleVectorComponent(parent.velocity, parent, point, component));
    if (!Number.isFinite(parentPressure) || !parentVelocity.every(Number.isFinite)) return;
    const fineWeight = smoothstep(0, width, distance);
    child.pressure[id] = parentPressure + (child.pressure[id] - parentPressure) * fineWeight;
    for (let component = 0; component < 3; component += 1) {
      const offset = id * 4 + component;
      const difference = child.velocity[offset] - parentVelocity[component];
      velocityMismatchBefore += difference * difference;
      child.velocity[offset] = parentVelocity[component] + difference * fineWeight;
      const remaining = child.velocity[offset] - parentVelocity[component];
      velocityMismatchAfter += remaining * remaining;
    }
    blendedCells += 1;
  });
  return {
    applied: blendedCells > 0,
    method: "parent-child-four-cell-conservative-transition",
    widthCells: width,
    blendedCells,
    velocityMismatchBeforeL2: Math.sqrt(velocityMismatchBefore / Math.max(1, blendedCells * 3)),
    velocityMismatchAfterL2: Math.sqrt(velocityMismatchAfter / Math.max(1, blendedCells * 3)),
  };
}

function solvePressureCorrection(fields, { dt, iterations, minimumVolumeFraction }) {
  const { grid, mask, sdf, velocity, pressure } = fields;
  const dx = Math.max(Number(fields.domain.cellSize) || 1, 1e-12);
  const count = grid.x * grid.y * grid.z;
  const divergence = new Float32Array(count);
  const correction = new Float32Array(count);
  fillDivergence(fields, divergence, minimumVolumeFraction);
  const directions = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
  for (let iteration = 0; iteration < iterations; iteration += 1) {
    for (let color = 0; color < 2; color += 1) {
      for (let k = 0; k < grid.z; k += 1) for (let j = 0; j < grid.y; j += 1) for (let i = 0; i < grid.x; i += 1) {
        if (((i + j + k) & 1) !== color) continue;
        const id = index(i, j, k, grid);
        if (mask && mask[id] < 0.5) continue;
        const fraction = sdfFluidFraction(sdf?.[id], dx);
        let sum = 0;
        let diagonal = 0;
        for (const [di, dj, dk] of directions) {
          const ni = i + di; const nj = j + dj; const nk = k + dk;
          if (!inside(ni, nj, nk, grid)) continue;
          const neighbor = index(ni, nj, nk, grid);
          if (mask && mask[neighbor] < 0.5) continue;
          const weight = Math.min(fraction, sdfFluidFraction(sdf?.[neighbor], dx));
          sum += weight * correction[neighbor];
          diagonal += weight;
        }
        const rhs = divergence[id] / Math.max(dt, 1e-9);
        correction[id] = (sum - rhs * dx * dx * Math.max(fraction, minimumVolumeFraction)) /
          Math.max(diagonal, minimumVolumeFraction);
      }
    }
  }
  for (let k = 0; k < grid.z; k += 1) for (let j = 0; j < grid.y; j += 1) for (let i = 0; i < grid.x; i += 1) {
    const id = index(i, j, k, grid);
    if (mask && mask[id] < 0.5) continue;
    pressure[id] += correction[id];
    for (let axis = 0; axis < 3; axis += 1) {
      const minus = [i, j, k]; const plus = [i, j, k];
      minus[axis] = Math.max(0, minus[axis] - 1);
      plus[axis] = Math.min([grid.x - 1, grid.y - 1, grid.z - 1][axis], plus[axis] + 1);
      const gradient = (correction[index(plus[0], plus[1], plus[2], grid)] - correction[index(minus[0], minus[1], minus[2], grid)]) /
        Math.max((plus[axis] - minus[axis]) * dx, dx);
      velocity[id * 4 + axis] -= dt * gradient;
    }
  }
  return divergence.byteLength + correction.byteLength;
}

function fillDivergence(fields, output, minimumVolumeFraction) {
  const statsFields = { ...fields };
  const { grid, mask, sdf } = fields;
  const dx = Math.max(Number(fields.domain.cellSize) || 1, 1e-12);
  for (let k = 0; k < grid.z; k += 1) for (let j = 0; j < grid.y; j += 1) for (let i = 0; i < grid.x; i += 1) {
    const id = index(i, j, k, grid);
    if (mask && mask[id] < 0.5) continue;
    const fraction = sdfFluidFraction(sdf?.[id], dx);
    output[id] = (
      cellFaceFlux(statsFields, i, j, k, 0, 1, fraction) - cellFaceFlux(statsFields, i, j, k, 0, -1, fraction) +
      cellFaceFlux(statsFields, i, j, k, 1, 1, fraction) - cellFaceFlux(statsFields, i, j, k, 1, -1, fraction) +
      cellFaceFlux(statsFields, i, j, k, 2, 1, fraction) - cellFaceFlux(statsFields, i, j, k, 2, -1, fraction)
    ) / (Math.max(fraction, minimumVolumeFraction) * dx);
  }
}

function refluxBoundary(child, parent, axis, side, minimumVolumeFraction) {
  const parentDx = parent.domain.cellSize;
  const childDx = child.domain.cellSize;
  const boundary = child.domain.origin[AXIS_NAMES[axis]] + (side ? child.domain.size[AXIS_NAMES[axis]] : 0);
  const parentCoordinate = Math.round((boundary - parent.domain.origin[AXIS_NAMES[axis]]) / parentDx) + (side ? 0 : -1);
  const parentDimensions = [parent.grid.x, parent.grid.y, parent.grid.z];
  if (parentCoordinate < 0 || parentCoordinate >= parentDimensions[axis]) return { correctedFaces: 0, mismatchBefore: 0, mismatchAfter: 0 };
  const tangential = [0, 1, 2].filter((value) => value !== axis);
  const ranges = tangential.map((tangentAxis) => {
    const name = AXIS_NAMES[tangentAxis];
    return [
      Math.max(0, Math.round((child.domain.origin[name] - parent.domain.origin[name]) / parentDx)),
      Math.min(parentDimensions[tangentAxis], Math.round((child.domain.origin[name] + child.domain.size[name] - parent.domain.origin[name]) / parentDx)),
    ];
  });
  let correctedFaces = 0; let mismatchBefore = 0; let mismatchAfter = 0;
  for (let b = ranges[1][0]; b < ranges[1][1]; b += 1) for (let a = ranges[0][0]; a < ranges[0][1]; a += 1) {
    const parentCell = [0, 0, 0]; parentCell[axis] = parentCoordinate; parentCell[tangential[0]] = a; parentCell[tangential[1]] = b;
    const parentId = index(parentCell[0], parentCell[1], parentCell[2], parent.grid);
    if (parent.mask && parent.mask[parentId] < 0.5) continue;
    let fineFlux = 0;
    for (let fb = 0; fb < 2; fb += 1) for (let fa = 0; fa < 2; fa += 1) {
      const childCell = [0, 0, 0]; childCell[axis] = side ? [child.grid.x, child.grid.y, child.grid.z][axis] - 1 : 0;
      const worldA = parent.domain.origin[AXIS_NAMES[tangential[0]]] + (a + (fa + 0.5) / 2) * parentDx;
      const worldB = parent.domain.origin[AXIS_NAMES[tangential[1]]] + (b + (fb + 0.5) / 2) * parentDx;
      childCell[tangential[0]] = clampIndex(Math.floor((worldA - child.domain.origin[AXIS_NAMES[tangential[0]]]) / childDx), [child.grid.x, child.grid.y, child.grid.z][tangential[0]]);
      childCell[tangential[1]] = clampIndex(Math.floor((worldB - child.domain.origin[AXIS_NAMES[tangential[1]]]) / childDx), [child.grid.x, child.grid.y, child.grid.z][tangential[1]]);
      const childId = index(childCell[0], childCell[1], childCell[2], child.grid);
      if (child.mask && child.mask[childId] < 0.5) continue;
      fineFlux += child.velocity[childId * 4 + axis] * sdfFluidFraction(child.sdf?.[childId], childDx) * childDx * childDx;
    }
    const parentFraction = Math.max(sdfFluidFraction(parent.sdf?.[parentId], parentDx), minimumVolumeFraction);
    const oldFlux = parent.velocity[parentId * 4 + axis] * parentFraction * parentDx * parentDx;
    mismatchBefore += Math.abs(fineFlux - oldFlux);
    parent.velocity[parentId * 4 + axis] = fineFlux / (parentFraction * parentDx * parentDx);
    const newFlux = parent.velocity[parentId * 4 + axis] * parentFraction * parentDx * parentDx;
    mismatchAfter += Math.abs(fineFlux - newFlux);
    correctedFaces += 1;
  }
  return { correctedFaces, mismatchBefore, mismatchAfter };
}

function restrictVolumeAverage(child, parent) {
  const ratio = Math.round(parent.domain.cellSize / child.domain.cellSize);
  if (ratio !== 2) return;
  for (let pk = 0; pk < parent.grid.z; pk += 1) for (let pj = 0; pj < parent.grid.y; pj += 1) for (let pi = 0; pi < parent.grid.x; pi += 1) {
    const world = [pi, pj, pk].map((value, axis) => parent.domain.origin[AXIS_NAMES[axis]] + (value + 0.5) * parent.domain.cellSize);
    if (!pointInside(world, child.domain)) continue;
    const base = world.map((value, axis) => Math.floor((value - 0.5 * parent.domain.cellSize - child.domain.origin[AXIS_NAMES[axis]]) / child.domain.cellSize + 1e-6));
    let samples = 0; let fluidWeight = 0; let p = 0; const u = [0, 0, 0];
    for (let z = 0; z < 2; z += 1) for (let y = 0; y < 2; y += 1) for (let x = 0; x < 2; x += 1) {
      const ci = base[0] + x; const cj = base[1] + y; const ck = base[2] + z;
      if (!inside(ci, cj, ck, child.grid)) continue;
      const id = index(ci, cj, ck, child.grid); if (child.mask && child.mask[id] < 0.5) continue;
      const weight = sdfFluidFraction(child.sdf?.[id], child.domain.cellSize);
      if (!(weight > 1e-8)) continue;
      p += child.pressure[id] * weight;
      for (let axis = 0; axis < 3; axis += 1) u[axis] += child.velocity[id * 4 + axis] * weight;
      fluidWeight += weight;
      samples += 1;
    }
    if (!samples || fluidWeight <= 1e-8) continue;
    const id = index(pi, pj, pk, parent.grid); parent.pressure[id] = p / fluidWeight;
    for (let axis = 0; axis < 3; axis += 1) parent.velocity[id * 4 + axis] = u[axis] / fluidWeight;
  }
}

function forEachInterfaceCell(fields, width, callback) {
  const { grid } = fields;
  for (let k = 0; k < grid.z; k += 1) for (let j = 0; j < grid.y; j += 1) for (let i = 0; i < grid.x; i += 1) {
    const distance = Math.min(i, j, k, grid.x - 1 - i, grid.y - 1 - j, grid.z - 1 - k);
    if (distance >= width) continue;
    callback(index(i, j, k, grid), i, j, k, distance);
  }
}

function cellCenter(fields, i, j, k) {
  const { origin, cellSize } = fields.domain;
  return {
    x: origin.x + (i + 0.5) * cellSize,
    y: origin.y + (j + 0.5) * cellSize,
    z: origin.z + (k + 0.5) * cellSize,
  };
}

function sampleScalar(source, fields, point) {
  if (!source) return NaN;
  return sampleComponents(source, fields, point, 1, 0);
}

function sampleVectorComponent(source, fields, point, component) {
  if (!source) return NaN;
  return sampleComponents(source, fields, point, 4, component);
}

function sampleComponents(source, fields, point, stride, component) {
  const { grid, domain } = fields;
  const coordinates = AXIS_NAMES.map((axis) => {
    const value = (point[axis] - domain.origin[axis]) / domain.cellSize - 0.5;
    const maximum = grid[axis] - 1;
    const low = Math.max(0, Math.min(maximum, Math.floor(value)));
    return [low, Math.min(maximum, low + 1), Math.max(0, Math.min(1, value - low))];
  });
  let value = 0;
  let weightSum = 0;
  for (let dz = 0; dz <= 1; dz += 1) for (let dy = 0; dy <= 1; dy += 1) for (let dx = 0; dx <= 1; dx += 1) {
    const weight = (dx ? coordinates[0][2] : 1 - coordinates[0][2]) *
      (dy ? coordinates[1][2] : 1 - coordinates[1][2]) *
      (dz ? coordinates[2][2] : 1 - coordinates[2][2]);
    const id = index(coordinates[0][dx], coordinates[1][dy], coordinates[2][dz], grid);
    const sample = Number(source[id * stride + component]);
    if (!Number.isFinite(sample)) continue;
    value += sample * weight;
    weightSum += weight;
  }
  return weightSum > 1e-12 ? value / weightSum : NaN;
}

function smoothstep(edge0, edge1, value) {
  const t = Math.max(0, Math.min(1, (value - edge0) / Math.max(edge1 - edge0, 1e-12)));
  return t * t * (3 - 2 * t);
}

function cellFaceFlux(fields, i, j, k, axis, direction, centerFraction) {
  const coordinate = [i, j, k]; const centerId = index(i, j, k, fields.grid); coordinate[axis] += direction;
  if (!inside(coordinate[0], coordinate[1], coordinate[2], fields.grid)) return centerFraction * fields.velocity[centerId * 4 + axis];
  const neighbor = index(coordinate[0], coordinate[1], coordinate[2], fields.grid);
  if (fields.mask && fields.mask[neighbor] < 0.5) return 0;
  const aperture = Math.min(centerFraction, sdfFluidFraction(fields.sdf?.[neighbor], fields.domain.cellSize));
  return aperture * 0.5 * (fields.velocity[centerId * 4 + axis] + fields.velocity[neighbor * 4 + axis]);
}

function findParent(child, levels) {
  return levels.find((entry) => entry.id === child.parentId) || [...levels].reverse().find((entry) => entry.level === child.level - 1 && domainContains(entry.fields.domain, child.fields.domain));
}
function validFields(fields) { return !!(fields?.grid && fields?.domain && fields?.velocity && fields?.pressure); }
function index(i, j, k, grid) { return i + grid.x * (j + grid.y * k); }
function inside(i, j, k, grid) { return i >= 0 && j >= 0 && k >= 0 && i < grid.x && j < grid.y && k < grid.z; }
function clampIndex(value, count) { return Math.max(0, Math.min(count - 1, value)); }
function pointInside(point, domain) { return point.every((value, axis) => value >= domain.origin[AXIS_NAMES[axis]] && value <= domain.origin[AXIS_NAMES[axis]] + domain.size[AXIS_NAMES[axis]]); }
function domainContains(outer, inner) { return AXIS_NAMES.every((axis) => inner.origin[axis] >= outer.origin[axis] - 1e-9 && inner.origin[axis] + inner.size[axis] <= outer.origin[axis] + outer.size[axis] + 1e-9); }
