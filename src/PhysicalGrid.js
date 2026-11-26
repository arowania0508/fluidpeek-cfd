const DEFAULT_MAX_CELLS = 600000;
const GPU_BYTES_PER_CELL_ESTIMATE = 96;

export const LENGTH_UNIT_TO_METERS = Object.freeze({
  m: 1,
  cm: 0.01,
  mm: 0.001,
});

export function lengthUnitScale(unit = "mm") {
  return LENGTH_UNIT_TO_METERS[unit] || LENGTH_UNIT_TO_METERS.mm;
}

export function createPhysicalCartesianGrid({
  domain,
  targetCells = 250000,
  maxCells = DEFAULT_MAX_CELLS,
  workgroup = { x: 8, y: 4, z: 4 },
  objectSize = null,
} = {}) {
  const requested = normalizeDomain(domain);
  const target = clampInteger(targetCells, 8192, maxCells);
  const limit = clampInteger(maxCells, target, 100000000);
  const volume = requested.size.x * requested.size.y * requested.size.z;
  let dx = Math.cbrt(volume / target);
  let grid = dimensionsForSpacing(requested.size, dx, workgroup);

  if (cellCount(grid) > limit) {
    const scale = Math.cbrt(cellCount(grid) / limit);
    dx *= scale;
    grid = dimensionsForSpacing(requested.size, dx, workgroup);
    while (cellCount(grid) > limit) {
      dx *= 1.015;
      grid = dimensionsForSpacing(requested.size, dx, workgroup);
    }
  }

  dx = Math.max(
    requested.size.x / grid.x,
    requested.size.y / grid.y,
    requested.size.z / grid.z,
  );
  const actualSize = {
    x: grid.x * dx,
    y: grid.y * dx,
    z: grid.z * dx,
  };
  const origin = {
    x: requested.center.x - actualSize.x * 0.5,
    y: requested.center.y - actualSize.y * 0.5,
    z: requested.center.z - actualSize.z * 0.5,
  };
  const cells = cellCount(grid);
  const characteristicSize = objectSize
    ? Math.max(objectSize.x, objectSize.y, objectSize.z, 0)
    : 0;

  return {
    grid,
    dx,
    cellCount: cells,
    estimatedGpuBytes: cells * GPU_BYTES_PER_CELL_ESTIMATE,
    requestedDomain: requested,
    domain: {
      origin,
      center: { ...requested.center },
      size: actualSize,
      cellSize: dx,
      unit: "m",
    },
    quality: {
      targetCells: target,
      maxCells: limit,
      characteristicCells: characteristicSize > 0 ? characteristicSize / dx : null,
      isotropic: true,
    },
  };
}

function normalizeDomain(domain) {
  const size = vectorObject(domain?.size, 1);
  const center = vectorObject(domain?.center, 0);
  for (const axis of ["x", "y", "z"]) {
    if (!Number.isFinite(size[axis]) || size[axis] <= 0) {
      throw new Error(`Physical domain ${axis} size must be positive.`);
    }
    if (!Number.isFinite(center[axis])) center[axis] = 0;
  }
  return { size, center, unit: "m" };
}

function vectorObject(value, fallback) {
  if (Array.isArray(value)) {
    return {
      x: finiteOr(value[0], fallback),
      y: finiteOr(value[1], fallback),
      z: finiteOr(value[2], fallback),
    };
  }
  return {
    x: finiteOr(value?.x, fallback),
    y: finiteOr(value?.y, fallback),
    z: finiteOr(value?.z, fallback),
  };
}

function finiteOr(value, fallback) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function dimensionsForSpacing(size, spacing, workgroup) {
  return {
    x: alignUp(Math.max(8, Math.ceil(size.x / spacing)), workgroup.x || 1),
    y: alignUp(Math.max(8, Math.ceil(size.y / spacing)), workgroup.y || 1),
    z: alignUp(Math.max(8, Math.ceil(size.z / spacing)), workgroup.z || 1),
  };
}

function alignUp(value, multiple) {
  return Math.ceil(value / multiple) * multiple;
}

function cellCount(grid) {
  return grid.x * grid.y * grid.z;
}

function clampInteger(value, min, max) {
  return Math.max(min, Math.min(max, Math.floor(Number(value) || min)));
}
