const AXES = Object.freeze(["x", "y", "z"]);
const EPSILON = 1e-12;

export function normalizeFlowDirection(value = "+x") {
  let vector;
  if (typeof value === "string") {
    const normalized = value.trim().toLowerCase();
    const match = normalized.match(/^\s*([+-]?)([xyz])\s*$/);
    if (match) {
      vector = { x: 0, y: 0, z: 0 };
      vector[match[2]] = match[1] === "-" ? -1 : 1;
    } else {
      const values = normalized.split(/[\s,;]+/).map(Number).filter(Number.isFinite);
      vector = values.length >= 3
        ? { x: values[0], y: values[1], z: values[2] }
        : { x: 1, y: 0, z: 0 };
    }
  } else if (Array.isArray(value)) {
    vector = { x: finite(value[0], 0), y: finite(value[1], 0), z: finite(value[2], 0) };
  } else {
    vector = {
      x: finite(value?.x ?? value?.u ?? value?.Ux, 0),
      y: finite(value?.y ?? value?.v ?? value?.Uy, 0),
      z: finite(value?.z ?? value?.w ?? value?.Uz, 0),
    };
  }

  const magnitude = Math.hypot(vector.x, vector.y, vector.z);
  if (!(magnitude > EPSILON)) vector = { x: 1, y: 0, z: 0 };
  const length = Math.max(Math.hypot(vector.x, vector.y, vector.z), EPSILON);
  const unit = {
    x: vector.x / length,
    y: vector.y / length,
    z: vector.z / length,
  };
  const axis = AXES.reduce((best, candidate) => (
    Math.abs(unit[candidate]) > Math.abs(unit[best]) ? candidate : best
  ), "x");
  return {
    vector: unit,
    axis,
    sign: unit[axis] < 0 ? -1 : 1,
    magnitude: length,
    label: `${unit[axis] < 0 ? "-" : "+"}${axis}`,
    axisAligned: AXES.filter((candidate) => Math.abs(unit[candidate]) > 1e-8).length === 1,
  };
}

export function createAdaptiveMeshControls({
  domain,
  objectBounds,
  characteristicLength = null,
  hMin = null,
  maxLevels = null,
  nearBodyRangeC = 0.5,
  wakeLengthC = 0.5,
  curvatureThreshold = 0.2,
  maxNeighborLevelDifference = 1,
  surfaceRefinement = true,
  wakeRefinement = true,
  wakeLevelOffset = 2,
  refinementTransition = 2,
} = {}) {
  const bounds = normalizeBounds(objectBounds);
  const domainBounds = domainToBounds(domain);
  const spans = AXES.map((axis) => Math.max(EPSILON, bounds.max[axis] - bounds.min[axis]));
  const referenceLength = positive(characteristicLength, Math.max(...spans));
  const requestedMinimumSpacing = positive(hMin, null);
  return {
    hMin: requestedMinimumSpacing,
    maxLevels: clampInteger(maxLevels ?? 8, 1, 8),
    automaticLevelLimit: maxLevels == null,
    nearBodyRangeC: clampNumber(nearBodyRangeC, 0, 4),
    wakeLengthC: clampNumber(wakeLengthC, 0, 12),
    curvatureThreshold: clampNumber(curvatureThreshold, 0.01, 1),
    maxNeighborLevelDifference: clampInteger(maxNeighborLevelDifference, 1, 1),
    surfaceRefinement: surfaceRefinement !== false,
    wakeRefinement: wakeRefinement !== false,
    wakeLevelOffset: clampInteger(wakeLevelOffset, 2, 3),
    refinementTransition: clampInteger(refinementTransition, 1, 4),
    characteristicLength: referenceLength,
    objectBounds: bounds,
    domainBounds,
  };
}

export function resolveMaximumRefinementLevel(baseDx, controls, recommendedHMin = null) {
  const explicitMinimum = positive(controls?.hMin, null);
  const spacing = positive(explicitMinimum, positive(recommendedHMin, baseDx / 64));
  const ratio = Math.max(1, baseDx / Math.max(spacing, EPSILON));
  const dyadicLimit = Math.max(0, Math.floor(Math.log2(ratio) + 1e-9));
  const configuredLimit = clampInteger(controls?.maxLevels ?? 8, 1, 8);
  const automaticFloor = explicitMinimum == null
    ? Math.min(6, configuredLimit)
    : 0;
  const level = Math.min(configuredLimit, Math.max(dyadicLimit, automaticFloor));
  const achievedHMin = baseDx / (2 ** level);
  return {
    level,
    targetHMin: explicitMinimum || achievedHMin,
    recommendedHMin: spacing,
    achievedHMin,
    limitedByHMin: explicitMinimum != null && level < configuredLimit,
    limitedByMaximumLevel: level === configuredLimit && dyadicLimit > configuredLimit,
  };
}

export function evaluateSurfaceRegion(region = {}, complexity = {}, controls = {}) {
  const surfaceKind = String(region.surfaceKind || "curved-surface");
  const planarFace = surfaceKind === "planar-face";
  const forcedFeature = region.forceFinest === true || surfaceKind === "sharp-edge" || surfaceKind === "corner";
  const globalCurvature = Math.max(
    clampNumber(complexity.meanCurvature, 0, 1),
    clampNumber(complexity.maxCurvature, 0, 1) * 0.8,
  );
  const curvature = Math.max(
    clampNumber(region.meanCurvature ?? region.curvature, 0, 1),
    clampNumber(region.maxCurvature, 0, 1) * 0.85,
    planarFace ? 0 : globalCurvature * 0.35,
  );
  const normalVariation = clampNumber(region.normalVariation, 0, 1);
  const sharpness = Math.max(
    clampNumber(region.sharpEdgeWeight ?? region.featureWeight, 0, 1),
    planarFace ? 0 : clampNumber(complexity.sharpEdgeRatio, 0, 1) * 0.75,
  );
  const globalThinRisk = 1 - clampNumber(complexity.thinness, 0, 1);
  const thinRisk = Math.max(
    clampNumber(region.thinFeatureRisk, 0, 1),
    globalThinRisk * (planarFace ? 0.35 : 0.72),
  );
  const gapRisk = clampNumber(region.gapRisk, 0, 1);
  const smallFeatureRisk = Math.max(
    clampNumber(region.smallFeatureRisk, 0, 1),
    planarFace ? 0 : 1 - clampNumber(complexity.featureSizeRatio * 24, 0, 1),
  );
  const areaWeight = clampNumber(region.areaWeight ?? region.weight, 0.02, 1);
  const threshold = clampNumber(controls.curvatureThreshold, 0.01, 1);
  const critical = forcedFeature || gapRisk >= 0.35 || (!planarFace && (
    curvature >= threshold || normalVariation >= threshold || sharpness >= 0.22 ||
    thinRisk >= 0.55 || smallFeatureRisk >= 0.65
  ));
  const shapeError = clampNumber(
    curvature * 0.42 + normalVariation * 0.26 + sharpness * 0.18 +
    thinRisk * 0.08 + gapRisk * 0.06,
    0,
    1,
  );
  const importance = 100 +
    shapeError * 175 +
    thinRisk * 95 +
    gapRisk * 110 +
    smallFeatureRisk * 70 +
    areaWeight * 18;
  const coarseningAllowance = planarFace && !critical
    ? 1
    : critical
    ? 0
    : shapeError < threshold * 0.35 && thinRisk < 0.3 && gapRisk < 0.2
      ? 2
      : 1;
  return {
    curvature,
    normalVariation,
    sharpness,
    thinRisk,
    gapRisk,
    smallFeatureRisk,
    areaWeight,
    shapeError,
    importance,
    critical,
    coarseningAllowance,
    surfaceKind,
    forceFinest: forcedFeature,
  };
}

export function createProjectedWakeStations({
  objectBounds,
  wakeStartBounds = null,
  domain,
  flowDirection = "+x",
  characteristicLength = null,
  wakeLengthC = 0.5,
  stationCount = 3,
} = {}) {
  const object = normalizeBounds(objectBounds);
  const wakeStart = wakeStartBounds ? normalizeBounds(wakeStartBounds) : object;
  const domainBounds = domainToBounds(domain);
  const flow = normalizeFlowDirection(flowDirection);
  const basis = orthonormalBasis(flow.vector);
  const objectCorners = boundsCorners(object);
  const domainCorners = boundsCorners(domainBounds);
  const objectProjection = projectPoints(objectCorners, basis);
  const wakeStartProjection = projectPoints(boundsCorners(wakeStart), basis);
  const domainProjection = projectPoints(domainCorners, basis);
  const objectSpans = AXES.map((axis) => object.max[axis] - object.min[axis]);
  const referenceLength = positive(characteristicLength, Math.max(...objectSpans));
  const totalRequestedLength = referenceLength * clampNumber(wakeLengthC, 0, 12);
  const coveredBySurfaceEnvelope = Math.max(0, wakeStartProjection.e.max - objectProjection.e.max);
  const requestedLength = Math.max(0, totalRequestedLength - coveredBySurfaceEnvelope);
  const availableLength = Math.max(0, domainProjection.e.max - wakeStartProjection.e.max);
  const length = Math.min(requestedLength, availableLength);
  if (!(length > EPSILON)) return [];

  const count = clampInteger(stationCount, 1, 6);
  const stations = [];
  let previousDominantBoundary = null;
  for (let index = 0; index < count; index += 1) {
    const startRatio = index / count;
    const endRatio = (index + 1) / count;
    const t0 = wakeStartProjection.e.max + length * startRatio;
    const t1 = wakeStartProjection.e.max + length * endRatio;
    const wideningStart = referenceLength * (0.035 + 0.11 * startRatio);
    const wideningEnd = referenceLength * (0.035 + 0.11 * endRatio);
    const rawBounds = orientedPrismAabb({
      basis,
      t0,
      t1,
      uMin: objectProjection.u.min - wideningStart,
      uMax: objectProjection.u.max + wideningEnd,
      vMin: objectProjection.v.min - wideningStart,
      vMax: objectProjection.v.max + wideningEnd,
    });

    const axis = flow.axis;
    const endpoint0 = componentAtProjectionCenter(basis, t0, objectProjection, axis);
    const endpoint1 = componentAtProjectionCenter(basis, t1, objectProjection, axis);
    const lower = Math.min(endpoint0, endpoint1);
    const upper = Math.max(endpoint0, endpoint1);
    if (previousDominantBoundary != null) {
      if (flow.sign > 0) rawBounds.min[axis] = previousDominantBoundary;
      else rawBounds.max[axis] = previousDominantBoundary;
    }
    if (flow.sign > 0) rawBounds.max[axis] = upper;
    else rawBounds.min[axis] = lower;
    previousDominantBoundary = flow.sign > 0 ? rawBounds.max[axis] : rawBounds.min[axis];

    const bounds = intersectBounds(rawBounds, domainBounds);
    if (!bounds || !boundsHaveVolume(bounds)) continue;
    stations.push({
      index,
      bounds,
      direction: { ...flow.vector },
      dominantAxis: flow.axis,
      dominantSign: flow.sign,
      startC: (t0 - objectProjection.e.max) / referenceLength,
      endC: (t1 - objectProjection.e.max) / referenceLength,
      length: t1 - t0,
      wideningStart,
      wideningEnd,
      centerline: unprojectPoint(
        (t0 + t1) * 0.5,
        (objectProjection.u.min + objectProjection.u.max) * 0.5,
        (objectProjection.v.min + objectProjection.v.max) * 0.5,
        basis,
      ),
      importance: 80 - index * 14,
    });
  }
  return stations;
}

export function createNearBodyShellRegions({
  objectBounds,
  domain,
  characteristicLength = null,
  rangeC = 0.5,
} = {}) {
  const inner = normalizeBounds(objectBounds);
  const domainBounds = domainToBounds(domain);
  const spans = AXES.map((axis) => inner.max[axis] - inner.min[axis]);
  const referenceLength = positive(characteristicLength, Math.max(...spans));
  const padding = referenceLength * clampNumber(rangeC, 0, 4);
  if (!(padding > EPSILON)) return [];
  const outer = { min: {}, max: {} };
  for (const axis of AXES) {
    outer.min[axis] = Math.max(domainBounds.min[axis], inner.min[axis] - padding);
    outer.max[axis] = Math.min(domainBounds.max[axis], inner.max[axis] + padding);
  }

  const regions = [];
  const add = (id, bounds, distance) => {
    const clipped = intersectBounds(bounds, domainBounds);
    if (clipped && boundsHaveVolume(clipped)) {
      regions.push({ id, bounds: clipped, distance, importance: 42 - distance / Math.max(referenceLength, EPSILON) * 8 });
    }
  };
  add("near-x-min", {
    min: { ...outer.min },
    max: { x: inner.min.x, y: outer.max.y, z: outer.max.z },
  }, Math.max(0, inner.min.x - outer.min.x));
  add("near-x-max", {
    min: { x: inner.max.x, y: outer.min.y, z: outer.min.z },
    max: { ...outer.max },
  }, Math.max(0, outer.max.x - inner.max.x));
  add("near-y-min", {
    min: { x: inner.min.x, y: outer.min.y, z: outer.min.z },
    max: { x: inner.max.x, y: inner.min.y, z: outer.max.z },
  }, Math.max(0, inner.min.y - outer.min.y));
  add("near-y-max", {
    min: { x: inner.min.x, y: inner.max.y, z: outer.min.z },
    max: { x: inner.max.x, y: outer.max.y, z: outer.max.z },
  }, Math.max(0, outer.max.y - inner.max.y));
  add("near-z-min", {
    min: { x: inner.min.x, y: inner.min.y, z: outer.min.z },
    max: { x: inner.max.x, y: inner.max.y, z: inner.min.z },
  }, Math.max(0, inner.min.z - outer.min.z));
  add("near-z-max", {
    min: { ...inner.max, x: inner.min.x, y: inner.min.y },
    max: { x: inner.max.x, y: inner.max.y, z: outer.max.z },
  }, Math.max(0, outer.max.z - inner.max.z));
  return regions.sort((left, right) => right.importance - left.importance || left.id.localeCompare(right.id));
}

function orthonormalBasis(e) {
  const reference = Math.abs(e.z) < 0.82 ? { x: 0, y: 0, z: 1 } : { x: 0, y: 1, z: 0 };
  const u = normalize(cross(e, reference));
  const v = normalize(cross(e, u));
  return { e: { ...e }, u, v };
}

function projectPoints(points, basis) {
  const result = {
    e: { min: Infinity, max: -Infinity },
    u: { min: Infinity, max: -Infinity },
    v: { min: Infinity, max: -Infinity },
  };
  for (const point of points) {
    for (const key of ["e", "u", "v"]) {
      const value = dot(point, basis[key]);
      result[key].min = Math.min(result[key].min, value);
      result[key].max = Math.max(result[key].max, value);
    }
  }
  return result;
}

function orientedPrismAabb({ basis, t0, t1, uMin, uMax, vMin, vMax }) {
  const points = [];
  for (const e of [t0, t1]) {
    for (const u of [uMin, uMax]) {
      for (const v of [vMin, vMax]) points.push(unprojectPoint(e, u, v, basis));
    }
  }
  return pointsToBounds(points);
}

function componentAtProjectionCenter(basis, e, projection, axis) {
  const point = unprojectPoint(
    e,
    (projection.u.min + projection.u.max) * 0.5,
    (projection.v.min + projection.v.max) * 0.5,
    basis,
  );
  return point[axis];
}

function unprojectPoint(e, u, v, basis) {
  return {
    x: basis.e.x * e + basis.u.x * u + basis.v.x * v,
    y: basis.e.y * e + basis.u.y * u + basis.v.y * v,
    z: basis.e.z * e + basis.u.z * u + basis.v.z * v,
  };
}

function boundsCorners(bounds) {
  const points = [];
  for (const x of [bounds.min.x, bounds.max.x]) {
    for (const y of [bounds.min.y, bounds.max.y]) {
      for (const z of [bounds.min.z, bounds.max.z]) points.push({ x, y, z });
    }
  }
  return points;
}

function pointsToBounds(points) {
  const bounds = {
    min: { x: Infinity, y: Infinity, z: Infinity },
    max: { x: -Infinity, y: -Infinity, z: -Infinity },
  };
  for (const point of points) {
    for (const axis of AXES) {
      bounds.min[axis] = Math.min(bounds.min[axis], point[axis]);
      bounds.max[axis] = Math.max(bounds.max[axis], point[axis]);
    }
  }
  return bounds;
}

function intersectBounds(left, right) {
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    result.min[axis] = Math.max(left.min[axis], right.min[axis]);
    result.max[axis] = Math.min(left.max[axis], right.max[axis]);
  }
  return boundsHaveVolume(result) ? result : null;
}

function boundsHaveVolume(bounds) {
  return AXES.every((axis) => bounds.max[axis] > bounds.min[axis] + EPSILON);
}

function domainToBounds(domain) {
  if (domain?.min && domain?.max) return normalizeBounds(domain);
  const size = {
    x: positive(domain?.size?.x ?? domain?.size?.[0], 1),
    y: positive(domain?.size?.y ?? domain?.size?.[1], 1),
    z: positive(domain?.size?.z ?? domain?.size?.[2], 1),
  };
  const center = {
    x: finite(domain?.center?.x ?? domain?.center?.[0], 0),
    y: finite(domain?.center?.y ?? domain?.center?.[1], 0),
    z: finite(domain?.center?.z ?? domain?.center?.[2], 0),
  };
  const origin = domain?.origin ? {
    x: finite(domain.origin.x ?? domain.origin[0], center.x - size.x * 0.5),
    y: finite(domain.origin.y ?? domain.origin[1], center.y - size.y * 0.5),
    z: finite(domain.origin.z ?? domain.origin[2], center.z - size.z * 0.5),
  } : {
    x: center.x - size.x * 0.5,
    y: center.y - size.y * 0.5,
    z: center.z - size.z * 0.5,
  };
  return {
    min: origin,
    max: { x: origin.x + size.x, y: origin.y + size.y, z: origin.z + size.z },
  };
}

function normalizeBounds(value) {
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    const minimum = finite(value?.min?.[axis] ?? value?.min?.[AXES.indexOf(axis)], 0);
    const maximum = finite(value?.max?.[axis] ?? value?.max?.[AXES.indexOf(axis)], minimum + 1);
    result.min[axis] = Math.min(minimum, maximum);
    result.max[axis] = Math.max(minimum, maximum);
  }
  return result;
}

function cross(a, b) {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function dot(a, b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function normalize(value) {
  const length = Math.max(Math.hypot(value.x, value.y, value.z), EPSILON);
  return { x: value.x / length, y: value.y / length, z: value.z / length };
}

function finite(value, fallback) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function positive(value, fallback) {
  const number = Number(value);
  return Number.isFinite(number) && number > 0 ? number : fallback;
}

function clampNumber(value, minimum, maximum) {
  return Math.max(minimum, Math.min(maximum, finite(value, minimum)));
}

function clampInteger(value, minimum, maximum) {
  return Math.max(minimum, Math.min(maximum, Math.floor(finite(value, minimum))));
}
