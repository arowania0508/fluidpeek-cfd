import { traceWallNormalMesh } from './WallNormalMeshResolution.js';

const shapeTarget = 4;
const layerTarget = 5;
const maxLayerSamples = 64;
const tolerance = 1e-8;

function vector(value) {
  return Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);
}

function positive(value) {
  return Number.isFinite(value) && value > 0;
}

// Measurements already have a physical thickness. The planner deliberately
// does not infer it from Re alone, especially for separated or complex flows.
export function wallLayerRequirements(samples, accept) {
  const supplied = Array.isArray(samples) ? samples.length : (samples == null ? 0 : 1);
  const entries = (Array.isArray(samples) ? samples.slice(0, maxLayerSamples) : []).filter(sample =>
    vector(sample?.point) && vector(sample.normal) && positive(Math.hypot(...sample.normal)) &&
    positive(sample.thickness) && accept(sample));
  return { entries, supplied };
}

function inspectSegments(mesh, segments, target) {
  const results = segments.map(({ start, direction, distance }) => traceWallNormalMesh(mesh, start, direction, distance));
  const resolved = results.filter(result => result && Number.isFinite(result.effectiveCells));
  const minimumEffectiveCells = resolved.length ? Math.min(...resolved.map(r => r.effectiveCells)) : null;
  const belowTarget = resolved.filter(r => r.effectiveCells + tolerance < target).length;
  return {
    samples: segments.length,
    evaluated: resolved.length,
    belowTarget,
    minimumDistance: segments.length ? Math.min(...segments.map(segment => segment.distance)) : null,
    minimumEffectiveCells,
    widestFirstCoreCell: resolved.length ? Math.max(...resolved.map(r => r.firstCellWidth)) : null,
  };
}

export function inspectAutomaticResolution(mesh, geometryProbes, layers) {
  const gaps = geometryProbes.features.filter(feature => feature.kind === 'gap');
  const thicknesses = geometryProbes.features.filter(feature => feature.kind === 'thickness');
  const gap = inspectSegments(mesh, gaps, shapeTarget);
  const thickness = inspectSegments(mesh, thicknesses, shapeTarget);
  const geometryEvaluated = gap.evaluated + thickness.evaluated;
  const geometryBelow = gap.belowTarget + thickness.belowTarget;
  const geometryMinimum = Math.min(gap.minimumEffectiveCells ?? Infinity, thickness.minimumEffectiveCells ?? Infinity);
  const geometry = {
    status: geometryBelow ? 'insufficient'
      : geometryEvaluated > 0 && geometryEvaluated === gaps.length + thicknesses.length ? 'sampled-target-met' : 'not-evaluated',
    targetCells: shapeTarget,
    sampledTriangles: geometryProbes.sampledTriangles,
    minimumEffectiveCells: Number.isFinite(geometryMinimum) ? geometryMinimum : null,
    gap,
    thickness,
    fluidConnectivity: 'not-evaluated',
  };
  const boundary = inspectSegments(mesh, layers.entries.map(sample => ({
    start: sample.point, direction: sample.normal, distance: sample.thickness,
  })), layerTarget);
  const boundaryLayer = {
    status: boundary.belowTarget ? 'insufficient'
      : boundary.evaluated > 0 && boundary.evaluated === layers.supplied ? 'geometric-target-met' : 'not-evaluated',
    targetCells: layerTarget,
    suppliedSamples: layers.supplied,
    ...boundary,
    basis: 'geometric-core-grid-upper-bound',
    firstFluidCellDistance: null,
  };
  return {
    geometry,
    boundaryLayer,
    geometryScore: Math.min(1, geometryMinimum / shapeTarget),
    boundaryScore: Math.min(1, (boundary.minimumEffectiveCells ?? Infinity) / layerTarget),
    spacingHint: Math.min((gap.minimumDistance ?? Infinity) / shapeTarget,
      (thickness.minimumDistance ?? Infinity) / shapeTarget, (boundary.minimumDistance ?? Infinity) / layerTarget),
  };
}

function better(candidate, best) {
  if (candidate.geometry.gap.evaluated < best.geometry.gap.evaluated ||
      candidate.geometry.thickness.evaluated < best.geometry.thickness.evaluated ||
      candidate.boundaryLayer.evaluated < best.boundaryLayer.evaluated) return false;
  if (candidate.geometryScore > best.geometryScore + tolerance) return true;
  return Math.abs(candidate.geometryScore - best.geometryScore) <= tolerance &&
    candidate.boundaryScore > best.boundaryScore + tolerance;
}

// Retry a small set of compatible existing AMR grids when a sampled requirement
// is below target. Use exact allocation and 2:1 checks for every trial.
export function improveAutomaticResolution({ initial, allBases, maxLevels, budgetCells, evaluate, validate, inspect }) {
  let chosen = initial;
  const firstDx = initial.base.dx / 2 ** initial.depth;
  const shortest = ['x', 'y', 'z'].reduce((a, b) => initial.base.domain.size[a] < initial.base.domain.size[b] ? a : b);
  const candidates = new Map();
  for (const base of allBases) {
    for (let depth = 1; depth <= maxLevels; depth++) {
      const dx = base.dx / 2 ** depth;
      if (dx > firstDx * (1 + tolerance) || dx < firstDx / 2 * (1 - tolerance) ||
          (base.dx === initial.base.dx && depth === initial.depth)) continue;
      const key = base.grid[shortest] * 2 ** depth;
      const previous = candidates.get(key);
      if (!previous || base.dx > previous.base.dx) candidates.set(key, { base, depth, dx });
    }
  }
  const remaining = [...candidates.values()];
  const preference = Math.max(firstDx / 2, Math.min(initial.check.spacingHint, firstDx));
  const attempts = [];
  const used = new Set();
  for (const desired of [preference, firstDx / Math.SQRT2, firstDx, firstDx / 2, firstDx / 1.15, firstDx / 1.7]) {
    const candidate = remaining.reduce((closest, trial) => {
      if (used.has(trial)) return closest;
      return !closest || Math.abs(Math.log(trial.dx / desired)) < Math.abs(Math.log(closest.dx / desired)) ? trial : closest;
    }, null);
    if (!candidate) break;
    used.add(candidate);
    const { mesh } = evaluate(candidate.base, candidate.depth);
    const valid = mesh.feasible && mesh.allocatedCells <= budgetCells && validate(candidate.base, mesh);
    attempts.push({ baseDx: candidate.base.dx, finestDx: candidate.dx, allocatedCells: mesh.allocatedCells ?? null, valid });
    if (!valid) continue;
    const check = inspect(candidate.base, mesh.patches);
    if (better(check, chosen.check)) chosen = { ...candidate, mesh, check };
    if (chosen.check.geometryScore === 1 && chosen.check.boundaryScore === 1) break;
  }
  return { chosen, attempts, improved: chosen !== initial };
}

export function automaticResolutionWarnings({ geometry, boundaryLayer }) {
  const warnings = [];
  if (geometry.status === 'insufficient') {
    for (const [label, result] of [['gap', geometry.gap], ['wall thickness', geometry.thickness]]) {
      if (!result.belowTarget) continue;
      warnings.push('Surface resolution is below the AUTO target at sampled ' + label + ' locations. Minimum ' +
        result.minimumEffectiveCells.toFixed(2) + ' effective cell widths, target ' + geometry.targetCells + '.');
    }
  }
  if (boundaryLayer.status === 'insufficient') {
    warnings.push('The boundary-layer grid contains only ' + boundaryLayer.minimumEffectiveCells.toFixed(2) +
      ' effective cell widths at the least resolved sampled profile, target ' + boundaryLayer.targetCells + '.');
  } else if (boundaryLayer.status === 'not-evaluated') {
    warnings.push('Boundary-layer resolution is not evaluated without usable wall-normal thickness samples.');
  }
  return warnings;
}
