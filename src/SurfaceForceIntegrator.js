import * as THREE from "three";
import { flowToVector } from "./config.js";
import { evaluateSurfaceForceReliability } from "./QualityDiagnostics.js?v=20261019-force-guard1";

const EPSILON = 1e-8;
const AXES = Object.freeze([
  new THREE.Vector3(1, 0, 0),
  new THREE.Vector3(0, 1, 0),
  new THREE.Vector3(0, 0, 1),
]);

export function computeSurfaceForceCoefficients(
  fields,
  solverOptions,
  geometryObject,
  geometryStats = null,
  options = {},
) {
  return integrateSurfaceForces(
    [fields],
    solverOptions,
    geometryObject,
    geometryStats,
    options,
  );
}

export function computeCompositeSurfaceForceCoefficients(
  fieldLevels,
  solverOptions,
  geometryObject,
  geometryStats = null,
  options = {},
) {
  const levels = (Array.isArray(fieldLevels) ? fieldLevels : [fieldLevels])
    .map((entry) => entry?.fields || entry)
    .filter((entry) => entry?.grid && entry?.domain && entry?.velocity && entry?.pressure && entry?.mask)
    .sort((a, b) => fieldDx(a, solverOptions) - fieldDx(b, solverOptions));
  return integrateSurfaceForces(levels, solverOptions, geometryObject, geometryStats, options);
}

function integrateSurfaceForces(
  fieldLevels,
  solverOptions,
  geometryObject,
  geometryStats,
  {
    density = solverOptions?.density ?? 1,
    dynamicViscosity = solverOptions?.dynamicViscosity ?? null,
    sampleOffsetCells = 0.65,
    maxSampleMarchCells = 4,
    maxTriangles = 160000,
    maxSurfaceSamples = 12000,
    collectRejectedSamples = false,
  } = {},
) {
  const levels = (fieldLevels || [])
    .filter((fields) => fields?.grid && fields?.velocity && fields?.pressure && fields?.mask)
    .sort((a, b) => fieldDx(a, solverOptions) - fieldDx(b, solverOptions));
  if (levels.length === 0 || !geometryObject) {
    return emptySurfaceForces("missing-field-or-geometry");
  }

  const geometryTriangles = collectSurfaceTriangles(geometryObject, { maxTriangles });
  if (geometryTriangles.length === 0) {
    return emptySurfaceForces("empty-surface");
  }
  const totalSurfaceArea = geometryTriangles.reduce(
    (sum, triangle) => sum + triangle.area * (triangle.sampleWeight || 1),
    0,
  );

  const flow = solverOptions?.flow || "+x";
  const inletSpeed = Math.max(Math.abs(Number(solverOptions?.inletSpeed) || 0), EPSILON);
  const flowVector = new THREE.Vector3(...flowToVector(flow, 1)).normalize();
  if (flowVector.lengthSq() <= EPSILON) flowVector.set(1, 0, 0);

  const liftVector = liftDirectionForFlow(flowVector, solverOptions?.liftAxis);
  const rho = Math.max(Number(density) || 1, EPSILON);
  const mu = dynamicViscosity ?? rho * Math.max(Number(solverOptions?.viscosity) || 0, 0);
  orientTrianglesWithFieldLevels(geometryTriangles, levels, solverOptions, sampleOffsetCells);
  // The degree-two triangle rule resolves pressure variations independently of STL tessellation.
  const triangles = geometryTriangles.flatMap((triangle, sourceIndex) => [
    [-1 / 6, -1 / 6], [1 / 3, -1 / 6], [-1 / 6, 1 / 3],
  ].map(([ab, ac], quadratureIndex) => ({
    ...triangle,
    center: triangle.center.clone().addScaledVector(triangle.edgeAB, ab).addScaledVector(triangle.edgeAC, ac),
    area: triangle.area / 3,
    integrationWeight: (triangle.sampleWeight || 1) / 3,
    sourceIndex,
    quadratureIndex,
  })));
  const automaticReferenceArea = Math.max(
    projectedReferenceArea(geometryTriangles, flowVector, geometryStats),
    EPSILON,
  );
  const requestedReferenceArea = Number(solverOptions?.referenceArea);
  const referenceAreaMode = String(solverOptions?.referenceAreaMode || "auto").toLowerCase();
  const manualReferenceArea = referenceAreaMode === "manual" &&
    Number.isFinite(requestedReferenceArea) && requestedReferenceArea > EPSILON;
  const referenceArea = manualReferenceArea ? requestedReferenceArea : automaticReferenceArea;
  const referenceAreaMethod = manualReferenceArea
    ? "user-defined-area"
    : "triangle-projected-flow-normal-area";
  const coefficientScale = Math.max(0.5 * rho * inletSpeed * inletSpeed * referenceArea, EPSILON);
  // Pressure is defined up to an additive constant. Internal AMR patch faces are
  // not freestream boundaries, so use one reference from the global coarse grid.
  const referenceFields = levels.reduce((coarsest, fields) => (
    !coarsest || fieldDx(fields, solverOptions) > fieldDx(coarsest, solverOptions)
      ? fields
      : coarsest
  ), null);
  const referencePressure = estimateReferencePressure(referenceFields, flow);

  const pressureForce = new THREE.Vector3();
  const viscousForce = new THREE.Vector3();
  const totalForce = new THREE.Vector3();
  const pressureTraction = new THREE.Vector3();
  const viscousTraction = new THREE.Vector3();
  let sampledTriangles = 0;
  let skippedTriangles = 0;
  let integratedTriangleWeight = 0;
  let skippedTriangleWeight = 0;
  let integratedArea = 0;
  let onePointSamples = 0;
  let twoPointSamples = 0;
  let threePointSamples = 0;
  const surfaceSamples = [];
  const integratedSourceTriangles = new Set();
  const rejectedSurfaceSamples=[],excludedAreaByReason={},integratedKeys=new Set();let duplicateQuadraturePoints=0;
  function reject(triangle,reason){
    const area=triangle.area*(triangle.sampleWeight||1);excludedAreaByReason[reason]=(excludedAreaByReason[reason]||0)+area;
    if(collectRejectedSamples)rejectedSurfaceSamples.push({triangleId:triangle.sourceIndex,quadratureIndex:triangle.quadratureIndex,center:triangle.center.toArray(),normal:triangle.normal.toArray(),area,reason});
  }
  const sampleStride = Math.max(1, Math.ceil(triangles.length / Math.max(1, maxSurfaceSamples)));

  for (let triangleIndex = 0; triangleIndex < triangles.length; triangleIndex += 1) {
    const triangle = triangles[triangleIndex];
    const triangleWeight = triangle.integrationWeight;
    const fields = selectFinestFieldForTriangle(levels, triangle, solverOptions, maxSampleMarchCells);
    if (!fields) {
      reject(triangle,'no-containing-field');
      skippedTriangles += 1;
      skippedTriangleWeight += triangleWeight;
      continue;
    }
    const dx = fieldDx(fields, solverOptions);
    const pressureSample = sampleWallPressureOneSided(
      fields,
      triangle.center,
      triangle.normal,
      {
        sampleOffsetCells,
        maxSampleMarchCells,
      },
    );
    if (!pressureSample) {
      reject(triangle,'no-fluid-side-pressure-sample-in-selected-field');
      skippedTriangles += 1;
      skippedTriangleWeight += triangleWeight;
      continue;
    }

    const pInfinity = referencePressure;
    const gaugePressure = pressureSample.wallPressure - pInfinity;
    const cp = gaugePressure / Math.max(0.5 * inletSpeed * inletSpeed, EPSILON);
    const gradient = velocityGradient(
      fields.velocity,
      fields.grid,
      pressureSample.nearestPoint,
      dx,
      fields.domain,
    );
    if (!Number.isFinite(gaugePressure) || !gradient) {
      reject(triangle,'nonfinite-pressure-or-velocity-gradient');
      skippedTriangles += 1;
      skippedTriangleWeight += triangleWeight;
      continue;
    }

    pressureTraction.copy(triangle.normal).multiplyScalar(-rho * gaugePressure);
    symmetricGradientTraction(gradient, triangle.normal, viscousTraction).multiplyScalar(mu);

    const physicalArea = triangle.area * (triangle.sampleWeight || 1);
    pressureForce.addScaledVector(pressureTraction, physicalArea);
    viscousForce.addScaledVector(viscousTraction, physicalArea);
    totalForce.copy(pressureForce).add(viscousForce);

    sampledTriangles += 1;
    integratedSourceTriangles.add(triangle.sourceIndex);
    integratedTriangleWeight += triangleWeight;
    integratedArea += physicalArea;
    const quadratureKey=triangle.sourceIndex+':'+triangle.quadratureIndex;
    if(integratedKeys.has(quadratureKey))duplicateQuadraturePoints++;integratedKeys.add(quadratureKey);
    if (pressureSample.sampleCount >= 3) threePointSamples += 1;
    else if (pressureSample.sampleCount === 2) twoPointSamples += 1;
    else onePointSamples += 1;

    if (triangleIndex % sampleStride === 0 && surfaceSamples.length < maxSurfaceSamples) {
      surfaceSamples.push({
        triangleId: triangle.sourceIndex,
        quadratureIndex: triangle.quadratureIndex,
        sampleArea: physicalArea,
        center: triangle.center.toArray(),
        normal: triangle.normal.toArray(),
        wallPressure: pressureSample.wallPressure,
        referencePressure: pInfinity,
        gaugePressure,
        pressurePa: rho * gaugePressure,
        cp,
        sampleCount: pressureSample.sampleCount,
        cellSize: dx,
        pressureForceContribution:pressureTraction.toArray().map(v=>v*physicalArea),
        viscousForceContribution:viscousTraction.toArray().map(v=>v*physicalArea),
      });
    }
  }

  const pressureDrag = pressureForce.dot(flowVector);
  const viscousDrag = viscousForce.dot(flowVector);
  const pressureLift = pressureForce.dot(liftVector);
  const viscousLift = viscousForce.dot(liftVector);
  const drag = totalForce.dot(flowVector);
  const lift = totalForce.dot(liftVector);
  const cpStatistics = summarizeScalars(surfaceSamples.map((sample) => sample.cp));

  const result = {
    method: "sharp-ibm-one-sided-pressure-surface-integral",
    valid: sampledTriangles > 0,
    density: rho,
    dynamicViscosity: mu,
    referenceArea,
    automaticReferenceArea,
    requestedReferenceArea: Number.isFinite(requestedReferenceArea) ? requestedReferenceArea : null,
    referenceAreaMode: manualReferenceArea ? "manual" : "auto",
    referenceAreaMethod,
    dragDirection: flowVector.toArray(),
    liftDirection: liftVector.toArray(),
    integratedArea,
    coverageAudit:{geometricArea:totalSurfaceArea,acceptedArea:integratedArea,excludedArea:totalSurfaceArea-integratedArea,excludedAreaByReason,duplicateQuadraturePoints,acceptedUniquePoints:integratedKeys.size,coefficientArea:referenceArea},
    rejectedSurfaceSamples,
    totalSurfaceArea,
    triangleCount: geometryTriangles.totalTriangles ?? geometryTriangles.length,
    sampledTriangleCount: geometryTriangles.length,
    integratedTriangles: integratedSourceTriangles.size,
    skippedTriangles: geometryTriangles.length - integratedSourceTriangles.size,
    surfaceQuadrature: "triangle-degree-two-three-point",
    quadraturePointCount: triangles.length,
    integratedQuadraturePoints: sampledTriangles,
    skippedQuadraturePoints: skippedTriangles,
    integratedTriangleWeight,
    skippedTriangleWeight,
    sampleOffsetCells,
    maxSampleMarchCells,
    wallPressureMethod: "fluid-side-normal-2-3-point-extrapolation",
    pressureReferenceMethod: "global-coarse-inlet-fluid-slab-mean",
    pressureReference: referencePressure,
    pressureSampleCounts: {
      onePoint: onePointSamples,
      twoPoint: twoPointSamples,
      threePoint: threePointSamples,
    },
    surfaceSamples,
    cpStatistics,
    fieldLevelCount: levels.length,
    finestCellSize: Math.min(...levels.map((fields) => fieldDx(fields, solverOptions))),
    force: vectorObject(totalForce),
    pressureForce: vectorObject(pressureForce),
    viscousForce: vectorObject(viscousForce),
    drag,
    lift,
    pressureDrag,
    viscousDrag,
    pressureLift,
    viscousLift,
    coefficients: {
      cd: drag / coefficientScale,
      cl: lift / coefficientScale,
      pressureCd: pressureDrag / coefficientScale,
      viscousCd: viscousDrag / coefficientScale,
      pressureCl: pressureLift / coefficientScale,
      viscousCl: viscousLift / coefficientScale,
      referenceArea,
    },
  };
  result.qualityGate = evaluateSurfaceForceReliability(result);
  result.reliable = result.qualityGate.passed;
  return result;
}

export function computeGridConvergenceReport(
  levelResults,
  {
    coefficientTolerance = 0.05,
    cpRmsTolerance = 0.08,
    minimumCommonCpSamples = 24,
  } = {},
) {
  const levels = (Array.isArray(levelResults) ? levelResults : [])
    .map((entry, index) => {
      const result = entry?.surfaceForces || entry?.forceResult || entry;
      return {
        level: Number(entry?.level ?? result?.level ?? index),
        cellSize: Number(entry?.cellSize ?? result?.finestCellSize),
        result,
      };
    })
    .filter((entry) => entry.result?.valid && Number.isFinite(entry.result?.coefficients?.cd))
    .sort((a, b) => b.cellSize - a.cellSize);

  const comparisons = [];
  for (let index = 1; index < levels.length; index += 1) {
    const coarse = levels[index - 1];
    const fine = levels[index];
    const cdRelativeChange = relativeChange(
      coarse.result.coefficients.cd,
      fine.result.coefficients.cd,
    );
    const clRelativeChange = relativeChange(
      coarse.result.coefficients.cl,
      fine.result.coefficients.cl,
    );
    const cp = compareCpSamples(coarse.result.surfaceSamples, fine.result.surfaceSamples);
    const cpPass = cp.commonSamples < minimumCommonCpSamples || cp.normalizedRms <= cpRmsTolerance;
    comparisons.push({
      coarseLevel: coarse.level,
      fineLevel: fine.level,
      coarseCellSize: coarse.cellSize,
      fineCellSize: fine.cellSize,
      refinementRatio: coarse.cellSize / Math.max(fine.cellSize, EPSILON),
      cdRelativeChange,
      clRelativeChange,
      cpCommonSamples: cp.commonSamples,
      cpRmsDifference: cp.rms,
      cpNormalizedRmsDifference: cp.normalizedRms,
      converged: cdRelativeChange <= coefficientTolerance &&
        clRelativeChange <= coefficientTolerance && cpPass,
    });
  }

  const finalComparison = comparisons[comparisons.length - 1] || null;
  const cdGci = computeThreeGridGci(levels, "cd");
  const clGci = computeThreeGridGci(levels, "cl");
  const uncertaintyAvailable = cdGci.valid && clGci.valid;
  return {
    method: "successive-grid-cp-cd-cl-comparison+richardson-gci",
    valid: comparisons.length > 0,
    converged: finalComparison?.converged ?? false,
    coefficientTolerance,
    cpRmsTolerance,
    minimumCommonCpSamples,
    levels: levels.map((entry) => ({
      level: entry.level,
      cellSize: entry.cellSize,
      cd: entry.result.coefficients.cd,
      cl: entry.result.coefficients.cl,
      cpStatistics: entry.result.cpStatistics || null,
    })),
    comparisons,
    uncertainty: {
      available: uncertaintyAvailable,
      safetyFactor: 1.25,
      cd: cdGci,
      cl: clGci,
      status: !uncertaintyAvailable
        ? "needs-three-distinct-grids"
        : Math.max(cdGci.gciFinePercent, clGci.gciFinePercent) <= coefficientTolerance * 100
          ? "grid-independent"
          : "refinement-required",
    },
  };
}

function computeThreeGridGci(levels, coefficient) {
  if (levels.length < 3) return { valid: false, reason: "three grids are required" };
  const selected = levels.slice(-3);
  const [coarse, medium, fine] = selected;
  const coarseValue = Number(coarse.result?.coefficients?.[coefficient]);
  const mediumValue = Number(medium.result?.coefficients?.[coefficient]);
  const fineValue = Number(fine.result?.coefficients?.[coefficient]);
  const rCoarse = coarse.cellSize / Math.max(medium.cellSize, EPSILON);
  const rFine = medium.cellSize / Math.max(fine.cellSize, EPSILON);
  if (![coarseValue, mediumValue, fineValue, rCoarse, rFine].every(Number.isFinite) ||
      rCoarse <= 1.01 || rFine <= 1.01) {
    return { valid: false, reason: "grid spacings or coefficients are not distinct" };
  }
  const coarseDelta = coarseValue - mediumValue;
  const fineDelta = mediumValue - fineValue;
  if (Math.abs(coarseDelta) <= EPSILON || Math.abs(fineDelta) <= EPSILON) {
    return {
      valid: true,
      apparentOrder: null,
      oscillatory: false,
      extrapolated: fineValue,
      gciFine: 0,
      gciFinePercent: 0,
      refinementRatio: rFine,
    };
  }
  const effectiveRatio = Math.sqrt(rCoarse * rFine);
  const apparentOrder = clamp(
    Math.abs(Math.log(Math.abs(coarseDelta / fineDelta)) / Math.log(effectiveRatio)),
    0.25,
    8,
  );
  const denominator = Math.max(Math.pow(rFine, apparentOrder) - 1, EPSILON);
  const extrapolated = fineValue + (fineValue - mediumValue) / denominator;
  const gciFine = 1.25 * Math.abs((fineValue - mediumValue) / Math.max(Math.abs(fineValue), EPSILON)) / denominator;
  return {
    valid: true,
    apparentOrder,
    oscillatory: coarseDelta * fineDelta < 0,
    extrapolated,
    gciFine,
    gciFinePercent: gciFine * 100,
    refinementRatio: rFine,
  };
}

function fieldDx(fields, solverOptions) {
  return Math.max(
    Number(fields?.domain?.cellSize) || Number(solverOptions?.dx) || 1,
    EPSILON,
  );
}

function selectFinestFieldForTriangle(levels, triangle, solverOptions, maxMarchCells) {
  for (const fields of levels) {
    const dx = fieldDx(fields, solverOptions);
    if (!insideGrid(triangle.center, fields.grid, fields.domain)) continue;
    const plus = triangle.center.clone().addScaledVector(triangle.normal, Math.min(1.5, maxMarchCells) * dx);
    const minus = triangle.center.clone().addScaledVector(triangle.normal, -Math.min(1.5, maxMarchCells) * dx);
    if (insideGrid(plus, fields.grid, fields.domain) || insideGrid(minus, fields.grid, fields.domain)) {
      return fields;
    }
  }
  return null;
}

function orientTrianglesWithFieldLevels(triangles, levels, solverOptions, sampleOffsetCells) {
  for (const triangle of triangles) {
    const fields = selectFinestFieldForTriangle(levels, triangle, solverOptions, 2);
    if (!fields) continue;
    const dx = fieldDx(fields, solverOptions);
    orientTrianglesWithDistanceField(
      [triangle],
      fields.grid,
      fields.domain,
      fields.mask,
      fields.sdf || null,
      Math.max(0.35, sampleOffsetCells) * dx,
      dx,
    );
  }
}

function sampleWallPressureOneSided(
  fields,
  center,
  normal,
  { sampleOffsetCells, maxSampleMarchCells },
) {
  const dx = fieldDx(fields, null);
  const maximum = Math.max(1.5, maxSampleMarchCells) * dx;
  const first = Math.max(0.35, sampleOffsetCells) * dx;
  const requestedDistances = [first, Math.max(1.25 * dx, first + 0.65 * dx), Math.max(2.1 * dx, first + 1.45 * dx)];
  const samples = [];
  const point = new THREE.Vector3();

  for (const requested of requestedDistances) {
    let accepted = null;
    const searchEnd = Math.min(maximum, requested + 0.85 * dx);
    for (let distance = requested; distance <= searchEnd + EPSILON; distance += 0.2 * dx) {
      point.copy(center).addScaledVector(normal, distance);
      if (!isFluidSample(fields, point, dx)) continue;
      const value = sampleScalarTrilinear(fields.pressure, fields.grid, point, fields.domain);
      if (!Number.isFinite(value)) continue;
      accepted = { distance, value, point: point.clone() };
      break;
    }
    if (!accepted) continue;
    if (samples.some((sample) => Math.abs(sample.distance - accepted.distance) < 0.35 * dx)) continue;
    samples.push(accepted);
  }

  if (samples.length === 0) return null;
  samples.sort((a, b) => a.distance - b.distance);
  return {
    wallPressure: extrapolateWallPressure(samples),
    nearestPoint: samples[0].point,
    sampleCount: samples.length,
    distances: samples.map((sample) => sample.distance),
  };
}

function extrapolateWallPressure(samples) {
  const selected = samples.slice(0, 3);
  let wallPressure = selected[0].value;
  if (selected.length === 2) {
    const [a, b] = selected;
    wallPressure = a.value - a.distance * (b.value - a.value) /
      Math.max(b.distance - a.distance, EPSILON);
  } else if (selected.length >= 3) {
    wallPressure = 0;
    for (let i = 0; i < 3; i += 1) {
      let weight = 1;
      for (let j = 0; j < 3; j += 1) {
        if (i === j) continue;
        weight *= -selected[j].distance /
          Math.max(Math.abs(selected[i].distance - selected[j].distance), EPSILON) *
          Math.sign(selected[i].distance - selected[j].distance || 1);
      }
      wallPressure += selected[i].value * weight;
    }
  }

  const values = selected.map((sample) => sample.value);
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const range = Math.max(maximum - minimum, 1e-7);
  return clamp(wallPressure, minimum - 0.5 * range, maximum + 0.5 * range);
}

function isFluidSample(fields, point, dx) {
  if (!insideGrid(point, fields.grid, fields.domain)) return false;
  if (fields.sdf) {
    return sampleScalarTrilinear(fields.sdf, fields.grid, point, fields.domain) > 0.05 * dx;
  }
  return sampleScalarTrilinear(fields.mask, fields.grid, point, fields.domain) >= 0.55;
}

function estimateReferencePressure(fields, flow) {
  if (!fields?.grid || !fields?.pressure || !fields?.mask) return 0;
  const { grid, pressure, mask, sdf, domain } = fields;
  const normalized = String(flow || "+x").toLowerCase();
  const axis = normalized.endsWith("y") ? 1 : normalized.endsWith("z") ? 2 : 0;
  const positive = !normalized.startsWith("-");
  const dimensions = [grid.x, grid.y, grid.z];
  const slab = Math.min(2, dimensions[axis]);
  let sum = 0;
  let count = 0;

  for (let k = 0; k < grid.z; k += 1) {
    for (let j = 0; j < grid.y; j += 1) {
      for (let i = 0; i < grid.x; i += 1) {
        const coordinate = axis === 0 ? i : axis === 1 ? j : k;
        const inSlab = positive ? coordinate < slab : coordinate >= dimensions[axis] - slab;
        if (!inSlab) continue;
        const cell = index3(i, j, k, grid);
        if ((Number(mask[cell]) || 0) < 0.5) continue;
        if (sdf && (Number(sdf[cell]) || 0) <= 0.05 * (domain?.cellSize || 1)) continue;
        const value = Number(pressure[cell]);
        if (!Number.isFinite(value)) continue;
        sum += value;
        count += 1;
      }
    }
  }
  return count > 0 ? sum / count : 0;
}

function summarizeScalars(values) {
  const finiteValues = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (finiteValues.length === 0) return null;
  const sum = finiteValues.reduce((total, value) => total + value, 0);
  const squareSum = finiteValues.reduce((total, value) => total + value * value, 0);
  const percentile = (ratio) => finiteValues[Math.min(
    finiteValues.length - 1,
    Math.max(0, Math.round((finiteValues.length - 1) * ratio)),
  )];
  return {
    samples: finiteValues.length,
    min: finiteValues[0],
    max: finiteValues[finiteValues.length - 1],
    mean: sum / finiteValues.length,
    rms: Math.sqrt(squareSum / finiteValues.length),
    p05: percentile(0.05),
    p50: percentile(0.5),
    p95: percentile(0.95),
  };
}

function relativeChange(coarse, fine) {
  const a = Number(coarse);
  const b = Number(fine);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return Infinity;
  return Math.abs(b - a) / Math.max(Math.abs(a), Math.abs(b), 0.01);
}

function compareCpSamples(coarseSamples = [], fineSamples = []) {
  const sampleKey = (sample) => `${sample.triangleId}:${sample.quadratureIndex ?? "centroid"}`;
  const coarse = new Map(coarseSamples.map((sample) => [sampleKey(sample), Number(sample.cp)]));
  let squareDifference = 0;
  let squareReference = 0;
  let commonSamples = 0;
  for (const sample of fineSamples) {
    const fine = Number(sample.cp);
    const coarseValue = coarse.get(sampleKey(sample));
    if (!Number.isFinite(fine) || !Number.isFinite(coarseValue)) continue;
    squareDifference += (fine - coarseValue) ** 2;
    squareReference += fine ** 2;
    commonSamples += 1;
  }
  if (commonSamples === 0) return { commonSamples: 0, rms: Infinity, normalizedRms: Infinity };
  const rms = Math.sqrt(squareDifference / commonSamples);
  const referenceRms = Math.sqrt(squareReference / commonSamples);
  return {
    commonSamples,
    rms,
    normalizedRms: rms / Math.max(referenceRms, 1),
  };
}

export function collectSurfaceTriangles(object, { maxTriangles = 160000 } = {}) {
  object.updateWorldMatrix(true, true);
  const rawTriangles = [];
  let totalTriangles = 0;
  const meshes = [];

  object.traverse((node) => {
    if (!node.isMesh || !node.geometry?.attributes?.position) return;
    meshes.push(node);
    const position = node.geometry.getAttribute("position");
    const index = node.geometry.index;
    totalTriangles += index ? Math.floor(index.count / 3) : Math.floor(position.count / 3);
  });

  const stride = Math.max(1, Math.ceil(totalTriangles / Math.max(maxTriangles, 1)));
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const c = new THREE.Vector3();
  const centroid = new THREE.Vector3();
  let areaSum = 0;

  for (const mesh of meshes) {
    const geometry = mesh.geometry;
    const position = geometry.getAttribute("position");
    const index = geometry.index;
    const matrix = mesh.matrixWorld;
    const triCount = index ? Math.floor(index.count / 3) : Math.floor(position.count / 3);

    for (let t = 0; t < triCount; t += stride) {
      const i0 = index ? index.getX(t * 3) : t * 3;
      const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;
      a.fromBufferAttribute(position, i0).applyMatrix4(matrix);
      b.fromBufferAttribute(position, i1).applyMatrix4(matrix);
      c.fromBufferAttribute(position, i2).applyMatrix4(matrix);

      const triangle = makeSurfaceTriangle(a, b, c);
      if (!triangle) continue;
      triangle.sampleWeight = Math.min(stride, triCount - t);
      rawTriangles.push(triangle);
      centroid.addScaledVector(triangle.center, triangle.area * triangle.sampleWeight);
      areaSum += triangle.area * triangle.sampleWeight;
    }
  }

  if (areaSum > EPSILON) {
    centroid.multiplyScalar(1 / areaSum);
  } else {
    new THREE.Box3().setFromObject(object).getCenter(centroid);
  }

  for (const triangle of rawTriangles) {
    const outward = triangle.center.clone().sub(centroid);
    if (outward.lengthSq() > EPSILON && triangle.normal.dot(outward) < 0) {
      triangle.normal.multiplyScalar(-1);
    }
  }

  rawTriangles.totalTriangles = totalTriangles;
  rawTriangles.usedStride = stride;
  return rawTriangles;
}

function makeSurfaceTriangle(a, b, c) {
  const edgeAB = new THREE.Vector3().subVectors(b, a);
  const edgeAC = new THREE.Vector3().subVectors(c, a);
  const areaVector = new THREE.Vector3().crossVectors(edgeAB, edgeAC);
  const area = 0.5 * areaVector.length();
  if (!Number.isFinite(area) || area <= EPSILON) return null;

  const normal = areaVector.multiplyScalar(1 / (2 * area));
  const center = new THREE.Vector3()
    .copy(a)
    .add(b)
    .add(c)
    .multiplyScalar(1 / 3);

  return {
    center,
    normal,
    area,
    edgeAB,
    edgeAC,
  };
}

function projectedReferenceArea(triangles, flowVector, geometryStats) {
  let frontArea = 0;
  let halfAbsoluteArea = 0;
  for (const triangle of triangles) {
    const projection = triangle.normal.dot(flowVector) * triangle.area * (triangle.sampleWeight || 1);
    frontArea += Math.max(0, -projection);
    halfAbsoluteArea += Math.abs(projection) * 0.5;
  }

  const exactProjected = Math.max(frontArea, halfAbsoluteArea);
  if (exactProjected > EPSILON) return exactProjected;

  const axis = dominantAxis(flowVector);
  const fallback = geometryStats?.projectedArea?.[axis];
  return Number.isFinite(fallback) && fallback > EPSILON ? fallback : 1;
}

function orientTrianglesWithDistanceField(triangles, grid, domain, mask, sdf, offset, dx) {
  const plus = new THREE.Vector3();
  const minus = new THREE.Vector3();
  const sdfNormal = new THREE.Vector3();
  for (const triangle of triangles) {
    if (sdf && signedDistanceNormal(sdf, grid, domain, triangle.center, dx, sdfNormal)) {
      if (triangle.normal.dot(sdfNormal) < 0) {
        triangle.normal.multiplyScalar(-1);
      }
      continue;
    }

    plus.copy(triangle.center).addScaledVector(triangle.normal, offset);
    minus.copy(triangle.center).addScaledVector(triangle.normal, -offset);
    const plusFluid = insideGrid(plus, grid, domain)
      ? sampleScalarTrilinear(mask, grid, plus, domain)
      : 0;
    const minusFluid = insideGrid(minus, grid, domain)
      ? sampleScalarTrilinear(mask, grid, minus, domain)
      : 0;
    if (minusFluid > plusFluid + 0.05) {
      triangle.normal.multiplyScalar(-1);
    }
  }
}

function signedDistanceNormal(sdf, grid, domain, point, dx, target) {
  const plus = new THREE.Vector3();
  const minus = new THREE.Vector3();
  const gradient = [0, 0, 0];
  for (let axis = 0; axis < 3; axis += 1) {
    plus.copy(point).addScaledVector(AXES[axis], 0.5 * dx);
    minus.copy(point).addScaledVector(AXES[axis], -0.5 * dx);
    gradient[axis] = sampleScalarTrilinear(sdf, grid, plus, domain) -
      sampleScalarTrilinear(sdf, grid, minus, domain);
  }
  target.set(gradient[0], gradient[1], gradient[2]);
  if (target.lengthSq() <= EPSILON) return false;
  target.normalize();
  return true;
}

function dominantAxis(vector) {
  const ax = Math.abs(vector.x);
  const ay = Math.abs(vector.y);
  const az = Math.abs(vector.z);
  if (ay >= ax && ay >= az) return "y";
  if (az >= ax && az >= ay) return "z";
  return "x";
}

function liftDirectionForFlow(flowVector, requestedAxis = null) {
  const requested = String(requestedAxis || "").trim().toLowerCase();
  if (requested === "x") return new THREE.Vector3(1, 0, 0);
  if (requested === "y") return new THREE.Vector3(0, 1, 0);
  if (requested === "z") return new THREE.Vector3(0, 0, 1);
  const dominant = dominantAxis(flowVector);
  // Three.js and the FluidPeek stage use Y as the vertical axis. Only a
  // vertical inflow needs a different transverse direction.
  if (dominant === "y") return new THREE.Vector3(0, 0, 1);
  return new THREE.Vector3(0, 1, 0);
}

function findFluidSamplePoint(center, normal, grid, domain, mask, sdf, initialOffset, maxOffset) {
  const point = new THREE.Vector3();
  const steps = Math.max(1, Math.ceil(maxOffset / Math.max(initialOffset, EPSILON)));
  for (let step = 1; step <= steps; step += 1) {
    const distance = Math.min(maxOffset, initialOffset * step);
    point.copy(center).addScaledVector(normal, distance);
    if (!insideGrid(point, grid, domain)) continue;
    if (sdf) {
      if (sampleScalarTrilinear(sdf, grid, point, domain) > 0.05 * (domain?.cellSize || 1)) {
        return point.clone();
      }
      continue;
    }
    const maskValue = sampleScalarTrilinear(mask, grid, point, domain);
    if (maskValue >= 0.5) {
      return point.clone();
    }
  }
  return null;
}

function velocityGradient(velocity, grid, point, dx, domain) {
  const plus = new THREE.Vector3();
  const minus = new THREE.Vector3();
  const pPlus = new THREE.Vector3();
  const pMinus = new THREE.Vector3();
  const gradient = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];

  for (let axis = 0; axis < 3; axis += 1) {
    pPlus.copy(point).addScaledVector(AXES[axis], dx);
    pMinus.copy(point).addScaledVector(AXES[axis], -dx);
    sampleVectorTrilinear(velocity, grid, pPlus, plus, domain);
    sampleVectorTrilinear(velocity, grid, pMinus, minus, domain);
    gradient[0][axis] = (plus.x - minus.x) / (2 * dx);
    gradient[1][axis] = (plus.y - minus.y) / (2 * dx);
    gradient[2][axis] = (plus.z - minus.z) / (2 * dx);
  }

  return gradient;
}

function symmetricGradientTraction(gradient, normal, target) {
  const n = [normal.x, normal.y, normal.z];
  const traction = [0, 0, 0];
  for (let i = 0; i < 3; i += 1) {
    for (let j = 0; j < 3; j += 1) {
      traction[i] += (gradient[i][j] + gradient[j][i]) * n[j];
    }
  }
  return target.set(traction[0], traction[1], traction[2]);
}

function insideGrid(point, grid, domain) {
  const origin = domain?.origin || {
    x: -grid.x * 0.5,
    y: -grid.y * 0.5,
    z: -grid.z * 0.5,
  };
  const cellSize = domain?.cellSize || 1;
  return (
    point.x >= origin.x && point.x <= origin.x + grid.x * cellSize &&
    point.y >= origin.y && point.y <= origin.y + grid.y * cellSize &&
    point.z >= origin.z && point.z <= origin.z + grid.z * cellSize
  );
}

function sampleScalarTrilinear(field, grid, point, domain) {
  const s = gridSampleCoordinates(grid, point, domain);
  let value = 0;
  for (let dz = 0; dz <= 1; dz += 1) {
    const wz = dz ? s.tz : 1 - s.tz;
    const k = dz ? s.k1 : s.k0;
    for (let dy = 0; dy <= 1; dy += 1) {
      const wy = dy ? s.ty : 1 - s.ty;
      const j = dy ? s.j1 : s.j0;
      for (let dx = 0; dx <= 1; dx += 1) {
        const wx = dx ? s.tx : 1 - s.tx;
        const i = dx ? s.i1 : s.i0;
        value += field[index3(i, j, k, grid)] * wx * wy * wz;
      }
    }
  }
  return value;
}

function sampleVectorTrilinear(field, grid, point, target, domain) {
  const s = gridSampleCoordinates(grid, point, domain);
  target.set(0, 0, 0);
  for (let dz = 0; dz <= 1; dz += 1) {
    const wz = dz ? s.tz : 1 - s.tz;
    const k = dz ? s.k1 : s.k0;
    for (let dy = 0; dy <= 1; dy += 1) {
      const wy = dy ? s.ty : 1 - s.ty;
      const j = dy ? s.j1 : s.j0;
      for (let dx = 0; dx <= 1; dx += 1) {
        const wx = dx ? s.tx : 1 - s.tx;
        const i = dx ? s.i1 : s.i0;
        const weight = wx * wy * wz;
        const offset = index3(i, j, k, grid) * 4;
        target.x += field[offset + 0] * weight;
        target.y += field[offset + 1] * weight;
        target.z += field[offset + 2] * weight;
      }
    }
  }
  return target;
}

function gridSampleCoordinates(grid, point, domain) {
  const cellSize = domain?.cellSize || 1;
  const origin = domain?.origin || {
    x: -grid.x * cellSize * 0.5,
    y: -grid.y * cellSize * 0.5,
    z: -grid.z * cellSize * 0.5,
  };
  const x = clamp((point.x - origin.x) / cellSize - 0.5, 0, grid.x - 1);
  const y = clamp((point.y - origin.y) / cellSize - 0.5, 0, grid.y - 1);
  const z = clamp((point.z - origin.z) / cellSize - 0.5, 0, grid.z - 1);
  const i0 = Math.floor(x);
  const j0 = Math.floor(y);
  const k0 = Math.floor(z);
  return {
    i0,
    j0,
    k0,
    i1: Math.min(i0 + 1, grid.x - 1),
    j1: Math.min(j0 + 1, grid.y - 1),
    k1: Math.min(k0 + 1, grid.z - 1),
    tx: x - i0,
    ty: y - j0,
    tz: z - k0,
  };
}

function index3(i, j, k, grid) {
  return i + grid.x * (j + grid.y * k);
}

function vectorObject(vector) {
  return { x: vector.x, y: vector.y, z: vector.z };
}

function emptySurfaceForces(reason) {
  const result = {
    method: "surface-pressure-viscous-triangle-integral",
    valid: false,
    reason,
    density: 1,
    dynamicViscosity: 0,
    referenceArea: 1,
    automaticReferenceArea: null,
    requestedReferenceArea: null,
    referenceAreaMode: "auto",
    referenceAreaMethod: "unavailable",
    integratedArea: 0,
    totalSurfaceArea: 0,
    triangleCount: 0,
    sampledTriangleCount: 0,
    integratedTriangles: 0,
    skippedTriangles: 0,
    integratedTriangleWeight: 0,
    skippedTriangleWeight: 0,
    force: { x: 0, y: 0, z: 0 },
    pressureForce: { x: 0, y: 0, z: 0 },
    viscousForce: { x: 0, y: 0, z: 0 },
    drag: 0,
    lift: 0,
    coefficients: {
      cd: 0,
      cl: 0,
      pressureCd: 0,
      viscousCd: 0,
      pressureCl: 0,
      viscousCl: 0,
      referenceArea: 1,
    },
  };
  result.qualityGate = evaluateSurfaceForceReliability(result);
  result.reliable = false;
  return result;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}
