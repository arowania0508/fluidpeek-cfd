const EPSILON = 1e-12;

const DEFAULT_FORCE_THRESHOLDS = Object.freeze({
  minimumAreaCoverage: 0.97,
  minimumMultipointFraction: 0.9,
  minimumThreePointFraction: 0.55,
  maximumAbsCoefficient: 1000,
});

const DEFAULT_RESULT_THRESHOLDS = Object.freeze({
  maximumMassImbalance: 0.01,
  maximumDivergence: 1e-3,
  maximumCompositePressureRelativeResidual: 1e-3,
  maximumCompositeCellFluxImbalance: 1e-4,
  minimumSteadyFlowThroughTimes: 3,
  minimumUnsteadyFlowThroughTimes: 5,
});

export function estimateBoundaryLayerResolution({
  cellSize,
  characteristicLength,
  inletSpeed,
  density,
  dynamicViscosity,
} = {}) {
  const dx = Math.max(Number(cellSize) || 0, EPSILON);
  const length = Math.max(Number(characteristicLength) || 0, EPSILON);
  const speed = Math.max(Math.abs(Number(inletSpeed) || 0), EPSILON);
  const rho = Math.max(Number(density) || 0, EPSILON);
  const mu = Math.max(Number(dynamicViscosity) || 0, EPSILON);
  const reynolds = rho * speed * length / mu;
  const regime = reynolds < 5e5 ? "laminar-estimate" : "turbulent-estimate";
  const skinFrictionCoefficient = regime === "laminar-estimate"
    ? 0.664 / Math.sqrt(Math.max(reynolds, 1))
    : 0.026 / Math.pow(Math.max(reynolds, 1), 1 / 7);
  const frictionVelocity = speed * Math.sqrt(Math.max(skinFrictionCoefficient, 0) / 2);
  const firstCellCenterDistance = 0.5 * dx;
  const yPlus = rho * frictionVelocity * firstCellCenterDistance / mu;
  const wallUnit = mu / Math.max(rho * frictionVelocity, EPSILON);
  const requiredCellSizeYPlus1 = 2 * wallUnit;
  const requiredCellSizeYPlus30 = 60 * wallUnit;

  let status = "wall-resolved";
  let confidence = "high";
  if (yPlus > 300) {
    status = "under-resolved";
    confidence = "low";
  } else if (yPlus > 30) {
    status = "wall-model-required";
    confidence = "low";
  } else if (yPlus > 5) {
    status = "near-wall-transition";
    confidence = "medium";
  }

  return {
    method: "flat-plate-skin-friction-yplus-estimate",
    status,
    confidence,
    reynolds,
    regime,
    skinFrictionCoefficient,
    frictionVelocity,
    yPlus,
    firstCellCenterDistance,
    cellSize: dx,
    characteristicLength: length,
    cellsAcrossCharacteristic: length / dx,
    requiredCellSizeYPlus1,
    requiredCellSizeYPlus30,
    wallFunctionAvailable: true,
    wallFunction: "zero-storage-equilibrium-law-of-the-wall",
    note: status === "wall-resolved"
      ? "The estimated first-cell center is wall resolved; the viscous branch of the wall model is used."
      : status === "under-resolved"
        ? "The equilibrium wall model is active, but y+ above 300 still needs local refinement."
        : "The equilibrium wall model uses the existing SDF, so it adds no persistent per-cell field.",
  };
}

export function evaluateSurfaceForceReliability(surfaceForces, thresholds = {}) {
  const limits = { ...DEFAULT_FORCE_THRESHOLDS, ...thresholds };
  const coefficients = surfaceForces?.coefficients;
  const coefficientFinite = [coefficients?.cd, coefficients?.cl]
    .every((value) => Number.isFinite(Number(value)));
  const maximumAbsCoefficient = coefficientFinite
    ? Math.max(Math.abs(Number(coefficients.cd)), Math.abs(Number(coefficients.cl)))
    : Infinity;
  const integratedArea = finiteNonnegative(surfaceForces?.integratedArea);
  const totalSurfaceArea = finiteNonnegative(surfaceForces?.totalSurfaceArea);
  const integratedWeight = finiteNonnegative(surfaceForces?.integratedTriangleWeight);
  const triangleCount = finiteNonnegative(surfaceForces?.triangleCount);
  const areaCoverage = totalSurfaceArea > EPSILON
    ? clamp(integratedArea / totalSurfaceArea, 0, 1)
    : triangleCount > EPSILON
      ? clamp(integratedWeight / triangleCount, 0, 1)
      : 0;
  const sampleCounts = surfaceForces?.pressureSampleCounts || {};
  const onePoint = finiteNonnegative(sampleCounts.onePoint);
  const twoPoint = finiteNonnegative(sampleCounts.twoPoint);
  const threePoint = finiteNonnegative(sampleCounts.threePoint);
  const pressureSamples = onePoint + twoPoint + threePoint;
  const multipointFraction = pressureSamples > 0 ? (twoPoint + threePoint) / pressureSamples : 0;
  const threePointFraction = pressureSamples > 0 ? threePoint / pressureSamples : 0;
  const reasons = [];

  // Cut-wall tractions are integrated on physical wall polygons, not IBM probe rays.
  if (surfaceForces?.method === "static-cut-cell-wall-pressure-and-traction") {
    const samples = surfaceForces.surfaceSamples || [];
    const valid = samples.length > 0 && samples.every(s => s.sampleArea > 0 && Number.isFinite(s.cp) && Number.isFinite(s.pressurePa));
    if (!coefficientFinite || !valid) reasons.push(issue("force-unavailable", "Cut-wall force or pressure samples are invalid.", "fail"));
    if (maximumAbsCoefficient > limits.maximumAbsCoefficient) reasons.push(issue("force-outlier", "Cut-wall Cd/Cl exceed the numerical safety limit.", "fail"));
    if (areaCoverage < limits.minimumAreaCoverage) reasons.push(issue("surface-coverage", "Cut-wall integration is incomplete.", "fail"));
    if (surfaceForces.cutCellDiagnostics?.failed !== false) reasons.push(issue("cut-cell-audit", "Cut-cell conservation/positivity validation did not pass.", "fail"));
    reasons.push(issue("experimental-cut-cell", "Static convex Cut-cell SST: absolute Cd/Cp accuracy and grid convergence are not certified.", "review"));
    return {status:statusFromReasons(reasons),passed:false,coefficientFinite,maximumAbsCoefficient,areaCoverage,
      pressureSamples:samples.length,method:surfaceForces.method,thresholds:limits,reasons};
  }

  if (!coefficientFinite || pressureSamples === 0) {
    reasons.push(issue("force-unavailable", "Surface force integration did not produce finite Cd/Cl.", "fail"));
  }
  if (coefficientFinite && maximumAbsCoefficient > limits.maximumAbsCoefficient) {
    reasons.push(issue(
      "force-outlier",
      `Cd/Cl magnitude ${maximumAbsCoefficient.toExponential(2)} exceeds the numerical safety limit ${limits.maximumAbsCoefficient.toExponential(1)}.`,
      "fail",
    ));
  }
  if (areaCoverage < limits.minimumAreaCoverage) {
    reasons.push(issue(
      "surface-coverage",
      `Only ${(areaCoverage * 100).toFixed(1)}% of the sampled surface area contributed to the force integral.`,
      areaCoverage < 0.9 ? "fail" : "review",
    ));
  }
  if (multipointFraction < limits.minimumMultipointFraction) {
    reasons.push(issue(
      "pressure-sampling",
      `Only ${(multipointFraction * 100).toFixed(1)}% of wall-pressure samples used two or more fluid-side points.`,
      multipointFraction < 0.7 ? "fail" : "review",
    ));
  }
  if (threePointFraction < limits.minimumThreePointFraction) {
    reasons.push(issue(
      "pressure-extrapolation",
      `Three-point wall-pressure extrapolation covered ${(threePointFraction * 100).toFixed(1)}% of samples.`,
      "review",
    ));
  }

  const status = statusFromReasons(reasons);
  return {
    status,
    passed: status === "pass",
    coefficientFinite,
    maximumAbsCoefficient,
    areaCoverage,
    multipointFraction,
    threePointFraction,
    pressureSamples,
    thresholds: limits,
    reasons,
  };
}

export function summarizeCoefficientStability(history = [], {
  windowSize = 8,
  minimumSamples = 8,
  maximumRelativeDrift = 0.01,
  maximumRelativeDeviation = 0.03,
} = {}) {
  const valid = (Array.isArray(history) ? history : []).filter((sample) => (
    Number.isFinite(Number(sample?.cd)) && Number.isFinite(Number(sample?.cl))
  ));
  const requested = Math.max(4, Math.floor(Number(windowSize) || 8));
  const window = valid.slice(-requested);
  const required = Math.max(4, Math.floor(Number(minimumSamples) || 8));
  if (window.length < required) {
    return {
      valid: false,
      stable: false,
      sampleCount: window.length,
      requiredSamples: required,
      reason: `At least ${required} force samples are required; ${window.length} are available.`,
    };
  }

  const cd = coefficientStatistics(window.map((sample) => Number(sample.cd)), 0.02);
  const cl = coefficientStatistics(window.map((sample) => Number(sample.cl)), 0.05);
  const half = Math.floor(window.length / 2);
  const previous = window.slice(0, half);
  const recent = window.slice(half);
  cd.relativeDrift = relativeMeanDrift(previous, recent, "cd", 0.02);
  cl.relativeDrift = relativeMeanDrift(previous, recent, "cl", 0.05);
  const maximumDrift = Math.max(cd.relativeDrift, cl.relativeDrift);
  const maximumDeviation = Math.max(cd.relativeDeviation, cl.relativeDeviation);

  return {
    valid: true,
    stable: maximumDrift <= maximumRelativeDrift && maximumDeviation <= maximumRelativeDeviation,
    sampleCount: window.length,
    requiredSamples: required,
    maximumDrift,
    maximumDeviation,
    thresholds: { maximumRelativeDrift, maximumRelativeDeviation },
    cd,
    cl,
  };
}

export function evaluateResultReliability({
  surfaceForces = null,
  coefficientHistory = [],
  convergence = null,
  conservation = null,
  diagnostics = null,
  compositePressure = null,
  compositeTopology = null,
  analysisMode = "steady",
  adaptive = false,
  adaptiveFallback = false,
  flowThroughTimes = null,
  thresholds = {},
} = {}) {
  const limits = { ...DEFAULT_RESULT_THRESHOLDS, ...thresholds };
  const surface = evaluateSurfaceForceReliability(surfaceForces, thresholds.surface || {});
  const stability = summarizeCoefficientStability(coefficientHistory, thresholds.stability || {});
  const reasons = [...surface.reasons];
  const mode = String(analysisMode || "steady").toLowerCase();
  const massImbalance = finiteOrNull(conservation?.relativeMassImbalance);
  const compositeFluxImbalance = finiteOrNull(compositePressure?.normalizedCellFluxImbalance);
  const divergence = compositeFluxImbalance ?? finiteOrNull(diagnostics?.divergenceNormalizedL2);
  const truePressureRelativeResidual = finiteOrNull(
    compositePressure?.relativeResidual ?? diagnostics?.pressureRelativeResidual,
  );
  const displayedPressureMetric = truePressureRelativeResidual ?? finiteOrNull(diagnostics?.pressureNormalizedResidual);
  const pressureMetricKind = truePressureRelativeResidual !== null
    ? "pcg-relative-residual"
    : displayedPressureMetric !== null
      ? "scaled-pressure-residual"
      : "unavailable";

  if (adaptiveFallback) {
    reasons.push(issue("adaptive-fallback", "Adaptive blocks failed and the far-field fallback result was used.", "fail"));
  }
  if (massImbalance === null) {
    reasons.push(issue("mass-balance-missing", "Mass-balance diagnostics are unavailable.", "review"));
  } else if (massImbalance > limits.maximumMassImbalance) {
    reasons.push(issue(
      "mass-imbalance",
      `Mass imbalance is ${(massImbalance * 100).toFixed(2)}%; the quality target is ${(limits.maximumMassImbalance * 100).toFixed(2)}%.`,
      massImbalance > 0.05 ? "fail" : "review",
    ));
  }
  if (divergence === null) {
    reasons.push(issue("divergence-missing", "Normalized divergence diagnostics are unavailable.", "review"));
  } else if (divergence > limits.maximumDivergence) {
    reasons.push(issue(
      "divergence",
      `Normalized divergence is ${divergence.toExponential(2)}; the quality target is ${limits.maximumDivergence.toExponential(2)}.`,
      divergence > 0.05 ? "fail" : "review",
    ));
  }
  const hasCompositeDiagnostics = adaptive && compositePressure && compositeTopology;
  if (adaptive && !hasCompositeDiagnostics) {
    reasons.push(issue(
      "composite-conservation-pending",
      "Mass balance and residuals currently cover the base grid, not every AMR leaf cell.",
      "review",
    ));
  } else if (hasCompositeDiagnostics) {
    if (compositePressure.failed || compositePressure.exhausted || compositePressure.converged !== true) {
      reasons.push(issue(
        "composite-pressure-not-converged",
        "The all-leaf composite pressure solve did not satisfy its convergence criteria.",
        compositePressure.failed ? "fail" : "review",
      ));
    }
    if (truePressureRelativeResidual !== null &&
        truePressureRelativeResidual > limits.maximumCompositePressureRelativeResidual) {
      reasons.push(issue(
        "composite-pressure-residual",
        `Composite pressure relative residual is ${truePressureRelativeResidual.toExponential(2)}; ` +
          `the quality target is ${limits.maximumCompositePressureRelativeResidual.toExponential(2)}.`,
        "review",
      ));
    }
    if (compositeFluxImbalance === null) {
      reasons.push(issue(
        "composite-flux-missing",
        "The all-leaf face-flux imbalance diagnostic is unavailable.",
        "review",
      ));
    } else if (compositeFluxImbalance > limits.maximumCompositeCellFluxImbalance) {
      reasons.push(issue(
        "composite-flux-imbalance",
        `Normalized all-leaf face-flux imbalance is ${compositeFluxImbalance.toExponential(2)}; ` +
          `the quality target is ${limits.maximumCompositeCellFluxImbalance.toExponential(2)}.`,
        compositeFluxImbalance > 1e-2 ? "fail" : "review",
      ));
    }
    if (Number(compositeTopology.topologyHoles) > 0 || Number(compositeTopology.asymmetricEdges) > 0) {
      reasons.push(issue(
        "composite-topology-invalid",
        "The composite leaf connectivity contains an internal hole or asymmetric face connection.",
        "fail",
      ));
    }
  }
  if (mode === "steady" && convergence?.converged !== true) {
    reasons.push(issue("step-limit", "The steady run reached its step limit without satisfying every convergence criterion.", "review"));
  }
  if (!stability.valid) {
    reasons.push(issue("force-history-short", stability.reason, "review"));
  } else if (mode === "steady" && !stability.stable) {
    reasons.push(issue(
      "force-drift",
      `Cd/Cl history is still changing (max drift ${(stability.maximumDrift * 100).toFixed(2)}%).`,
      "review",
    ));
  }

  const elapsedFlowThroughTimes = finiteOrNull(flowThroughTimes);
  const requiredFlowThroughTimes = mode === "unsteady"
    ? limits.minimumUnsteadyFlowThroughTimes
    : limits.minimumSteadyFlowThroughTimes;
  if (elapsedFlowThroughTimes === null) {
    reasons.push(issue("flow-time-missing", "Elapsed flow-through time could not be determined.", "review"));
  } else if (elapsedFlowThroughTimes < requiredFlowThroughTimes) {
    reasons.push(issue(
      "flow-time-short",
      `The run covers ${elapsedFlowThroughTimes.toFixed(2)} C/U; at least ${requiredFlowThroughTimes.toFixed(1)} C/U is required by this quality gate.`,
      "review",
    ));
  }

  const status = statusFromReasons(reasons);
  return {
    status,
    label: status === "pass" ? "Quality checks passed" : status === "fail" ? "Unreliable result" : "Review required",
    usable: surface.coefficientFinite && status !== "fail",
    reasons,
    surface,
    stability,
    massImbalance,
    divergence,
    pressureMetric: displayedPressureMetric,
    pressureMetricKind,
    flowThroughTimes: elapsedFlowThroughTimes,
    requiredFlowThroughTimes,
    compositePressure: hasCompositeDiagnostics ? compositePressure : null,
    compositeTopology: hasCompositeDiagnostics ? compositeTopology : null,
    conservationScope: hasCompositeDiagnostics
      ? "all-leaf-composite"
      : adaptive ? "base-grid-only" : "full-grid",
    note: "A passed quality gate checks numerical consistency only; it is not experimental validation.",
  };
}

function coefficientStatistics(values, absoluteFloor) {
  const count = values.length;
  const mean = values.reduce((sum, value) => sum + value, 0) / Math.max(count, 1);
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / Math.max(count - 1, 1);
  const standardDeviation = Math.sqrt(Math.max(variance, 0));
  const reference = Math.max(Math.abs(mean), absoluteFloor);
  return {
    mean,
    standardDeviation,
    standardError: standardDeviation / Math.sqrt(Math.max(count, 1)),
    relativeDeviation: standardDeviation / reference,
    minimum: Math.min(...values),
    maximum: Math.max(...values),
  };
}

function relativeMeanDrift(previous, recent, key, absoluteFloor) {
  const mean = (samples) => samples.reduce((sum, sample) => sum + Number(sample[key]), 0) /
    Math.max(samples.length, 1);
  const before = mean(previous);
  const after = mean(recent);
  return Math.abs(after - before) / Math.max(Math.abs(before), Math.abs(after), absoluteFloor);
}

function issue(code, message, severity) {
  return { code, message, severity };
}

function statusFromReasons(reasons) {
  if (reasons.some((entry) => entry.severity === "fail")) return "fail";
  if (reasons.length > 0) return "review";
  return "pass";
}

function finiteNonnegative(value) {
  const number = Number(value);
  return Number.isFinite(number) ? Math.max(0, number) : 0;
}

function finiteOrNull(value) {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function clamp(value, minimum, maximum) {
  return Math.max(minimum, Math.min(maximum, value));
}
