export const DEFAULT_GRID = Object.freeze({ x: 64, y: 40, z: 32 });

export const DEFAULT_SOLVER_OPTIONS = Object.freeze({
  dt: 0.04,
  dx: 1.0,
  density: 1.0,
  viscosity: 1.5e-5,
  turbulenceModel: "auto",
  lesModel: "none",
  smagorinskyConstant: 0.17,
  waleConstant: 0.325,
  lesMaxViscosityRatio: 100,
  turbulenceIntensity: 0.05,
  turbulenceLengthScale: 0,
  sstBetaStar: 0.09,
  sstA1: 0.31,
  sstMaxViscosityRatio: 1000,
  advectionScheme: "bfecc",
  ibmRelaxation: 0.82,
  wallModel: "equilibrium",
  wallModelKappa: 0.41,
  wallModelE: 9.8,
  minimumCutCellVolumeFraction: 0.125,
  compositePressureCycles: 1,
  compositePressureSmoothingIterations: 10,
  compositePressureIterations: 256,
  compositePressureTolerance: 1e-10,
  compositePressureRelativeTolerance: 1e-4,
  validationMassTolerance: 0.03,
  validationDivergenceTolerance: 0.05,
  pressureSolver: "pcg",
  pressureOmega: 1.72,
  pressureIterations: 40,
  pressureTolerance: 5e-5,
  pressureRelativeTolerance: 5e-4,
  pressureReliableUpdateInterval: 24,
  pressureMaxIterationMultiplier: 1.25,
  massConservationEnabled: true,
  massConservationIterations: 12,
  massConservationAbsoluteTolerance: 1e-6,
  massConservationRelativeTolerance: 1e-3,
  diffusionIterations: 1,
  diffusionSafety: 0.99999,
  allowZeroDiffusion: false,
  inletSpeed: 1.0,
  flow: "+x",
  groundEnabled: false,
  groundDirection: "-y",
  computeMode: "local",
  distributedOptIn: false,
  distributedTransport: "boundary-spectral",
  distributedBoundaryModes: 12,
  analysisMode: "steady",
  autoTimeStep: true,
  cflTarget: 1.0,
  timeStepGrowth: 1.25,
  timeStepRefinement: 1,
  minDt: 0.002,
  maxDt: 0.04,
  convergenceMinSteps: 260,
  convergenceMaxSteps: 520,
  convergenceCheckInterval: 20,
  convergenceStableChecks: 3,
  divergenceTolerance: 1e-3,
  steadyVelocityTolerance: 0.01,
  coefficientTolerance: 0.005,
  coefficientAverageWindow: 8,
  coefficientConvergenceWindow: 8,
  coefficientSampleInterval: 40,
  unsteadySteps: 560,
  unsteadySampleInterval: 20,
});

export const SHADER_FILES = Object.freeze({
  advect: "advect.wgsl?v=20261010-amr-resident1",
  advectReverse: "advectReverse.wgsl?v=20261010-amr-resident1",
  advectCorrect: "advectCorrect.wgsl?v=20261010-amr-resident1",
  sstTurbulence: "sstTurbulence.wgsl?v=20261018-boundary1",
  diffuse: "diffuse.wgsl?v=20261122-explicit1",
  divergence: "divergence.wgsl?v=20261010-amr-resident1",
  jacobiPressure: "jacobiPressure.wgsl?v=20261018-boundary1",
  redBlackPressure: "redBlackPressure.wgsl?v=20261018-boundary1",
  pcgInit: "pcgInit.wgsl?v=20261018-boundary1",
  applyLaplacian: "applyLaplacian.wgsl?v=20261018-boundary1",
  pcgUpdateResidual: "pcgUpdateResidual.wgsl?v=20261018-boundary1",
  massPcgInit: "massPcgInit.wgsl?v=20261018-boundary1",
  massApplyLaplacian: "massApplyLaplacian.wgsl?v=20261018-boundary1",
  massPcgUpdateResidual: "massPcgUpdateResidual.wgsl?v=20261018-boundary1",
  pcgUpdateDirection: "pcgUpdateDirection.wgsl?v=20261018-boundary1",
  pcgDotProductReduce: "pcgDotProductReduce.wgsl?v=20261018-boundary1",
  pcgPrepare: "pcgPrepare.wgsl?v=20261010-gpu-resident1",
  pcgComputeAlpha: "pcgComputeAlpha.wgsl?v=20261010-gpu-resident1",
  pcgComputeBeta: "pcgComputeBeta.wgsl?v=20261010-gpu-resident1",
  poissonResidual: "poissonResidual.wgsl?v=20261018-boundary1",
  dotProductReduce: "dotProductReduce.wgsl",
  speedReduce: "speedReduce.wgsl",
  massFluxReduce: "massFluxReduce.wgsl?v=20261016-gpu-conservation1",
  sumPartialsReduce: "sumPartialsReduce.wgsl?v=20261008-readback1",
  speedPartialsReduce: "speedPartialsReduce.wgsl?v=20261008-readback1",
  project: "project.wgsl?v=20261010-amr-resident1",
  addPressureCorrection: "addPressureCorrection.wgsl?v=20261018-boundary1",
  ibm: "ibm.wgsl?v=20261020-equilibrium-normal1",
  boundary: "boundary.wgsl?v=20261013-ground-flow1",
  amrProlongateFlow: "amrProlongateFlow.wgsl?v=20261017-gpu-amr1",
  amrProlongateTurbulence: "amrProlongateTurbulence.wgsl?v=20261017-gpu-amr1",
  amrRestrictVelocity: "amrRestrictVelocity.wgsl?v=20261017-gpu-amr1",
  amrRestrictPressure: "amrRestrictPressure.wgsl?v=20261017-gpu-amr1",
  amrRestrictTurbulence: "amrRestrictTurbulence.wgsl?v=20261017-gpu-amr1",
  amrRefluxVelocity: "amrRefluxVelocity.wgsl?v=20261019-amr-pressurefix1",
});

export function parseGrid(value) {
  const [x, y, z] = String(value)
    .split("x")
    .map((item) => Number.parseInt(item, 10));

  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return { ...DEFAULT_GRID };
  }

  return {
    x: Math.max(8, x),
    y: Math.max(8, y),
    z: Math.max(4, z),
  };
}

export function flowToVector(flow, speed) {
  const magnitude = Number.isFinite(speed) ? speed : DEFAULT_SOLVER_OPTIONS.inletSpeed;
  const normalized = String(flow || DEFAULT_SOLVER_OPTIONS.flow).trim().toLowerCase();
  const sign = normalized.startsWith("-") ? -1 : 1;
  const axis = normalized.at(-1);
  const vector = [0, 0, 0];
  const axisIndex = axis === "y" ? 1 : axis === "z" ? 2 : 0;
  vector[axisIndex] = sign * magnitude;
  return vector;
}

export function flowAxisIndex(flow) {
  const axis = String(flow || DEFAULT_SOLVER_OPTIONS.flow).trim().toLowerCase().at(-1);
  if (axis === "y") return 1;
  if (axis === "z") return 2;
  return 0;
}

export function flowSignPositive(flow) {
  return String(flow || DEFAULT_SOLVER_OPTIONS.flow).trim().startsWith("-") ? 0 : 1;
}

export function groundFaceCode(enabled, direction, flow = null) {
  if (!enabled) return 0;
  const normalized = String(direction || "-y").toLowerCase();
  const code = ({ "-x": 1, "+x": 2, "-y": 3, "+y": 4, "-z": 5, "+z": 6 })[normalized] || 0;
  if (flow != null && code > 0) {
    const groundAxis = code <= 2 ? 0 : code <= 4 ? 1 : 2;
    if (groundAxis === flowAxisIndex(flow)) return 0;
  }
  return code;
}

export function groundConflictsWithFlow(enabled, direction, flow) {
  if (!enabled) return false;
  return groundFaceCode(true, direction) > 0 && groundFaceCode(true, direction, flow) === 0;
}

export function groundDistanceOffsetCells(grid, domain, options = {}) {
  const face = groundFaceCode(options.groundEnabled, options.groundDirection, options.flow);
  if (!face) return 0;
  const axis = ['x', 'y', 'z'][Math.floor((face - 1) / 2)];
  const root = options.groundDomain || domain;
  if (root === domain) return 0;
  const dx = Number(domain.cellSize || options.dx);
  const origin = Number(domain.origin[axis]);
  const plane = Number(root.origin[axis]) + (face % 2 === 0 ? Number(root.size[axis]) : 0);
  // Keep the offset in cell units to avoid cancellation at aligned halo/core boundaries.
  return face % 2 === 1
    ? (origin - plane) / dx
    : (plane - origin) / dx - Number(grid[axis]);
}
