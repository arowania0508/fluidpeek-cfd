import { WebGPUFluidSolver } from "./WebGPUFluidSolver.js?v=20261022-momentum1";
import { parseGeometryFile, summarizeGeometryObject } from "./GeometryAssetLoader.js";
import {
  buildMaskFromObject,
  createSphereSignedDistance,
  maskFromSignedDistance,
  normalizeObjectToGrid,
} from "./GeometryMaskBuilder.js?v=20261023-geometry-bvh1";
import { computeFlowAnalysis } from "./FlowAnalysis.js";
import { computeConservationDiagnostics } from "./ConservationDiagnostics.js?v=20261009-conservative1";
import { runOperatorValidationSuite, validateSimulationFields } from "./ValidationSuite.js?v=20261009-conservative1";
import { computeSurfaceForceCoefficients } from "./SurfaceForceIntegrator.js?v=20261022-momentum1";
import { DistributedBoundarySession } from "./distributed/DistributedBoundarySession.js";
import { relativeVelocityFieldChange } from "./ConvergenceMetrics.js?v=20261006-convergence1";
export { relativeVelocityFieldChange } from "./ConvergenceMetrics.js?v=20261006-convergence1";
export {
  flowModelDisplayName,
  selectAutomaticFlowModel,
} from "./FlowModelPolicy.js?v=20261017-auto-sst1";
export {
  estimateBoundaryLayerResolution,
  evaluateResultReliability,
  evaluateSurfaceForceReliability,
  summarizeCoefficientStability,
} from "./QualityDiagnostics.js?v=20261019-force-guard1";
export {
  createPhysicalCartesianGrid,
  lengthUnitScale,
} from "./PhysicalGrid.js?v=20261003-physical-grid1";
export {
  createBlockDecomposition,
  decompositionSummary,
} from "./distributed/BlockDecomposer.js?v=20261003-distributed1";
export {
  adaptiveMeshSummary,
  createBudgetedAdaptiveMesh,
} from "./AdaptiveMeshPlanner.js?v=20261025-wake-preview1";
export { runStaticAdaptiveRefinement } from "./StaticAdaptiveRefinementSolver.js?v=20261022-momentum1";
export { runStaticCoupledAdaptiveSimulation } from "./StaticCoupledAdaptiveSolver.js?v=run-status1";
export { DistributedSchwarzCoordinator } from "./distributed/DistributedSchwarzCoordinator.js?v=20261018-boundary1";
export { DistributedFullStepCoordinator } from "./distributed/DistributedFullStepCoordinator.js?v=20261018-boundary1";
export { computeConservationDiagnostics } from "./ConservationDiagnostics.js?v=20261009-conservative1";
export { runOperatorValidationSuite, validateSimulationFields } from "./ValidationSuite.js?v=20261009-conservative1";

const OPERATOR_VALIDATION = runOperatorValidationSuite();

export class GeometryAwareFluidSolver {
  constructor({ grid, domain, options, gpuContext = null } = {}) {
    this.fluid = new WebGPUFluidSolver({ grid, domain, options, gpuContext });
    this.geometryObject = null;
    this.geometryAsset = null;
    this.geometryStats = null;
    this.maskStats = null;
    this.currentFields = null;
    this.currentAnalysis = null;
    this.coefficientHistory = [];
    this.conservationHistory = [];
    this.lastDiagnostics = null;
    this.lastConvergence = null;
    this.lastRunSummary = null;
    this.previousVelocityDiagnostic = null;
    this.lastVelocityRelativeChange = null;
    this.convergenceStreak = 0;
    this.distributedSession = new DistributedBoundarySession();
    this.#syncDistributedSession();
  }

  get grid() {
    return this.fluid.grid;
  }

  get options() {
    return this.fluid.options;
  }

  get stepCount() {
    return this.fluid.stepCount;
  }

  get gpuContext() {
    return this.fluid.getGpuContext();
  }

  async initialize() {
    await this.fluid.initialize();
  }

  async resize(grid, domain = null) {
    await this.fluid.resize(grid, domain);
    if (this.geometryObject) {
      await this.applyGeometryObject(this.geometryObject, {
        normalize: true,
        asset: this.geometryAsset,
      });
    }
  }

  setOptions(options) {
    this.fluid.setOptions(options);
    this.#syncDistributedSession();
  }

  setDistributedPressureSolver(callback) {
    this.fluid.setDistributedPressureSolver(callback);
  }

  setDistributedStepSolver(callback) {
    this.fluid.setDistributedStepSolver(callback);
  }

  advance(substeps = 1) {
    this.fluid.advance(substeps);
  }

  async advanceAsync(substeps = 1) {
    await this.fluid.advanceAsync(substeps);
  }

  async advanceConverged({
    maxSteps = this.options.convergenceMaxSteps,
    minSteps = this.options.convergenceMinSteps,
    chunkSteps = this.options.convergenceCheckInterval,
    sampleIntervalSteps = this.options.coefficientSampleInterval,
    analyzeFields = true,
    onProgress = null,
  } = {}) {
    const maxStepCount = Math.max(1, Math.floor(maxSteps || 1));
    const minStepCount = Math.max(0, Math.floor(minSteps || 0));
    const chunk = Math.max(1, Math.floor(chunkSteps || 1));
    const sampleInterval = Math.max(1, Math.floor(sampleIntervalSteps || chunk));
    let done = 0;

    while (done < maxStepCount) {
      const stepChunk = Math.min(chunk, maxStepCount - done);
      await this.advanceAsync(stepChunk);
      done += stepChunk;

      const shouldSample = done < maxStepCount && done % sampleInterval === 0;
      if (shouldSample && analyzeFields) {
        await this.readFields({ retain: false });
      }

      const diagnostics = await this.fluid.computeDiagnostics();
      this.#updateVelocityConvergence(diagnostics);
      this.lastDiagnostics = diagnostics;
      const convergence = this.#evaluateConvergence({
        diagnostics,
        done,
        minSteps: minStepCount,
        maxSteps: maxStepCount,
      });
      this.lastConvergence = convergence;
      this.lastRunSummary = {
        analysisMode: "steady",
        done,
        maxSteps: maxStepCount,
        step: this.stepCount,
        time: this.fluid.timeSeconds,
        finished: convergence.finished,
        converged: convergence.converged,
      };
      if (this.currentAnalysis) {
        this.currentAnalysis.convergence = convergence;
        this.currentAnalysis.diagnostics = diagnostics;
        this.currentAnalysis.run = this.lastRunSummary;
      }

      onProgress?.({
        done,
        maxSteps: maxStepCount,
        diagnostics,
        convergence,
        run: this.lastRunSummary,
        coefficientAverages: this.coefficientAverages(),
        fields: null,
      });

      if (convergence.finished) {
        break;
      }
    }

    const fields = analyzeFields
      ? await this.readFields({ retain: true })
      : await this.fluid.readFields({ velocity: true, pressure: true, mask: false, sdf: true });
    fields.analysis ||= {};
    if (this.lastConvergence && fields.analysis) {
      fields.analysis.convergence = this.lastConvergence;
      fields.analysis.diagnostics = this.lastDiagnostics;
      fields.analysis.run = this.lastRunSummary;
    }
    return fields;
  }

  async advanceUnsteady({
    steps = this.options.unsteadySteps,
    chunkSteps = this.options.unsteadySampleInterval,
    sampleIntervalSteps = this.options.coefficientSampleInterval,
    analyzeFields = true,
    onProgress = null,
  } = {}) {
    const targetSteps = Math.max(1, Math.floor(steps || 1));
    const chunk = Math.max(1, Math.floor(chunkSteps || 1));
    const sampleInterval = Math.max(1, Math.floor(sampleIntervalSteps || chunk));
    let done = 0;

    this.lastConvergence = null;
    while (done < targetSteps) {
      const stepChunk = Math.min(chunk, targetSteps - done);
      await this.advanceAsync(stepChunk);
      done += stepChunk;

      const shouldSample = done < targetSteps && done % sampleInterval === 0;
      if (shouldSample && analyzeFields) {
        await this.readFields({ retain: false });
      }

      const diagnostics = await this.fluid.computeDiagnostics();
      this.#updateVelocityConvergence(diagnostics);
      this.lastDiagnostics = diagnostics;
      this.lastRunSummary = {
        analysisMode: "unsteady",
        done,
        maxSteps: targetSteps,
        step: this.stepCount,
        time: this.fluid.timeSeconds,
        finished: done >= targetSteps,
        converged: false,
        coefficientAverages: this.coefficientAverages(),
      };
      if (this.currentAnalysis) {
        this.currentAnalysis.diagnostics = diagnostics;
        this.currentAnalysis.run = this.lastRunSummary;
      }

      onProgress?.({
        done,
        maxSteps: targetSteps,
        diagnostics,
        run: this.lastRunSummary,
        coefficientAverages: this.coefficientAverages(),
        fields: null,
      });
    }

    const fields = analyzeFields
      ? await this.readFields({ retain: true })
      : await this.fluid.readFields({ velocity: true, pressure: true, mask: false, sdf: true });
    fields.analysis ||= {};
    if (fields.analysis) {
      fields.analysis.diagnostics = this.lastDiagnostics;
      fields.analysis.run = this.lastRunSummary;
      fields.analysis.convergence = null;
    }
    return fields;
  }

  resetFields() {
    this.fluid.resetFields();
    this.resetCoefficientHistory();
  }

  writeFields(fields, { preserveStep = true } = {}) {
    this.fluid.writeFields({
      velocity: fields?.velocity,
      pressure: fields?.pressure,
      step: preserveStep ? fields?.step : null,
      time: preserveStep ? fields?.time : null,
    });
    this.currentFields = null;
  }

  async setDefaultSphere() {
    const sdfOptions = {
      origin: this.fluid.domain.origin,
      cellSize: this.fluid.domain.cellSize,
    };
    const sdf = createSphereSignedDistance(this.grid, sdfOptions);
    const mask = maskFromSignedDistance(sdf);
    this.fluid.setSignedDistance(sdf);
    this.fluid.setMask(mask);
    this.fluid.resetFields();
    this.resetCoefficientHistory();
    this.geometryObject = null;
    this.geometryAsset = { name: "default sphere", format: "procedural" };
    this.geometryStats = {
      meshes: 1,
      vertices: 0,
      triangles: 0,
      projectedArea: {
        x: Math.max(this.grid.y * this.grid.z * 0.08, 1),
        y: Math.max(this.grid.x * this.grid.z * 0.08, 1),
        z: Math.max(this.grid.x * this.grid.y * 0.08, 1),
      },
    };
    this.maskStats = {
      solidCells: countSolidCells(mask),
      triangles: 0,
      boundaryCells: countBoundaryCells(sdf),
      mode: "procedural sphere sdf",
      sdf: "analytic",
      signMode: "analytic",
    };
    return this.describeGeometry();
  }

  async loadGeometryFile(file, options = {}) {
    const asset = await parseGeometryFile(file);
    const unitScale = Math.max(Number(options.unitScale) || 1, 1e-12);
    if (unitScale !== 1) {
      asset.object.scale.multiplyScalar(unitScale);
      asset.object.updateWorldMatrix(true, true);
    }
    asset.unitScaleToMeters = unitScale;
    return this.applyGeometryObject(asset.object, {
      ...options,
      asset,
      normalize: options.normalize ?? true,
    });
  }

  async applyGeometryObject(object, {
    asset = null,
    normalize = true,
    maskOptions = {},
    deferFixedAmrGeometry = false,
  } = {}) {
    if (normalize) {
      normalizeObjectToGrid(object, this.grid);
    }

    if (this.options.boundaryMethod === "cut-cell" || deferFixedAmrGeometry) {
      this.geometryObject = object;
      this.geometryAsset = asset || { name: "custom geometry", format: "object" };
      this.geometryStats = summarizeGeometryObject(object);
      this.maskStats = { mode: deferFixedAmrGeometry ? "gpu-amr-pending" : "static-cut-cell-pending",
        solidCells: 0, boundaryCells: 0 };
      this.resetCoefficientHistory();
      return this.describeGeometry();
    }

    const geometryStats = summarizeGeometryObject(object);
    const physicalMaskOptions = {
      origin: this.fluid.domain.origin,
      cellSize: this.fluid.domain.cellSize,
      minimumFluidFraction: this.fluid.options.minimumCutCellVolumeFraction,
      ...maskOptions,
    };
    const { mask, sdf, stats: maskStats } = await buildMaskFromObject(
      object,
      this.grid,
      physicalMaskOptions,
    );

    this.geometryObject = object;
    this.geometryAsset = asset || this.geometryAsset || { name: "custom geometry", format: "object" };
    this.geometryStats = geometryStats;
    this.maskStats = maskStats;
    this.fluid.setSignedDistance(sdf);
    this.fluid.setMask(mask);
    this.fluid.resetFields();
    this.resetCoefficientHistory();

    return this.describeGeometry();
  }

  async readFields(options = {}) {
    const { retain = true, ...fieldOptions } = options;
    const fields = await this.fluid.readFields(fieldOptions);
    const surfaceForces = computeSurfaceForceCoefficients(
      fields,
      this.fluid.options,
      this.geometryObject,
      this.geometryStats,
    );
    const analysis = computeFlowAnalysis(
      fields,
      this.fluid.options,
      this.geometryStats,
      surfaceForces,
    );
    this.#recordCoefficientSample(analysis);
    analysis.coefficientHistory = [...this.coefficientHistory];
    analysis.coefficientAverages = this.coefficientAverages();
    analysis.diagnostics = this.lastDiagnostics || this.fluid.lastDiagnostics;
    analysis.convergence = this.lastConvergence;
    analysis.run = this.lastRunSummary;
    analysis.analysisMode =
      this.options.analysisMode || this.lastRunSummary?.analysisMode || "steady";
    analysis.conservation = computeConservationDiagnostics(fields, this.fluid.options);
    const conservationSample = {
      step: this.stepCount,
      time: this.fluid.timeSeconds,
      massIn: analysis.conservation.massIn,
      massOut: analysis.conservation.massOut,
      relativeMassImbalance: analysis.conservation.relativeMassImbalance,
      divergenceL2: analysis.conservation.divergenceL2,
      momentum: analysis.conservation.momentum,
    };
    if (this.conservationHistory.at(-1)?.step === this.stepCount) {
      this.conservationHistory[this.conservationHistory.length - 1] = conservationSample;
    } else {
      this.conservationHistory.push(conservationSample);
    }
    if (this.conservationHistory.length > 64) this.conservationHistory.splice(0, this.conservationHistory.length - 64);
    analysis.conservationHistory = [...this.conservationHistory];
    if (this.lastDiagnostics) this.lastDiagnostics.conservation = analysis.conservation;
    analysis.validation = {
      runtime: validateSimulationFields(fields, this.fluid.options, analysis.conservation),
      operators: OPERATOR_VALIDATION,
    };
    const distributed = this.distributedSession.prepareBoundaryExchange(fields);
    const distributedPressure = this.fluid.lastPressureSolve?.requestedSolver === "distributed-overlapping-jacobi" ||
      this.fluid.lastPressureSolve?.solver === "distributed-overlapping-jacobi"
      ? this.fluid.lastPressureSolve
      : null;
    analysis.distributed = {
      enabled: distributed.enabled || !!distributedPressure,
      shared: distributedPressure
        ? Number(distributedPressure.distributedStats?.remoteSteps || 0) > 0
        : distributed.shared,
      reason: distributedPressure?.fallback ? "remote pressure solve unavailable; local PCG used" : distributed.reason,
      transport: distributedPressure ? "gzip-binary-fields" : distributed.transport,
      method: distributedPressure ? "overlapping-block-Schwarz-Jacobi" : distributed.method,
      planeCount: distributed.planeCount,
      modeCount: distributed.modeCount,
      estimatedBytes: distributed.estimatedBytes,
      step: distributed.step,
      time: distributed.time,
      pressureSolve: distributedPressure,
    };
    analysis.readback = {
      ...this.fluid.getReadbackStats(),
      lastFieldBytes: fields.readback?.bytes || 0,
      maskSource: fields.readback?.maskSource || "none",
    };
    this.currentAnalysis = analysis;
    if (retain) this.currentFields = fields;
    return {
      ...fields,
      analysis,
      geometry: this.describeGeometry(),
    };
  }

  resetCoefficientHistory() {
    this.coefficientHistory = [];
    this.conservationHistory = [];
    this.lastDiagnostics = null;
    this.lastConvergence = null;
    this.lastRunSummary = null;
    this.previousVelocityDiagnostic = null;
    this.lastVelocityRelativeChange = null;
    this.convergenceStreak = 0;
  }

  coefficientAverages(windowSize = this.options.coefficientAverageWindow) {
    const samples = this.coefficientHistory.filter((sample) => (
      Number.isFinite(sample.cd) && Number.isFinite(sample.cl)
    ));
    if (samples.length === 0) {
      return null;
    }
    const size = Math.max(1, Math.floor(windowSize || samples.length));
    const window = samples.slice(-size);
    const sums = window.reduce((acc, sample) => {
      acc.cd += sample.cd;
      acc.cl += sample.cl;
      acc.pressureCd += sample.pressureCd || 0;
      acc.viscousCd += sample.viscousCd || 0;
      acc.pressureCl += sample.pressureCl || 0;
      acc.viscousCl += sample.viscousCl || 0;
      return acc;
    }, {
      cd: 0,
      cl: 0,
      pressureCd: 0,
      viscousCd: 0,
      pressureCl: 0,
      viscousCl: 0,
    });
    const inv = 1 / window.length;
    return {
      sampleCount: window.length,
      firstStep: window[0]?.step ?? 0,
      lastStep: window.at(-1)?.step ?? 0,
      cd: sums.cd * inv,
      cl: sums.cl * inv,
      pressureCd: sums.pressureCd * inv,
      viscousCd: sums.viscousCd * inv,
      pressureCl: sums.pressureCl * inv,
      viscousCl: sums.viscousCl * inv,
    };
  }

  describeGeometry() {
    return {
      asset: this.geometryAsset,
      geometryStats: this.geometryStats,
      maskStats: this.maskStats,
      domain: this.fluid.domain,
    };
  }

  #recordCoefficientSample(analysis) {
    const coefficients = analysis?.coefficients;
    if (!coefficients || !Number.isFinite(coefficients.cd) || !Number.isFinite(coefficients.cl)) {
      return;
    }
    const step = this.stepCount;
    if (this.coefficientHistory.at(-1)?.step === step) {
      return;
    }

    this.coefficientHistory.push({
      step,
      time: this.fluid.timeSeconds,
      cd: coefficients.cd,
      cl: coefficients.cl,
      pressureCd: coefficients.pressureCd,
      viscousCd: coefficients.viscousCd,
      pressureCl: coefficients.pressureCl,
      viscousCl: coefficients.viscousCl,
      referenceArea: coefficients.referenceArea,
    });

    const maxSamples = Math.max(20, Math.floor((this.options.coefficientAverageWindow || 20) * 4));
    if (this.coefficientHistory.length > maxSamples) {
      this.coefficientHistory.splice(0, this.coefficientHistory.length - maxSamples);
    }
  }

  #updateVelocityConvergence(diagnostics) {
    const current = {
      meanSpeed: Number(diagnostics?.meanSpeed),
      maxSpeed: Number(diagnostics?.maxSpeed),
    };
    const previous = this.previousVelocityDiagnostic;
    if (
      previous &&
      Number.isFinite(current.meanSpeed) &&
      Number.isFinite(current.maxSpeed)
    ) {
      const meanDelta = current.meanSpeed - previous.meanSpeed;
      const maxDelta = current.maxSpeed - previous.maxSpeed;
      const reference = current.meanSpeed * current.meanSpeed + current.maxSpeed * current.maxSpeed;
      this.lastVelocityRelativeChange = Math.sqrt(
        (meanDelta * meanDelta + maxDelta * maxDelta) / Math.max(reference, 1e-20),
      );
    } else {
      this.lastVelocityRelativeChange = null;
    }
    this.previousVelocityDiagnostic = current;
  }

  #evaluateConvergence({ diagnostics, done, minSteps, maxSteps }) {
    diagnostics.velocityRelativeChange = this.lastVelocityRelativeChange;
    const averages = this.coefficientAverages();
    const coefficientChange = coefficientWindowChange(
      this.coefficientHistory,
      this.options.coefficientConvergenceWindow,
    );
    const pressureTolerance = Math.max(
      Number(this.options.pressureTolerance) || 1e-4,
      1e-12,
    );
    const pressureRelativeTolerance = Math.max(
      Number(this.options.pressureRelativeTolerance) || 5e-4,
      0,
    );
    const divergenceTolerance = Math.max(
      Number(this.options.divergenceTolerance) || 2e-3,
      1e-12,
    );
    const massTolerance = Math.max(
      Number(this.options.validationMassTolerance) || 0.03,
      1e-12,
    );
    const coefficientTolerance = Math.max(
      Number(this.options.coefficientTolerance) || 0.01,
      0,
    );
    const velocityTolerance = Math.max(
      Number(this.options.steadyVelocityTolerance) || 0.01,
      0,
    );
    const pressureRelativeResidual = Number(diagnostics?.pressureRelativeResidual);
    const pressureNormalizedResidual = Number(diagnostics?.pressureNormalizedResidual);
    const pressureAbsoluteOk = Number.isFinite(diagnostics?.pressureResidualL2) &&
      diagnostics.pressureResidualL2 <= pressureTolerance;
    const pressureRelativeOk = Number.isFinite(pressureNormalizedResidual) &&
      pressureNormalizedResidual <= pressureRelativeTolerance;
    const pressureSolverOk = diagnostics?.pressureSolve?.converged !== false;
    const pressureOk = pressureSolverOk && (pressureAbsoluteOk || pressureRelativeOk);
    const divergenceOk = Number.isFinite(diagnostics?.divergenceNormalizedL2) &&
      diagnostics.divergenceNormalizedL2 <= divergenceTolerance;
    const massOk = Number.isFinite(diagnostics?.relativeMassImbalance) &&
      diagnostics.relativeMassImbalance <= massTolerance;
    const velocityOk = Number.isFinite(this.lastVelocityRelativeChange) &&
      this.lastVelocityRelativeChange <= velocityTolerance;
    const coefficientOk = coefficientChange.valid &&
      coefficientChange.maxChange <= coefficientTolerance;
    const enoughSteps = done >= minSteps;
    const reachedMax = done >= maxSteps;
    const stableChecksRequired = Math.max(
      1,
      Math.floor(Number(this.options.convergenceStableChecks) || 1),
    );
    const instantaneouslyConverged = enoughSteps && pressureOk && divergenceOk && massOk && velocityOk && coefficientOk;
    this.convergenceStreak = instantaneouslyConverged ? this.convergenceStreak + 1 : 0;

    const converged = this.convergenceStreak >= stableChecksRequired;
    return {
      converged,
      finished: converged || reachedMax,
      reachedMax,
      enoughSteps,
      instantaneouslyConverged,
      stableChecks: this.convergenceStreak,
      stableChecksRequired,
      pressureOk,
      pressureAbsoluteOk,
      pressureRelativeOk,
      divergenceOk,
      massOk,
      velocityOk,
      coefficientOk,
      coefficientChange,
      coefficientAverages: averages,
      thresholds: {
        pressureResidualL2: pressureRelativeTolerance,
        pressureRelativeResidual: pressureRelativeTolerance,
        divergenceL2: divergenceTolerance,
        relativeMassImbalance: massTolerance,
        velocityRelativeChange: velocityTolerance,
        coefficientChange: coefficientTolerance,
      },
    };
  }

  #syncDistributedSession() {
    this.distributedSession.configure({
      enabled: this.options.computeMode === "distributed" && !!this.options.distributedOptIn,
      transport: this.options.distributedTransport || "boundary-spectral",
      modeCount: this.options.distributedBoundaryModes || 12,
      coordinatorUrl: this.options.distributedCoordinatorUrl || "",
    });
  }
}

export function coefficientWindowChange(history, windowSize = 24) {
  const valid = history.filter((sample) => (
    Number.isFinite(sample.cd) && Number.isFinite(sample.cl)
  ));
  const requestedWindow = Math.max(4, Math.floor(Number(windowSize) || 24));
  const evenWindow = requestedWindow % 2 === 0 ? requestedWindow : requestedWindow + 1;
  if (valid.length < evenWindow) {
    return { valid: false, cd: Infinity, cl: Infinity, maxChange: Infinity };
  }
  const half = evenWindow / 2;
  const recent = valid.slice(-half);
  const previous = valid.slice(-(half * 2), -half);
  if (previous.length < half || recent.length < half) {
    return { valid: false, cd: Infinity, cl: Infinity, maxChange: Infinity };
  }
  const a = averageCoefficients(previous);
  const b = averageCoefficients(recent);
  const cd = relativeChange(a.cd, b.cd);
  const cl = relativeChange(a.cl, b.cl);
  return {
    valid: true,
    cd,
    cl,
    maxChange: Math.max(cd, cl),
    previous: a,
    recent: b,
  };
}

function averageCoefficients(samples) {
  const sum = samples.reduce((acc, sample) => {
    acc.cd += sample.cd;
    acc.cl += sample.cl;
    return acc;
  }, { cd: 0, cl: 0 });
  return {
    cd: sum.cd / samples.length,
    cl: sum.cl / samples.length,
  };
}

function relativeChange(a, b) {
  return Math.abs(b - a) / Math.max(Math.abs(a), Math.abs(b), 1e-6);
}

function countSolidCells(mask) {
  let count = 0;
  for (let i = 0; i < mask.length; i += 1) {
    if (mask[i] < 0.5) count += 1;
  }
  return count;
}

function countBoundaryCells(sdf, bandCells = 1.5) {
  let count = 0;
  for (let i = 0; i < sdf.length; i += 1) {
    if (Math.abs(sdf[i]) <= bandCells) count += 1;
  }
  return count;
}
