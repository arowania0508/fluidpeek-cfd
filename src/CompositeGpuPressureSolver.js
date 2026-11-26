import './GpuResources.js';
import {describePressureResidual,describePhysicalPressureResidual} from './PressureResidualDiagnostics.js';
import { buildCompositeLeafTopology } from "./CompositeLeafTopology.js?v=20261022-momentum1";
import { staticCutCellShader,compositePressureShader } from './StaticCutCellShaders.js';
import { resolveCompositePreconditioner, initializeCompositePreconditioner, enforceCompositeGpuBudget } from './CompositePressurePolicy.js';
import {preparePressureComponents} from './CompositePressureComponents.js';
import {CompositeGpuPressureComponents} from './CompositeGpuPressureComponents.js';

const WORKGROUP_SIZE = 256;
const PARAM_BYTES = 64;
const PCG_STATE_BYTES = 48;
const CUSTOM_SHADERS = Object.freeze({
  gather: "compositeGather.wgsl?v=20261022-momentum1",
  scatter: "compositeScatter.wgsl?v=20261022-momentum1",
  buildRhs: "compositeBuildRhs.wgsl?v=20261022-momentum1",
  velocityGradient: "compositeVelocityGradient.wgsl?v=20261022-momentum1",
  buildAffineRhs: "compositeBuildAffineRhs.wgsl?v=20261022-momentum1",
  pcgInit: "compositePcgInit.wgsl?v=20261022-momentum1",
  applyMatrix: "compositeApplyMatrix.wgsl?v=20261022-momentum1",
  pcgUpdate: "compositePcgUpdate.wgsl?v=20261022-momentum1",
  pcgDirection: "compositePcgDirection.wgsl?v=20261022-momentum1",
  dotReduce: "compositeDotReduce.wgsl?v=20261022-momentum1",
  projectVelocity: "compositeProjectVelocity.wgsl?v=20261022-momentum1",
  pressureGradient: "compositePressureGradient.wgsl?v=20261022-momentum1",
  nonOrthogonalRhs: "compositeNonOrthogonalRhs.wgsl?v=20261022-momentum1",
  nonOrthogonalResidual: "compositeNonOrthogonalResidual.wgsl?v=20261022-momentum1",
  pcgDispatch: "compositePcgDispatch.wgsl?v=20261022-momentum1",
  outerRestart: "compositeOuterRestart.wgsl?v=20261022-momentum1",
  outerUpdate: "compositeOuterUpdate.wgsl?v=20261022-momentum1",
  projectMomentum: "compositeProjectMomentum.wgsl?v=20261022-momentum1",
  applyMatrixReduce: "compositeApplyMatrixReduce.wgsl?v=20261022-momentum1",
  pcgUpdateReduce: "compositePcgUpdateReduce.wgsl?v=20261022-momentum1",
  solveAudit: "compositeSolveAudit.wgsl?v=20261022-momentum1",
  pressureTarget: {file:"compositePressureConvergence.wgsl",entryPoint:"setPhysicalTarget"},
  pressurePrepare: {file:"compositePressureConvergence.wgsl",entryPoint:"prepare"},
  pressureAlpha: {file:"compositePressureConvergence.wgsl",entryPoint:"alpha"},
  pressureBeta: {file:"compositePressureConvergence.wgsl",entryPoint:"beta"},
});
const SHADER_BASE_URL = new URL("../shaders/", import.meta.url);

function ceilDiv(value, divisor) {
  return Math.ceil(value / divisor);
}

function makeStorageBuffer(device, label, size) {
  return device.createBuffer({
    label,
    size: Math.max(4, Math.ceil(size / 4) * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
}

function makeReadBuffer(device, label, size) {
  return device.createBuffer({
    label,
    size: Math.max(4, Math.ceil(size / 4) * 4),
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
}

function finite(value, fallback) {
  return Number.isFinite(Number(value)) ? Number(value) : fallback;
}

function nowMilliseconds() {
  return globalThis.performance?.now?.() ?? Date.now();
}

export function resolveCompositePressureIterations(options = {}) {
  // A global uniform grid can require more iterations than a small AMR leaf
  // system. Honor an explicit diagnostic/solver budget without changing default.
  return Math.min(1024, Math.max(48, Math.floor(finite(options.compositePressureIterations, 256))));
}

export class CompositeGpuPressureSolver {
  constructor({ plan, runtimeCache, baseSolver, options = {}, experimentalCutCellTopology = null } = {}) {
    if (!baseSolver?.device) throw new Error("Composite GPU pressure solver requires an initialized base solver.");
    this.plan = plan;
    this.runtimeCache = runtimeCache;
    this.baseSolver = baseSolver;
    this.options = { ...baseSolver.options, ...options };
    this.device = baseSolver.device;
    this.topology = null;
    this.experimentalCutCellTopology = experimentalCutCellTopology;
    this.pipelines = new Map();
    this.buffers = {};
    this.mappingBuffers = new Map();
    this.scatterMappingBuffers = new Map();
    this.bindGroups = new Map();
    this.resourceIds = new WeakMap();
    this.nextResourceId = 1;
    this.initialized = false;
    this.solveCount = 0;
    this.faceFluxHistoryValid = false;
    this.sourceFieldGenerations = new Map();
    this.lastSolve = null;
    this.topologyBuildMilliseconds = 0;
    this.initializationMilliseconds = 0;
    this.preconditioner = null;
    this.preconditionerSelection = null;
    this.preconditionerWarnings = [];
  }

  async initialize() {
    if (this.initialized) return this;
    const selection = resolveCompositePreconditioner(this.options);
    if (this.experimentalCutCellTopology && (!this.experimentalCutCellTopology.cutCell || this.experimentalCutCellTopology.sources?.[0]?.solver !== this.baseSolver)) throw new Error('Experimental Cut-cell topology must belong to this base solver');
    const initializationStarted = nowMilliseconds();
    const topologyStarted = nowMilliseconds();
    this.topology = this.experimentalCutCellTopology || buildCompositeLeafTopology({
      plan: this.plan,
      runtimeCache: this.runtimeCache,
      baseSolver: this.baseSolver,
      flow: this.options.flow,
      facePressureBoundary: this.options.compositeFacePressureBoundary !== false,
    });
    this.topologyBuildMilliseconds = nowMilliseconds() - topologyStarted;
    preparePressureComponents(this.topology);
    this.#validateDeviceLimits();
    await this.#loadPipelines();
    try {
      await globalThis.FluidPeekGpuResources.allocationScope(this.device,device=>{
        const original=this.device;this.device=device;
        try{this.#allocateBuffers();this.#uploadStaticTopology();}finally{this.device=original;}
      });
      this.componentAudit=new CompositeGpuPressureComponents(this.device,this.topology);
      await this.componentAudit.initialize();
      const initialized = await initializeCompositePreconditioner(this, selection);
      this.preconditioner = initialized.preconditioner;
      this.preconditionerWarnings = initialized.warnings;
      this.preconditionerSelection = selection;
      enforceCompositeGpuBudget(this, this.options.compositeMaximumGpuBytes || 0);
    } catch (error) { this.dispose(); throw error; }
    this.initializationMilliseconds = nowMilliseconds() - initializationStarted;
    this.initialized = true;
    return this;
  }

  setOptions(options = {}) {
    const selection = resolveCompositePreconditioner({ ...this.options, ...options });
    if (this.initialized && JSON.stringify(selection.multigrid) !== JSON.stringify(this.preconditionerSelection.multigrid)) {
      throw new Error('Changing multigrid hierarchy parameters requires a new composite projector.');
    }
    if (this.initialized && selection.requested !== this.preconditionerSelection.requested) {
      throw new Error('Changing the pressure preconditioner requires a new composite projector.');
    }
    if (this.initialized && Object.hasOwn(options, 'compositeFacePressureBoundary') &&
        (options.compositeFacePressureBoundary !== false) !== (this.topology.diagnostics.pressureBoundaryLocation === 'outlet-face')) {
      throw new Error('Changing the pressure boundary location requires a new composite projector.');
    }
    this.options = { ...this.options, ...options };
  }

  async project({ wait = false, experimentalLeafResident = false } = {}) {
    this.pressureDiagnosticPasses=this.options.compositePressureDiagnostics===true?[]:null;
    if (!this.initialized) throw new Error("Composite GPU pressure solver has not been initialized.");
    const selection = resolveCompositePreconditioner(this.options);
    if (selection.requested !== this.preconditionerSelection.requested ||
        JSON.stringify(selection.multigrid) !== JSON.stringify(this.preconditionerSelection.multigrid)) throw new Error('Pressure preconditioner changed; rebuild the composite projector.');
    if (experimentalLeafResident && !this.topology.cutCell) throw new Error('Leaf-resident predictor is restricted to the experimental Cut-cell driver');
    if (this.topology.cutCell) {
      if (this.topology.cutCell.geometry.revision !== this.topology.cutCell.revision) throw new Error('Cut-cell geometry changed; dispose and rebuild the projector before advancing');
      if (this.options.compositeConservativeVelocity !== true || this.options.compositeNonOrthogonalCorrection === false) throw new Error('Experimental cut cells require shared Gauss projection and nonorthogonal correction');
    }
    let resetAudit = false;
    for (const source of this.topology.sources) {
      const generation = Number(source.solver.fieldGeneration) || 0;
      const previousGeneration = this.sourceFieldGenerations.get(source.id);
      if (previousGeneration !== generation) {
        this.faceFluxHistoryValid = false;
        resetAudit ||= previousGeneration !== undefined;
      }
      this.sourceFieldGenerations.set(source.id, generation);
    }
    const maxIterations = resolveCompositePressureIterations(this.options);
    const absoluteTolerance = Math.max(
      finite(this.options.compositePressureTolerance, 1e-10),
      0,
    );
    const relativeTolerance = Math.max(
      finite(this.options.compositePressureRelativeTolerance, 1e-4),
      0,
    );
    const nonOrthogonal = (this.topology.diagnostics.coarseFineDirectedEdges > 0 || !!this.topology.cutCell) &&
      this.options.compositeNonOrthogonalCorrection !== false;
    const pressurePasses = nonOrthogonal
      ? Math.max(2, Math.min(this.topology.cutCell ? 32 : 12, Math.floor(finite(this.options.compositeNonOrthogonalPasses, 5))))
      : 1;
    const adaptive = nonOrthogonal && this.options.compositeAdaptiveNonOrthogonal === true;
    this.#writeParams(nonOrthogonal);
    this.#writePcgState({ maxIterations, absoluteTolerance, relativeTolerance });
    const outer = new ArrayBuffer(48);
    new Uint32Array(outer)[0] = 1;
    new Float32Array(outer)[4] = 0.1;
    new Float32Array(outer)[7] = this.options.compositeInexactNonOrthogonal === true ? 0.01 : 0;
    new Float32Array(outer)[8] = absoluteTolerance;
    new Float32Array(outer)[9] = relativeTolerance;
    this.device.queue.writeBuffer(this.buffers.outerState, 0, outer);
    this.device.queue.writeBuffer(this.buffers.outerDispatch, 0, new Uint32Array([this.cellWorkgroups, 1, 1]));

    let encoder = this.device.createCommandEncoder({
      label: "FluidPeek single composite leaf Poisson",
    });
    let scalarChecks = 0,componentChecks=0;
    if (resetAudit) encoder.clearBuffer(this.buffers.solveAudit);
    if (!experimentalLeafResident) {
      this.#encodeGather(encoder);
      if (this.topology.cutCell || !this.faceFluxHistoryValid) encoder.clearBuffer(this.buffers.pressure, this.topology.cellCount * 4, this.topology.cellCount * 4);
    }
    const affineVelocity = this.options.compositeAffineFaceVelocity === true;
    if (affineVelocity) {
      const bytes = this.topology.cellCount * 48;
      if (bytes > this.device.limits.maxStorageBufferBindingSize || bytes > this.device.limits.maxBufferSize) {
        throw new Error('The affine velocity-gradient buffer exceeds this GPU storage binding limit.');
      }
      this.buffers.velocityIncrementGradient ||= makeStorageBuffer(this.device, 'composite velocity increment gradients', bytes);
      this.#dispatch(encoder, 'velocityGradient', [
        this.#entry(0, this.buffers.params), this.#entry(1, this.buffers.cells), this.#entry(2, this.buffers.edges),
        this.#entry(3, this.buffers.velocity), this.#entry(4, this.buffers.previousVelocity),
        this.#entry(5, this.buffers.pressureGradientWeights), this.#entry(6, this.buffers.velocityIncrementGradient),
      ], this.cellWorkgroups);
    }
    this.#dispatch(encoder, affineVelocity ? 'buildAffineRhs' : "buildRhs", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.cells),
      this.#entry(2, this.buffers.edges),
      this.#entry(3, this.buffers.velocity),
      this.#entry(4, this.buffers.rhs),
      this.#entry(5, this.buffers.faceFlux),
      this.#entry(6, this.buffers.previousVelocity),
      ...(affineVelocity ? [this.#entry(7, this.buffers.velocityIncrementGradient), this.#entry(8, this.buffers.pressurePositions)] : []),
    ], this.cellWorkgroups);
    encoder.copyBufferToBuffer(this.buffers.rhs, 0, this.buffers.baseRhs, 0, this.topology.cellCount * 4);
    const rhsNorm = this.#encodeDot(encoder, this.buffers.baseRhs, this.buffers.baseRhs, this.buffers.stateReset);
    this.#dispatch(encoder, 'pressureTarget', [
      this.#entry(0, rhsNorm), this.#entry(1, this.buffers.stateReset),
      this.#entry(2, this.buffers.outerState),
    ], 1);
    encoder.clearBuffer(this.buffers.nonOrthogonalCorrection);
    for (let pressurePass = 0; pressurePass < pressurePasses; pressurePass++) {
      // Start with the orthogonal solve, so a zero predictor increment remains
      // an identity even when the previous step had nonzero pressure.
      if (nonOrthogonal && pressurePass > 0) this.#encodeNonOrthogonalRhs(encoder, adaptive);
      if (adaptive) this.#dispatch(encoder, "outerRestart", [
        this.#entry(0, this.buffers.outerState), this.#entry(1, this.buffers.stateReset),
        this.#entry(2, this.buffers.state),
      ], 1);
      else encoder.copyBufferToBuffer(this.buffers.stateReset, 0, this.buffers.state, 0, PCG_STATE_BYTES);
      if(this.topology.pressureComponents.closed.length){
        await this.componentAudit.check(encoder,this.buffers.rhs,{absoluteTolerance,relativeTolerance,dt:this.options.dt});
        componentChecks++;
        encoder=this.device.createCommandEncoder({label:'compatible component-wise pressure solve'});
        this.componentAudit.normalizePressure(encoder,this.buffers.pressure,this.buffers.params);
      }
      const chunkSize = this.preconditioner
        ? Math.max(1, Math.floor(finite(this.preconditionerSelection.multigrid.pcgChunkSize, 4)))
        : Math.max(0, Math.floor(finite(this.options.compositePcgChunkSize, 0)));
      if (chunkSize > 0) {
        this.device.queue.submit([encoder.finish()]);
        scalarChecks += await this.#solvePcgChunked(maxIterations, Math.max(this.preconditioner ? 1 : 16, chunkSize));
        encoder = this.device.createCommandEncoder({ label: "composite after chunked PCG" });
      } else this.#encodeLinearPressureSolve(encoder, maxIterations);
      if (adaptive) {
        this.#encodeNonOrthogonalNorms(encoder);
        this.#dispatch(encoder, "outerUpdate", [
          this.#entry(0, this.buffers.outerState), this.#entry(1, this.buffers.state),
          this.#entry(2, this.buffers.nonOrthogonalNorms), this.#entry(3, this.buffers.outerDispatch),
        ], 1);
      }
    }

    const conservativeVelocity = this.options.compositeConservativeVelocity === true;
    if (conservativeVelocity) this.#encodePressureGradient(encoder);
    this.#dispatch(encoder, conservativeVelocity ? "projectMomentum" : "projectVelocity", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.cells),
      this.#entry(2, this.buffers.edges),
      this.#entry(3, this.buffers.pressure),
      this.#entry(4, this.buffers.velocity),
      this.#entry(5, this.buffers.faceFlux),
      this.#entry(6, this.buffers.nonOrthogonalCorrection),
      ...(conservativeVelocity ? [this.#entry(7, this.buffers.pressureGradient), this.#entry(8, this.buffers.pressurePositions)] : []),
    ], this.cellWorkgroups);
    // Recursive Krylov convergence cannot substitute for b-Ap of the stored
    // pressure, including an orthogonal graph without closed components.
    this.#encodeNonOrthogonalNorms(encoder);
    this.#dispatch(encoder, "solveAudit", [
      this.#entry(0, this.buffers.state), this.#entry(1, this.buffers.nonOrthogonalNorms),
      this.#entry(2, this.buffers.outerState), this.#entry(3, this.buffers.solveAudit),
    ], 1);
    encoder.copyBufferToBuffer(
      this.buffers.velocity, 0, this.buffers.previousVelocity, 0, this.topology.cellCount * 16,
    );
    this.#encodeScatter(encoder);
    this.device.queue.submit([encoder.finish()]);
    this.faceFluxHistoryValid = true;
    this.solveCount += 1;
    this.lastSolve = {
      solver: "single-composite-leaf-fvm-gpu-pcg",
      matrix: "matrix-free-csr",
      preconditioner: this.preconditioner ? 'aggregation-mg' : "jacobi",
      requestedPreconditioner: this.preconditionerSelection.requested,
      warnings: [...this.preconditionerWarnings],
      iterations: maxIterations,
      converged: null,
      residualL2: null,
      relativeResidual: null,
      cellFluxImbalanceRms: null,
      cellCount: this.topology.cellCount,
      edgeCount: this.topology.edgeCount,
      gpuResident: true,
      cpuFieldReadbacks: 0,
      topologyRebuilds: 1,
      topologyBuildMilliseconds: this.topologyBuildMilliseconds,
      initializationMilliseconds: this.initializationMilliseconds,
      nonOrthogonalPressurePasses: pressurePasses,
      nonOrthogonalCorrection: nonOrthogonal,
      batchedPcg: this.options.compositePcgBatching !== false,
      indirectPcg: this.options.compositePcgIndirect === true,
      adaptiveNonOrthogonal: adaptive,
      conservativePressureImpulse: conservativeVelocity,
      affineFaceVelocity: affineVelocity,
      fusedPcg: this.options.compositePcgFusion !== false,
      fusedPcgUpdate: !this.preconditioner && this.options.compositePcgFusion !== false,
      cpuConvergenceChecks: scalarChecks,
      cpuComponentChecks: componentChecks,
      pressureComponents:this.topology.pressureComponents.diagnostics,
      componentRhsAudit:this.componentAudit.lastAudit||null,
      pressureStorage:'fp32-high-low-compensated',
      pressureOperator:'shared-face-differences-with-full-physical-residual-audit',
    };
    if (wait) {
      await this.device.queue.onSubmittedWorkDone();
      Object.assign(this.lastSolve, await this.readPcgState());
    }
    return { ...this.lastSolve };
  }

  async readPcgState() {
    const read = makeReadBuffer(this.device, "composite PCG state readback", PCG_STATE_BYTES + 80);
    const encoder = this.device.createCommandEncoder({ label: "composite PCG scalar diagnostics" });
    encoder.copyBufferToBuffer(this.buffers.state, 0, read, 0, PCG_STATE_BYTES);
    encoder.copyBufferToBuffer(this.buffers.nonOrthogonalNorms, 0, read, PCG_STATE_BYTES, 16);
    encoder.copyBufferToBuffer(this.buffers.outerState, 0, read, PCG_STATE_BYTES + 16, 48);
    encoder.copyBufferToBuffer(this.buffers.solveAudit, 0, read, PCG_STATE_BYTES + 64, 16);
    this.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const copy = read.getMappedRange().slice(0);
    const floats = new Float32Array(copy);
    const uints = new Uint32Array(copy);
    read.unmap();
    read.destroy();
    const residualL2 = floats[4];
    const initialResidualL2 = floats[5];
    const convergenceLimit = Math.max(floats[24], floats[25] * initialResidualL2);
    const dt = Math.max(finite(this.options.dt, 0.01), 1e-8);
    const minimumDx = Math.max(
      1e-12,
      Math.min(...this.topology.levelCellCounts.map((entry) => entry.dx)),
    );
    const referenceFaceFlux = Math.max(
      Math.abs(finite(this.options.inletSpeed, 1)) * minimumDx * minimumDx,
      1e-20,
    );
    const cellFluxImbalanceRms = dt * residualL2;
    const coupledResidual = Math.sqrt(Math.max(floats[13], 0) / Math.max(floats[15], 1));
    const baseRhsNorm = Math.sqrt(Math.max(floats[14], 0) / Math.max(floats[15], 1));
    const linearConverged = uints[10] === 0 && residualL2 <= convergenceLimit;
    const nonOrthogonalConverged = coupledResidual <= Math.max(floats[24], floats[25] * baseRhsNorm);
    return {
      converged: linearConverged && nonOrthogonalConverged,
      linearTermination:describePressureResidual({initialResidualL2,finalResidualL2:residualL2,absoluteTolerance:floats[24],relativeTolerance:floats[25],iterations:uints[8],iterationBudget:uints[9],failed:uints[10]!==0,active:uints[11]!==0}),
      physicalResidualAudit:describePhysicalPressureResidual({referenceRhsL2:baseRhsNorm,finalResidualL2:coupledResidual,absoluteTolerance:floats[24],relativeTolerance:floats[27]}),
      convergencePolicy:'physical-RHS-RMS-target',
      requestedAbsoluteTolerance:Math.max(finite(this.options.compositePressureTolerance,1e-10),0),
      physicalTargetRms:floats[24],
      physicalTargetReferenceRhsRms:floats[26],
      requestedPhysicalRelativeTolerance:floats[27],
      diagnosticPasses:this.pressureDiagnosticPasses,
      linearConverged,
      failed: uints[10] !== 0,
      exhausted: uints[10] === 0 && residualL2 > convergenceLimit && uints[8] >= uints[9],
      iterations: uints[8],
      iterationBudget: uints[9],
      residualL2,
      recursiveResidualL2: residualL2,
      initialResidualL2,
      relativeResidual: residualL2 / Math.max(initialResidualL2, 1e-20),
      cellFluxImbalanceRms,
      cellFluxImbalanceSource: 'estimate: dt times recursive PCG residual; not measured corrected-face divergence',
      normalizedCellFluxImbalance: cellFluxImbalanceRms / referenceFaceFlux,
      nonOrthogonalResidualL2: coupledResidual,
      fullPhysicalResidualL2: coupledResidual,
      fullPhysicalReferenceRhsL2: baseRhsNorm,
      residualNorm: 'unweighted fluid-leaf RMS; physical Dirichlet rows excluded; pressure gauge included in full physical audit',
      nonOrthogonalRelativeResidual: coupledResidual / Math.max(baseRhsNorm, 1e-20),
      nonOrthogonalConverged,
      actualNonOrthogonalPasses: this.lastSolve?.adaptiveNonOrthogonal ? uints[17] : this.lastSolve?.nonOrthogonalPressurePasses,
      totalPcgIterations: this.pressureDiagnosticPasses?this.pressureDiagnosticPasses.reduce((s,p)=>s+(p.at(-1)?.iterations||0),0):this.lastSolve?.adaptiveNonOrthogonal ? uints[18] : null,
      auditedSolves: uints[28],
      unconvergedSolves: uints[29],
      failedSolves: uints[30],
      maximumNonOrthogonalRelativeResidual: floats[31],
      cpuScalarReadbacks: 1 + (this.lastSolve?.cpuConvergenceChecks || 0) + (this.lastSolve?.cpuComponentChecks || 0),
    };
  }

  async synchronizeLocalCopies({ wait = false } = {}) {
    if (!this.initialized) throw new Error("Composite GPU pressure solver has not been initialized.");
    if (this.solveCount < 1) {
      return { applied: false, sameLevelHaloCopies: 0 };
    }
    const encoder = this.device.createCommandEncoder({
      label: "FluidPeek synchronize composite leaf copies",
    });
    this.#encodeScatter(encoder);
    this.device.queue.submit([encoder.finish()]);
    if (wait) await this.device.queue.onSubmittedWorkDone();
    return {
      applied: true,
      sameLevelHaloCopies: this.topology?.diagnostics?.sameLevelHaloMappingEntries || 0,
    };
  }

  getDiagnostics() {
    const persistentGpuBytes = (this.preconditioner?.gpuBytes() || 0) + (this.componentAudit?.gpuBytes()||0) + [
      ...Object.values(this.buffers),
      ...this.mappingBuffers.values(),
      ...this.scatterMappingBuffers.values(),
    ].reduce((total, buffer) => total + Math.max(0, finite(buffer?.size, 0)), 0);
    const topologyGpuBytes =
      Math.max(0, finite(this.buffers.cells?.size, 0)) +
      Math.max(0, finite(this.buffers.edges?.size, 0)) +
      Math.max(0, finite(this.buffers.pressurePositions?.size, 0)) +
      Math.max(0, finite(this.buffers.pressureGradientWeights?.size, 0)) +
      [...this.mappingBuffers.values()].reduce(
        (total, buffer) => total + Math.max(0, finite(buffer?.size, 0)),
        0,
      ) +
      [...this.scatterMappingBuffers.values()].reduce(
        (total, buffer) => total + Math.max(0, finite(buffer?.size, 0)),
        0,
      );
    const blockBuffers = new Set((this.topology?.sources?.flatMap(source => Object.values(source.solver.buffers || {})) || [])
      .map(buffer => globalThis.FluidPeekGpuResources.underlyingBuffer(buffer)));
    const blockGpuBytes = [...blockBuffers].reduce((sum, buffer) => sum + Math.max(0, finite(buffer?.size, 0)), 0);
    return {
      ...this.topology?.diagnostics,
      method: this.topology?.method,
      cellCount: this.topology?.cellCount || 0,
      edgeCount: this.topology?.edgeCount || 0,
      levelCellCounts: this.topology?.levelCellCounts || [],
      solveCount: this.solveCount,
      topologyBuildMilliseconds: this.topologyBuildMilliseconds,
      initializationMilliseconds: this.initializationMilliseconds,
      persistentGpuBytes,
      blockGpuBytes,
      totalRequestedGpuBufferBytes: persistentGpuBytes + blockGpuBytes,
      deviceMemory: globalThis.FluidPeekGpuResources.memorySnapshot(this.device),
      topologyGpuBytes,
      workingSetGpuBytes: Math.max(0, persistentGpuBytes - topologyGpuBytes),
      persistentGpuBytesPerLeaf: persistentGpuBytes / Math.max(1, this.topology?.cellCount || 0),
      lastSolve: this.lastSolve ? { ...this.lastSolve } : null,
      multigrid: this.preconditioner?.diagnostics() || null,
      requestedPreconditioner: this.preconditionerSelection?.requested || null,
      preconditionerWarnings: [...this.preconditionerWarnings],
      pressureComponents:this.topology?.pressureComponents?.diagnostics||null,
    };
  }

  dispose() {
    this.componentAudit?.dispose();
    this.componentAudit=null;
    this.preconditioner?.dispose();
    this.preconditioner = null;
    for (const buffer of Object.values(this.buffers)) buffer?.destroy?.();
    for (const buffer of this.mappingBuffers.values()) buffer?.destroy?.();
    for (const buffer of this.scatterMappingBuffers.values()) buffer?.destroy?.();
    this.buffers = {};
    this.mappingBuffers.clear();
    this.scatterMappingBuffers.clear();
    this.bindGroups.clear();
    this.initialized = false;
  }

  get cellWorkgroups() {
    return Math.max(1, ceilDiv(this.topology.cellCount, WORKGROUP_SIZE));
  }

  get reductionWorkgroups() {
    return this.cellWorkgroups;
  }

  #validateDeviceLimits() {
    const limits = this.device.limits;
    const sizes = [
      ["composite cell topology", this.topology.cellBuffer.byteLength],
      ["composite edge topology", this.topology.edgeBuffer.byteLength],
      ["composite corrected face flux", this.topology.edgeCount * 4],
      ["composite velocity", this.topology.cellCount * 16],
      ["composite scalar", this.topology.cellCount * 4],
      ["composite pressure", this.topology.cellCount * 8],
      ["composite pressure gradient weights", this.topology.pressureGeometry.gradientWeights.byteLength],
      ["composite geometry positions", this.topology.pressureGeometry.positions.byteLength],
    ];
    for (const [label, size] of sizes) {
      if (size > limits.maxStorageBufferBindingSize) {
        throw new Error(`${label} requires ${size} bytes, but this GPU allows ${limits.maxStorageBufferBindingSize}.`);
      }
      if (size > limits.maxBufferSize) {
        throw new Error(`${label} requires ${size} bytes, but this GPU buffer limit is ${limits.maxBufferSize}.`);
      }
    }
  }

  async #loadPipelines() {
    const entries = await Promise.all(Object.entries(CUSTOM_SHADERS).map(async ([name, descriptor]) => {
      const {file, entryPoint = 'main'} = typeof descriptor === 'string' ? {file:descriptor} : descriptor;
      const response = await fetch(new URL(file, SHADER_BASE_URL), { cache: "no-store" });
      if (!response.ok) throw new Error(`Failed to load composite pressure shader ${file}: ${response.status}`);
      const module = this.device.createShaderModule({
        label: `composite ${name} module`,
        code: this.topology.cutCell ? staticCutCellShader(name, await response.text(),{sparseWallMoments:this.topology.cutCell.sparseWallMoments}) : compositePressureShader(name,await response.text()),
      });
      if (typeof module.getCompilationInfo === "function") {
        const info = await module.getCompilationInfo();
        const errors = info.messages.filter((message) => message.type === "error");
        if (errors.length) {
          throw new Error(errors.map((message) => (
            `${file}:${message.lineNum || 0}:${message.linePos || 0} ${message.message}`
          )).join("\n"));
        }
      }
      const pipeline = await this.device.createComputePipelineAsync({
        label: `composite ${name} pipeline`,
        layout: "auto",
        compute: { module, entryPoint },
      });
      return [name, pipeline];
    }));
    this.pipelines = new Map(entries);
    for (const required of ["sumPartialsReduce", "pcgPrepare", "pcgComputeAlpha", "pcgComputeBeta"]) {
      if (!this.baseSolver.pipelines?.has(required)) {
        throw new Error(`Shared GPU PCG pipeline ${required} is unavailable.`);
      }
    }
  }

  #allocateBuffers() {
    const cells = this.topology.cellCount;
    const scalarBytes = cells * 4;
    const reductionCounts = [this.reductionWorkgroups];
    while (reductionCounts.at(-1) > 1) reductionCounts.push(ceilDiv(reductionCounts.at(-1), WORKGROUP_SIZE));
    const reductionBytes = reductionCounts[0] * 16;
    this.buffers = {
      params: this.device.createBuffer({
        label: "composite pressure params",
        size: PARAM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
      cells: makeStorageBuffer(this.device, "composite leaf cells", this.topology.cellBuffer.byteLength),
      edges: makeStorageBuffer(this.device, "composite leaf face connections", this.topology.edgeBuffer.byteLength),
      velocity: makeStorageBuffer(this.device, "composite leaf velocity", cells * 16),
      previousVelocity: makeStorageBuffer(this.device, "composite previous projected velocity", cells * 16),
      pressure: makeStorageBuffer(this.device, "composite leaf pressure high/low", scalarBytes * 2),
      rhs: makeStorageBuffer(this.device, "composite Poisson rhs", scalarBytes),
      baseRhs: makeStorageBuffer(this.device, "composite uncorrected Poisson rhs", scalarBytes),
      pressurePositions: makeStorageBuffer(this.device, "composite pressure cell positions", this.topology.pressureGeometry.positions.byteLength),
      pressureGradientWeights: makeStorageBuffer(this.device, "composite least squares gradient weights", this.topology.pressureGeometry.gradientWeights.byteLength),
      pressureGradient: makeStorageBuffer(this.device, "composite pressure gradient", cells * 16),
      nonOrthogonalCorrection: makeStorageBuffer(this.device, "composite frozen nonorthogonal face correction", this.topology.edgeCount * 4),
      nonOrthogonalResidual: makeStorageBuffer(this.device, "composite full corrected operator residual", scalarBytes),
      nonOrthogonalNorms: makeStorageBuffer(this.device, "composite full corrected operator norms", 16),
      outerState: makeStorageBuffer(this.device, "composite nonorthogonal iteration control", 48),
      solveAudit: makeStorageBuffer(this.device, "composite cumulative convergence audit", 16),
      outerDispatch: this.device.createBuffer({ label: "composite nonorthogonal dispatch", size: 12,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST }),
      faceFlux: makeStorageBuffer(this.device, "composite corrected face flux", this.topology.edgeCount * 4),
      residual: makeStorageBuffer(this.device, "composite PCG residual", scalarBytes),
      z: makeStorageBuffer(this.device, "composite PCG preconditioned residual", scalarBytes),
      direction: makeStorageBuffer(this.device, "composite PCG direction", scalarBytes),
      ap: makeStorageBuffer(this.device, "composite PCG matrix direction", scalarBytes),
      state: makeStorageBuffer(this.device, "composite PCG state", PCG_STATE_BYTES),
      stateReset: makeStorageBuffer(this.device, "composite PCG reset state", PCG_STATE_BYTES),
      reduction: makeStorageBuffer(this.device, "composite PCG reduction", reductionBytes),
      pcgDispatch: this.device.createBuffer({
        label: "composite GPU-controlled PCG dispatch",
        size: reductionCounts.length * 12,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
      }),
    };
    this.reductionLevels = [this.buffers.reduction];
    for (let level = 1; level < reductionCounts.length; level++) {
      const buffer = makeStorageBuffer(this.device, `composite PCG reduction level ${level}`, reductionCounts[level] * 16);
      this.buffers[`reductionLevel${level}`] = buffer;
      this.reductionLevels.push(buffer);
    }
    for (const source of this.topology.sources) {
      this.mappingBuffers.set(source.id, makeStorageBuffer(
        this.device,
        `composite local-to-leaf ${source.id}`,
        this.topology.mappings.get(source.id).byteLength,
      ));
      this.scatterMappingBuffers.set(source.id, makeStorageBuffer(
        this.device,
        `composite leaf-to-local ${source.id}`,
        this.topology.scatterMappings.get(source.id).byteLength,
      ));
    }
  }

  #uploadStaticTopology() {
    this.device.queue.writeBuffer(this.buffers.cells, 0, this.topology.cellBuffer);
    this.device.queue.writeBuffer(this.buffers.edges, 0, this.topology.edgeBuffer);
    this.device.queue.writeBuffer(this.buffers.pressurePositions, 0, this.topology.pressureGeometry.positions);
    this.device.queue.writeBuffer(this.buffers.pressureGradientWeights, 0, this.topology.pressureGeometry.gradientWeights);
    for (const [id, mapping] of this.topology.mappings) {
      this.device.queue.writeBuffer(this.mappingBuffers.get(id), 0, mapping);
    }
    for (const [id, mapping] of this.topology.scatterMappings) {
      this.device.queue.writeBuffer(this.scatterMappingBuffers.get(id), 0, mapping);
    }
  }

  #writeParams(nonOrthogonal = false) {
    const data = new ArrayBuffer(PARAM_BYTES);
    const uints = new Uint32Array(data);
    const floats = new Float32Array(data);
    uints[0] = this.topology.cellCount;
    uints[1] = this.topology.edgeCount;
    uints[2] = this.topology.maximumLevel;
    uints[3] = Number(this.faceFluxHistoryValid && this.options.compositeFaceFluxRetention !== false);
    floats[4] = Math.max(finite(this.options.dt, 0.01), 1e-8);
    floats[5] = finite(this.options.density, 1);
    floats[6] = Number(nonOrthogonal);
    floats[7] = 0;
    const body = Array.isArray(this.options.bodyVelocity) ? this.options.bodyVelocity : [0, 0, 0];
    floats[8] = finite(body[0], 0);
    floats[9] = finite(body[1], 0);
    floats[10] = finite(body[2], 0);
    floats[11] = 0;
    const direction = String(this.options.flow || "+x").toLowerCase();
    floats[12] = direction.endsWith("y") ? 1 : direction.endsWith("z") ? 2 : 0;
    floats[13] = direction.startsWith("-") ? -1 : 1;
    floats[14] = Math.abs(finite(this.options.inletSpeed, 1));
    floats[15] = Number(this.options.compositePrescribedBoundary !== false);
    this.device.queue.writeBuffer(this.buffers.params, 0, data);
  }

  #writePcgState({ maxIterations, absoluteTolerance, relativeTolerance }) {
    const data = new ArrayBuffer(PCG_STATE_BYTES);
    const floats = new Float32Array(data);
    const uints = new Uint32Array(data);
    floats[4] = 0;
    floats[5] = 0;
    floats[6] = absoluteTolerance;
    floats[7] = relativeTolerance;
    uints[8] = 0;
    uints[9] = maxIterations;
    uints[10] = 0;
    uints[11] = 1;
    this.device.queue.writeBuffer(this.buffers.stateReset, 0, data);
  }

  #encodePressureGradient(encoder) {
    this.#dispatch(encoder, "pressureGradient", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.cells),
      this.#entry(2, this.buffers.edges),
      this.#entry(3, this.buffers.pressure),
      this.#entry(4, this.buffers.pressureGradientWeights),
      this.#entry(5, this.buffers.pressureGradient),
    ], this.cellWorkgroups);
  }

  #encodeNonOrthogonalNorms(encoder) {
    this.#encodePressureGradient(encoder);
    this.#dispatch(encoder, "nonOrthogonalResidual", [
      this.#entry(0, this.buffers.params), this.#entry(1, this.buffers.cells),
      this.#entry(2, this.buffers.edges), this.#entry(3, this.buffers.pressure),
      this.#entry(4, this.buffers.pressureGradient), this.#entry(5, this.buffers.pressurePositions),
      this.#entry(6, this.buffers.baseRhs), this.#entry(7, this.buffers.nonOrthogonalResidual),
    ], this.cellWorkgroups);
    const norms = this.#encodeDot(encoder, this.buffers.nonOrthogonalResidual, this.buffers.baseRhs, this.buffers.stateReset);
    encoder.copyBufferToBuffer(norms, 0, this.buffers.nonOrthogonalNorms, 0, 16);
  }

  #encodeNonOrthogonalRhs(encoder, adaptive = false) {
    this.#encodePressureGradient(encoder);
    this.#dispatch(encoder, "nonOrthogonalRhs", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.cells),
      this.#entry(2, this.buffers.edges),
      this.#entry(3, this.buffers.pressureGradient),
      this.#entry(4, this.buffers.pressurePositions),
      this.#entry(5, this.buffers.baseRhs),
      this.#entry(6, this.buffers.rhs),
      this.#entry(7, this.buffers.nonOrthogonalCorrection),
    ], adaptive ? { buffer: this.buffers.outerDispatch, offset: 0 } : this.cellWorkgroups);
  }

  #encodeGather(encoder) {
    for (const source of this.topology.sources) {
      const solver = source.solver;
      this.#dispatch(encoder, "gather", [
        this.#entry(0, this.mappingBuffers.get(source.id)),
        this.#entry(1, solver.buffers.velocityA),
        this.#entry(2, solver.buffers.pressureA),
        this.#entry(3, this.buffers.velocity),
        this.#entry(4, this.buffers.pressure),
      ], Math.max(1, ceilDiv(source.mask.length, WORKGROUP_SIZE)));
    }
  }

  async #solvePcgChunked(maxIterations, chunkSize) {
    const read = makeReadBuffer(this.device, "composite PCG chunk convergence", PCG_STATE_BYTES);
    let checks = 0;
    const diagnostic=this.pressureDiagnosticPasses?[]:null;
    try {
      for (let iteration = 0; iteration < maxIterations; iteration += chunkSize) {
        const encoder = this.device.createCommandEncoder({ label: "composite bounded PCG batch" });
        this.#encodeLinearPressureSolve(encoder, Math.min(chunkSize, maxIterations - iteration), iteration === 0);
        encoder.copyBufferToBuffer(this.buffers.state, 0, read, 0, PCG_STATE_BYTES);
        this.device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const bytes=read.getMappedRange(),active = new Uint32Array(bytes)[11];
        if(diagnostic){const f=new Float32Array(bytes),u=new Uint32Array(bytes);
          diagnostic.push(describePressureResidual({initialResidualL2:f[5],finalResidualL2:f[4],absoluteTolerance:f[6],relativeTolerance:f[7],iterations:u[8],iterationBudget:u[9],failed:u[10]!==0,active:u[11]!==0}));}
        read.unmap();
        checks++;
        if (active === 0) break;
      }
    } finally { read.destroy();if(diagnostic)this.pressureDiagnosticPasses.push(diagnostic); }
    return checks;
  }

  #encodeLinearPressureSolve(encoder, maxIterations, initialize = true) {
    const batched = this.options.compositePcgBatching !== false;
    const pass = batched ? encoder.beginComputePass({ label: "composite batched PCG" }) : encoder;
    const indirect = this.options.compositePcgIndirect === true;
    const fused = this.options.compositePcgFusion !== false;
    if (initialize) this.#dispatch(pass, "pcgInit", [
      this.#entry(0, this.buffers.params), this.#entry(1, this.buffers.cells),
      this.#entry(2, this.buffers.edges), this.#entry(3, this.buffers.pressure),
      this.#entry(4, this.buffers.residual), this.#entry(5, this.buffers.z),
      this.#entry(6, this.buffers.direction), this.#entry(7, this.buffers.rhs),
      this.#entry(8, this.buffers.state),
    ], this.cellWorkgroups);
    let reduction;
    if (initialize) {
      if (this.preconditioner) {
        this.preconditioner.encode(pass);
        this.preconditioner.encodeDirection(pass);
      }
      reduction = this.#encodeDot(pass, this.buffers.residual, this.buffers.z);
      this.#dispatch(pass, "pressurePrepare", [
      this.#entry(0, reduction), this.#entry(1, this.buffers.state),
      ], 1);
      if (indirect) this.#encodePcgDispatch(pass);
    }
    for (let iteration = 0; iteration < maxIterations; iteration++) {
      const cellGroups = indirect ? { offset: 0 } : this.cellWorkgroups;
      this.#dispatch(pass, fused ? "applyMatrixReduce" : "applyMatrix", [
        this.#entry(0, this.buffers.params), this.#entry(1, this.buffers.cells),
        this.#entry(2, this.buffers.edges), this.#entry(3, this.buffers.direction),
        this.#entry(4, this.buffers.ap), this.#entry(5, this.buffers.state),
        ...(fused ? [this.#entry(6, this.buffers.reduction)] : []),
      ], cellGroups);
      reduction = fused ? this.#encodeReduction(pass, indirect) : this.#encodeDot(pass, this.buffers.direction, this.buffers.ap, this.buffers.state, indirect);
      this.#dispatch(pass, "pressureAlpha", [
        this.#entry(0, reduction), this.#entry(1, this.buffers.state),
      ], 1);
      const fusedUpdate = fused && !this.preconditioner;
      this.#dispatch(pass, fusedUpdate ? "pcgUpdateReduce" : "pcgUpdate", [
        this.#entry(0, this.buffers.params), this.#entry(1, this.buffers.cells),
        this.#entry(2, this.buffers.pressure), this.#entry(3, this.buffers.residual),
        this.#entry(4, this.buffers.z), this.#entry(5, this.buffers.direction),
        this.#entry(6, this.buffers.ap), this.#entry(7, this.buffers.state),
        ...(fusedUpdate ? [this.#entry(8, this.buffers.reduction)] : []),
      ], cellGroups);
      if (this.preconditioner) this.preconditioner.encode(pass);
      reduction = fusedUpdate ? this.#encodeReduction(pass, indirect) : this.#encodeDot(pass, this.buffers.residual, this.buffers.z, this.buffers.state, indirect);
      this.#dispatch(pass, "pressureBeta", [
        this.#entry(0, reduction), this.#entry(1, this.buffers.state),
      ], 1);
      if (indirect) this.#encodePcgDispatch(pass);
      this.#dispatch(pass, "pcgDirection", [
        this.#entry(0, this.buffers.params), this.#entry(1, this.buffers.cells),
        this.#entry(2, this.buffers.z), this.#entry(3, this.buffers.direction),
        this.#entry(4, this.buffers.state),
      ], cellGroups);
    }
    if (batched) pass.end();
  }

  #encodePcgDispatch(encoder) {
    this.#dispatch(encoder, "pcgDispatch", [
      this.#entry(0, this.buffers.params), this.#entry(1, this.buffers.state),
      this.#entry(2, this.buffers.pcgDispatch),
    ], 1);
  }

  #encodeScatter(encoder) {
    for (const source of this.topology.sources) {
      const solver = source.solver;
      this.#dispatch(encoder, "scatter", [
        this.#entry(0, this.scatterMappingBuffers.get(source.id)),
        this.#entry(1, this.buffers.velocity),
        this.#entry(2, this.buffers.pressure),
        this.#entry(3, solver.buffers.velocityA),
        this.#entry(4, solver.buffers.velocityB),
        this.#entry(5, solver.buffers.pressureA),
        this.#entry(6, solver.buffers.pressureB),
      ], Math.max(1, ceilDiv(source.mask.length, WORKGROUP_SIZE)));
    }
  }

  #encodeDot(encoder, fieldA, fieldB, state = this.buffers.state, indirect = false) {
    this.#dispatch(encoder, "dotReduce", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.cells),
      this.#entry(2, fieldA),
      this.#entry(3, fieldB),
      this.#entry(4, this.buffers.reduction),
      this.#entry(5, state),
    ], indirect ? { offset: 0 } : this.reductionWorkgroups);
    return this.#encodeReduction(encoder, indirect);
  }

  #encodeReduction(encoder, indirect = false) {
    let input = this.buffers.reduction;
    let count = this.reductionWorkgroups;
    let level = 1;
    while (count > 1) {
      const groups = Math.max(1, ceilDiv(count, WORKGROUP_SIZE));
      const output = this.reductionLevels[level];
      this.#dispatchShared(encoder, "sumPartialsReduce", [
        this.#entry(0, input),
        this.#entry(1, output),
      ], indirect ? { offset: level * 12 } : groups);
      input = output;
      count = groups;
      level++;
    }
    return input;
  }

  #dispatch(encoder, name, entries, groups) {
    const pipeline = this.pipelines.get(name);
    if (!pipeline) throw new Error(`Composite GPU pipeline ${name} is unavailable.`);
    this.#dispatchPipeline(encoder, `composite:${name}`, pipeline, entries, groups);
  }

  #dispatchShared(encoder, name, entries, groups) {
    const pipeline = this.baseSolver.pipelines.get(name);
    if (!pipeline) throw new Error(`Shared GPU pipeline ${name} is unavailable.`);
    this.#dispatchPipeline(encoder, `shared:${name}`, pipeline, entries, groups);
  }

  #dispatchPipeline(encoder, key, pipeline, entries, groups) {
    const bindGroup = this.#bindGroup(key, pipeline, entries);
    const nested = typeof encoder.beginComputePass === "function";
    const pass = nested ? encoder.beginComputePass({ label: key }) : encoder;
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    if (typeof groups === "object") pass.dispatchWorkgroupsIndirect(groups.buffer || this.buffers.pcgDispatch, groups.offset);
    else pass.dispatchWorkgroups(Math.max(1, Math.floor(groups)));
    if (nested) pass.end();
  }

  #bindGroup(key, pipeline, entries) {
    const resourceKey = entries.map(({ binding, resource }) => {
      const target = resource.buffer || resource;
      let id = this.resourceIds.get(target);
      if (!id) {
        id = this.nextResourceId++;
        this.resourceIds.set(target, id);
      }
      return `${binding}:${id}:${resource.offset || 0}:${resource.size || "all"}`;
    }).join("|");
    const cacheKey = `${key}|${resourceKey}`;
    let bindGroup = this.bindGroups.get(cacheKey);
    if (!bindGroup) {
      bindGroup = this.device.createBindGroup({
        label: `${key} bind group`,
        layout: pipeline.getBindGroupLayout(0),
        entries,
      });
      this.bindGroups.set(cacheKey, bindGroup);
    }
    return bindGroup;
  }

  #entry(binding, buffer) {
    return { binding, resource: { buffer } };
  }
}
