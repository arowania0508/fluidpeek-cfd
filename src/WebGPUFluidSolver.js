import './GpuResources.js';
import {physicalSlipFaceMask} from './PhysicalSlipBoundary.js';
import {amrParentSpanSlipBoundary} from './AmrSpanSlipBoundary.js';
import {validateDiffusionIterations, resolveExplicitTimeStep, EXPLICIT_DIFFUSION_SCHEME, AUTO_DT_POLICY} from './ExplicitDiffusionPolicy.js';
import {AutoTimeStepMonitor} from './AutoTimeStepMonitor.js';
import {
  DEFAULT_GRID,
  DEFAULT_SOLVER_OPTIONS,
  SHADER_FILES,
  flowAxisIndex,
  flowSignPositive,
  flowToVector,
  groundFaceCode,
  groundDistanceOffsetCells,
} from "./config.js?v=20261020-composite-poisson3";

const WORKGROUP = Object.freeze({ x: 8, y: 4, z: 4 });
const REDUCTION_WORKGROUP_SIZE = 256;
const PARAM_BUFFER_BYTES = 80;
const TURBULENCE_PARAM_BUFFER_BYTES = 48;
const PCG_STATE_BUFFER_BYTES = 48;
const AMR_TRANSFER_PARAM_BUFFER_BYTES = 96;
const DEFAULT_SHADER_BASE_URL = new URL("../shaders/", import.meta.url);
const DEVICE_RETRY_DELAYS_MS = Object.freeze([0, 650, 1800]);
const lostDevices = new WeakSet();
let sharedGpuContext = null;

function delay(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

function isRecoverableDeviceError(error) {
  const message = String(error?.message || error || "").toLowerCase();
  return message.includes("device_removed") ||
    message.includes("device lost") ||
    message.includes("devicelost") ||
    message.includes("requestdevice") ||
    message.includes("0x887a0005");
}

function watchDevice(context) {
  if (!context?.device || context.lossWatchAttached) return context;
  context.lossWatchAttached = true;
  context.device.lost.then(() => {
    lostDevices.add(context.device);
    if (sharedGpuContext?.device === context.device) sharedGpuContext = null;
  });
  return context;
}

async function requestDeviceWithRecovery() {
  let lastError = null;
  for (let attempt = 0; attempt < DEVICE_RETRY_DELAYS_MS.length; attempt += 1) {
    const waitMs = DEVICE_RETRY_DELAYS_MS[attempt];
    if (waitMs > 0) await delay(waitMs);
    try {
      return watchDevice(await globalThis.FluidPeekGpuResources.getContext());
    } catch (error) {
      lastError = error;
      if (!isRecoverableDeviceError(error) || attempt === DEVICE_RETRY_DELAYS_MS.length - 1) break;
    }
  }
  const detail = lastError?.message || String(lastError || "Unknown GPU error");
  throw new Error(
    `The GPU was reset by Windows while CFD was starting. FluidPeek retried the GPU connection but it is still unavailable. ` +
    `Close other GPU-heavy tabs or applications, then reload this page and run again. (${detail})`,
  );
}

function ceilDiv(value, divisor) {
  return Math.ceil(value / divisor);
}

function assertWebGPU() {
  if (!navigator.gpu) {
    throw new Error("WebGPU is not available in this browser context.");
  }
}

function makeStorageBuffer(device, label, byteLength) {
  return device.createBuffer({
    label,
    size: byteLength,
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST,
  });
}

function makeReadBuffer(device, label, byteLength) {
  return device.createBuffer({
    label,
    size: byteLength,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
}

function finiteOr(value, fallback) {
  return Number.isFinite(value) ? value : fallback;
}

function clampNumber(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function normalizedTurbulenceModel(options = {}) {
  const configured = String(options.turbulenceModel || "auto").toLowerCase();
  const legacyLes = String(options.lesModel || "none").toLowerCase();
  if (configured === "wale" || configured === "wale-les" || legacyLes === "wale") return "wale";
  if (configured === "smagorinsky" || legacyLes === "smagorinsky") return "smagorinsky";
  if (configured === "none" || configured === "laminar") return "none";
  if (configured === "sst-urans" || configured === "urans") return "sst-urans";
  if (configured === "sst-rans" || configured === "rans" || configured === "sst") return "sst-rans";
  return options.analysisMode === "unsteady" ? "sst-urans" : "sst-rans";
}

function turbulenceModelCode(options = {}) {
  const model = normalizedTurbulenceModel(options);
  if (model === "smagorinsky") return 1;
  if (model === "wale") return 2;
  if (model === "sst-rans") return 3;
  if (model === "sst-urans") return 4;
  return 0;
}

function normalizeDomain(grid, domain, dx) {
  const cellSize = Math.max(Number(domain?.cellSize ?? dx) || 1, 1e-12);
  const size = {
    x: grid.x * cellSize,
    y: grid.y * cellSize,
    z: grid.z * cellSize,
  };
  const origin = {
    x: Number.isFinite(domain?.origin?.x) ? domain.origin.x : -size.x * 0.5,
    y: Number.isFinite(domain?.origin?.y) ? domain.origin.y : -size.y * 0.5,
    z: Number.isFinite(domain?.origin?.z) ? domain.origin.z : -size.z * 0.5,
  };
  return {
    origin,
    size,
    center: {
      x: origin.x + size.x * 0.5,
      y: origin.y + size.y * 0.5,
      z: origin.z + size.z * 0.5,
    },
    cellSize,
    unit: domain?.unit || "m",
  };
}

export class WebGPUFluidSolver {
  constructor({
    grid = DEFAULT_GRID,
    domain = null,
    shaderBaseUrl = DEFAULT_SHADER_BASE_URL,
    options = {},
    gpuContext = null,
    bufferArena = null,
    blockId = null,
  } = {}) {
    this.grid = { ...grid };
    this.shaderBaseUrl = shaderBaseUrl;
    this.options = { ...DEFAULT_SOLVER_OPTIONS, ...options };
    validateDiffusionIterations(this.options);
    this.gpuContext = gpuContext;
    this.bufferArena = bufferArena;
    this.blockId = blockId;
    this.bufferLease = null;
    this.domain = normalizeDomain(this.grid, domain, this.options.dx);
    this.options.dx = this.domain.cellSize;
    this.device = null;
    this.adapter = null;
    this.pipelines = new Map();
    this.buffers = {};
    this.bindGroupCache = new Map();
    this.bindGroupResourceIds = new WeakMap();
    this.nextBindGroupResourceId = 1;
    this.stepCount = 0;
    this.timeSeconds = 0;
    this.lastSubmittedAt = 0;
    this.lastDiagnostics = null;
    this.lastPressureSolve = null;
    this.lastMassConservation = null;
    this.currentMask = null;
    this.currentSdf = null;
    this.distributedPressureSolver = null;
    this.distributedStepSolver = null;
    this.distributedStats = {
      remoteSteps: 0,
      localScheduledSteps: 0,
      localFallbackSteps: 0,
      acceptedBlocks: 0,
      spentPoints: 0,
    };
    this.readbackStats = {
      fieldCalls: 0,
      fieldBytes: 0,
      reductionCalls: 0,
      reductionBytes: 0,
    };
    this.amrTransferStats = {
      initializationPasses: 0,
      haloPasses: 0,
      restrictionPasses: 0,
      refluxPasses: 0,
      cpuFieldReadbacks: 0,
    };
  }

  get cellCount() {
    return this.grid.x * this.grid.y * this.grid.z;
  }

  get byteSizes() {
    return {
      scalar: this.cellCount * Float32Array.BYTES_PER_ELEMENT,
      velocity: this.cellCount * 4 * Float32Array.BYTES_PER_ELEMENT,
    };
  }

  getReadbackStats() {
    return { ...this.readbackStats };
  }

  getAmrTransferStats() {
    return { ...this.amrTransferStats };
  }

  async initialize() {
    assertWebGPU();
    this.bindGroupCache.clear();
    this.bindGroupResourceIds = new WeakMap();
    this.nextBindGroupResourceId = 1;
    const suppliedContext = this.gpuContext?.device && !lostDevices.has(this.gpuContext.device)
      ? this.gpuContext
      : null;
    const cachedContext = sharedGpuContext?.device && !lostDevices.has(sharedGpuContext.device)
      ? sharedGpuContext
      : null;
    const context = watchDevice(suppliedContext || cachedContext) || await requestDeviceWithRecovery();
    this.adapter = context.adapter || null;
    this.device = globalThis.FluidPeekGpuResources.trackDevice(context.device);
    context.device = this.device;
    this.pipelines = context.pipelines || new Map();

    if (this.byteSizes.velocity > this.device.limits.maxStorageBufferBindingSize) {
      throw new Error(
        `Grid velocity buffer requires ${this.byteSizes.velocity} bytes, ` +
        `but this GPU allows ${this.device.limits.maxStorageBufferBindingSize}.`,
      );
    }

    if (!context.pipelines || !Object.keys(SHADER_FILES).every(name => context.pipelines.has(name))) {
      if (!context.pipelinePromise) {
        context.pipelinePromise = this.#loadPipelines().then(() => {
          context.pipelines = this.pipelines;
          return this.pipelines;
        }).finally(() => { context.pipelinePromise = null; });
      }
      this.pipelines = await context.pipelinePromise;
    }
    this.gpuContext = context;
    sharedGpuContext = context;
    if (this.bufferArena) {
      if (this.options.synchronizedCompositeAmr !== true) throw new Error('AMR buffer arenas require composite initialization.');
      this.bufferLease = this.bufferArena.acquire(this.blockId, this.cellCount);
      this.buffers = this.bufferLease.buffers;
      // Parent prolongation fills the fields before step 1; do not upload a
      // temporary uniform state which would immediately be overwritten.
      this.fieldGeneration = (this.fieldGeneration || 0) + 1;
    } else {
      try { await globalThis.FluidPeekGpuResources.allocationScope(this.device,device=>this.#allocateBuffers(device)); }
      catch(error){this.disposeBuffers();throw error;}
      this.resetFields();
    }
  }

  getGpuContext() {
    return {
      adapter: this.adapter,
      device: this.device,
      pipelines: this.pipelines,
    };
  }

  async resize(grid, domain = null) {
    this.grid = { ...grid };
    this.domain = normalizeDomain(this.grid, domain || this.domain, this.options.dx);
    this.options.dx = this.domain.cellSize;
    if (this.currentMask?.length !== this.cellCount) this.currentMask = null;
    if (this.currentSdf?.length !== this.cellCount) this.currentSdf = null;
    this.disposeBuffers();
    this.bufferArena = null;
    try { await globalThis.FluidPeekGpuResources.allocationScope(this.device,device=>this.#allocateBuffers(device)); }
    catch(error){this.disposeBuffers();throw error;}
    this.resetFields();
  }

  disposeBuffers() {
    this.autoDtMonitor?.dispose();this.autoDtMonitor=null;this.autoTimeStepEvidence=null;this.compositeTimeStepDecision=null;
    this.bufferLease?.release();
    this.bufferLease = null;
    this.bindGroupCache.clear();
    this.bindGroupResourceIds = new WeakMap();
    this.nextBindGroupResourceId = 1;
    for (const buffer of Object.values(this.buffers)) {
      if (buffer && typeof buffer.destroy === "function") {
        buffer.destroy();
      }
    }
    this.buffers = {};
  }

  setOptions(nextOptions) {
    const previousModel = normalizedTurbulenceModel(this.options);
    const previousFlow = String(this.options.flow || DEFAULT_SOLVER_OPTIONS.flow).toLowerCase();
    const previousInletSpeed = Number(this.options.inletSpeed);
    const updatedOptions = { ...this.options, ...nextOptions };
    validateDiffusionIterations(updatedOptions);
    this.options = updatedOptions;
    this.autoTimeStepEvidence=null;this.compositeTimeStepDecision=null;
    if (nextOptions?.domain || Number.isFinite(nextOptions?.dx)) {
      this.domain = normalizeDomain(
        this.grid,
        nextOptions.domain || this.domain,
        nextOptions.dx || this.domain.cellSize,
      );
      this.options.dx = this.domain.cellSize;
    }
    const flowInputsChanged = previousFlow !== String(this.options.flow || DEFAULT_SOLVER_OPTIONS.flow).toLowerCase() ||
      previousInletSpeed !== Number(this.options.inletSpeed);
    const turbulenceInputsChanged = previousModel !== normalizedTurbulenceModel(this.options) || [
      "inletSpeed",
      "viscosity",
      "turbulenceIntensity",
      "turbulenceLengthScale",
      "characteristicLength",
      "sstBetaStar",
      "sstA1",
    ].some((key) => Object.prototype.hasOwnProperty.call(nextOptions || {}, key));
    if (flowInputsChanged && this.device && this.stepCount === 0) {
      this.resetFields();
      return;
    }
    if (turbulenceInputsChanged && this.device && this.buffers.turbulenceA) {
      this.#resetTurbulenceFields();
    }
  }

  setDistributedPressureSolver(callback) {
    this.distributedPressureSolver = typeof callback === "function" ? callback : null;
  }

  setDistributedStepSolver(callback) {
    this.distributedStepSolver = typeof callback === "function" ? callback : null;
  }

  #createInitialTurbulenceField() {
    const field = new Float32Array(this.cellCount * 4);
    const speed = Math.max(Math.abs(Number(this.options.inletSpeed) || 0), 1e-6);
    const intensity = clampNumber(Number(this.options.turbulenceIntensity) || 0.05, 1e-4, 0.5);
    const betaStar = clampNumber(Number(this.options.sstBetaStar) || 0.09, 1e-4, 1);
    const characteristicLength = Math.max(
      Number(this.options.characteristicLength) || 0,
      this.domain.cellSize,
    );
    const lengthScale = Math.max(
      Number(this.options.turbulenceLengthScale) || characteristicLength * 0.07,
      this.domain.cellSize,
    );
    const k = Math.max(1.5 * (intensity * speed) ** 2, 1e-12);
    const omega = Math.max(Math.sqrt(k) / (betaStar ** 0.25 * lengthScale), 1e-6);
    const a1 = clampNumber(Number(this.options.sstA1) || 0.31, 0.01, 1);
    const maxRatio = Math.max(1, Number(this.options.sstMaxViscosityRatio) || 1000);
    const molecular = Math.max(Number(this.options.viscosity) || 0, 1e-12);
    const eddyViscosity = Math.min(a1 * k / Math.max(a1 * omega, 1e-9), molecular * maxRatio);
    for (let cell = 0; cell < this.cellCount; cell += 1) {
      const offset = cell * 4;
      if (this.currentMask?.[cell] < 0.5) {
        field[offset + 1] = omega;
        continue;
      }
      field[offset] = k;
      field[offset + 1] = omega;
      field[offset + 2] = eddyViscosity;
      field[offset + 3] = 1;
    }
    return field;
  }

  #resetTurbulenceFields() {
    if (!this.device || !this.buffers.turbulenceA || !this.buffers.turbulenceB) return;
    const turbulence = this.#createInitialTurbulenceField();
    this.device.queue.writeBuffer(this.buffers.turbulenceA, 0, turbulence);
    this.device.queue.writeBuffer(this.buffers.turbulenceB, 0, turbulence);
  }

  resetFields({ preserveGpuGeometry = false } = {}) {
    if (!this.device) return;
    this.fieldGeneration = (this.fieldGeneration || 0) + 1;

    this.readbackStats.fieldCalls = 0;
    this.readbackStats.fieldBytes = 0;
    this.readbackStats.reductionCalls = 0;
    this.readbackStats.reductionBytes = 0;
    this.amrTransferStats.initializationPasses = 0;
    this.amrTransferStats.haloPasses = 0;
    this.amrTransferStats.restrictionPasses = 0;
    this.amrTransferStats.cpuFieldReadbacks = 0;

    const velocity = new Float32Array(this.cellCount * 4);
    const turbulence = this.#createInitialTurbulenceField();
    const mask = this.currentMask?.length === this.cellCount
      ? this.currentMask
      : new Float32Array(this.cellCount).fill(1);
    const sdf = this.currentSdf?.length === this.cellCount
      ? this.currentSdf
      : new Float32Array(this.cellCount).fill(Math.max(
        this.domain.size.x,
        this.domain.size.y,
        this.domain.size.z,
      ));
    this.currentMask = mask;
    this.currentSdf = sdf;
    const inflow = flowToVector(this.options.flow, this.options.inletSpeed);

    for (let cell = 0; cell < this.cellCount; cell += 1) {
      const offset = cell * 4;
      if (mask[cell] > 0.5) {
        velocity[offset + 0] = inflow[0];
        velocity[offset + 1] = inflow[1];
        velocity[offset + 2] = inflow[2];
      }
    }

    this.device.queue.writeBuffer(this.buffers.velocityA, 0, velocity);
    this.device.queue.writeBuffer(this.buffers.velocityB, 0, velocity);
    const reset = this.device.createCommandEncoder({label:'FluidPeek clear pressure workspaces'});
    for (const key of ['pressureA','pressureB','pressureCorrection','divergence','pressureResidual','pcgZ','pcgDirection','pcgAp']) {
      if (this.buffers[key]) reset.clearBuffer(this.buffers[key]);
    }
    this.device.queue.submit([reset.finish()]);
    this.device.queue.writeBuffer(this.buffers.turbulenceA, 0, turbulence);
    this.device.queue.writeBuffer(this.buffers.turbulenceB, 0, turbulence);
    if (!preserveGpuGeometry) {
      this.device.queue.writeBuffer(this.buffers.mask, 0, mask);
      this.device.queue.writeBuffer(this.buffers.sdf, 0, sdf);
    }
    this.stepCount = 0;
    this.timeSeconds = 0;
    this.lastDiagnostics = null;
    this.lastPressureSolve = null;
    this.lastMassConservation = null;
    this.distributedStats = {
      remoteSteps: 0,
      localScheduledSteps: 0,
      localFallbackSteps: 0,
      acceptedBlocks: 0,
      spentPoints: 0,
    };
  }

  writeFields({ velocity, pressure, turbulence = null, step = null, time = null } = {}) {
    if (!(velocity instanceof Float32Array) || velocity.length !== this.cellCount * 4) {
      throw new Error(`Velocity field must contain ${this.cellCount * 4} Float32 values.`);
    }
    if (!(pressure instanceof Float32Array) || pressure.length !== this.cellCount) {
      throw new Error(`Pressure field must contain ${this.cellCount} Float32 values.`);
    }
    if (!this.device) throw new Error("The GPU device is not initialized.");
    this.fieldGeneration = (this.fieldGeneration || 0) + 1;
    this.device.queue.writeBuffer(this.buffers.velocityA, 0, velocity);
    this.device.queue.writeBuffer(this.buffers.velocityB, 0, velocity);
    this.device.queue.writeBuffer(this.buffers.pressureA, 0, pressure);
    this.device.queue.writeBuffer(this.buffers.pressureB, 0, pressure);
    if (turbulence != null) {
      if (!(turbulence instanceof Float32Array) || turbulence.length !== this.cellCount * 4) {
        throw new Error(`Turbulence field must contain ${this.cellCount * 4} Float32 values.`);
      }
      this.device.queue.writeBuffer(this.buffers.turbulenceA, 0, turbulence);
      this.device.queue.writeBuffer(this.buffers.turbulenceB, 0, turbulence);
    }
    if (Number.isFinite(Number(step))) this.stepCount = Math.max(0, Math.floor(Number(step)));
    if (Number.isFinite(Number(time))) this.timeSeconds = Math.max(0, Number(time));
    this.lastDiagnostics = null;
    this.lastPressureSolve = null;
    this.lastMassConservation = null;
  }

  copyFieldsFromSolverGpu(parentSolver, { haloOnly = false, haloCells = null, encoder: suppliedEncoder = null } = {}) {
    this.#assertCompatibleAmrSolver(parentSolver);
    if (suppliedEncoder) {
      this.transferEncoders ||= new WeakSet();
      if (this.transferEncoders.has(suppliedEncoder)) throw new Error('A block transfer encoder cannot reuse one block uniform range.');
      this.transferEncoders.add(suppliedEncoder);
    }
    const halo = Math.max(
      0,
      Math.floor(Number(haloCells ?? this.options.fixedHaloCells) || 0),
    );
    this.#writeAmrTransferParams(parentSolver, this, {
      haloCells: halo,
      mode: haloOnly ? 1 : 0,
    });
    const encoder = suppliedEncoder || this.device.createCommandEncoder({
      label: haloOnly ? "FluidPeek GPU AMR halo prolongation" : "FluidPeek GPU AMR initialization",
    });
    this.#dispatchGrid(encoder, "amrProlongateFlow", [
      this.#entry(0, this.buffers.amrTransferParams),
      this.#entry(1, parentSolver.buffers.velocityA),
      this.#entry(2, parentSolver.buffers.pressureA),
      this.#entry(3, parentSolver.buffers.mask),
      this.#entry(4, this.buffers.velocityA),
      this.#entry(5, this.buffers.velocityB),
      this.#entry(6, this.buffers.pressureA),
      this.#entry(7, this.buffers.pressureB),
      this.#entry(8, this.buffers.mask),
    ], this.grid);
    this.#dispatchGrid(encoder, "amrProlongateTurbulence", [
      this.#entry(0, this.buffers.amrTransferParams),
      this.#entry(1, parentSolver.buffers.turbulenceA),
      this.#entry(2, parentSolver.buffers.mask),
      this.#entry(3, this.buffers.turbulenceA),
      this.#entry(4, this.buffers.turbulenceB),
      this.#entry(5, this.buffers.mask),
    ], this.grid);
    if (!suppliedEncoder) this.device.queue.submit([encoder.finish()]);
    if (haloOnly) {
      this.amrTransferStats.haloPasses += 1;
    } else {
      this.amrTransferStats.initializationPasses += 1;
      this.stepCount = parentSolver.stepCount;
      this.timeSeconds = parentSolver.timeSeconds;
    }
    return {
      gpuResident: true,
      mode: haloOnly ? "halo" : "initialize",
      haloCells: halo,
      cpuReadbacks: 0,
    };
  }

  restrictFieldsFromSolverGpu(childSolver, { haloCells = null } = {}) {
    this.#assertCompatibleAmrSolver(childSolver);
    const halo = Math.max(
      0,
      Math.floor(Number(haloCells ?? childSolver.options.fixedHaloCells) || 0),
    );
    const ratio = Number(this.domain.cellSize) / Math.max(Number(childSolver.domain.cellSize), 1e-12);
    if (ratio < 1.5 || ratio > 2.5) {
      return {
        gpuResident: true,
        applied: false,
        reason: "non-2-to-1-level",
        ratio,
        cpuReadbacks: 0,
      };
    }
    this.#writeAmrTransferParams(this, childSolver, { haloCells: halo, mode: 0 });
    const encoder = this.device.createCommandEncoder({ label: "FluidPeek GPU AMR restriction" });
    this.#dispatchGrid(encoder, "amrRestrictVelocity", [
      this.#entry(0, this.buffers.amrTransferParams),
      this.#entry(1, childSolver.buffers.velocityA),
      this.#entry(2, childSolver.buffers.mask),
      this.#entry(3, childSolver.buffers.sdf),
      this.#entry(4, this.buffers.velocityA),
      this.#entry(5, this.buffers.velocityB),
      this.#entry(6, this.buffers.mask),
    ], this.grid);
    this.#dispatchGrid(encoder, "amrRestrictPressure", [
      this.#entry(0, this.buffers.amrTransferParams),
      this.#entry(1, childSolver.buffers.pressureA),
      this.#entry(2, childSolver.buffers.mask),
      this.#entry(3, childSolver.buffers.sdf),
      this.#entry(4, this.buffers.pressureA),
      this.#entry(5, this.buffers.pressureB),
      this.#entry(6, this.buffers.mask),
    ], this.grid);
    this.#dispatchGrid(encoder, "amrRestrictTurbulence", [
      this.#entry(0, this.buffers.amrTransferParams),
      this.#entry(1, childSolver.buffers.turbulenceA),
      this.#entry(2, childSolver.buffers.mask),
      this.#entry(3, childSolver.buffers.sdf),
      this.#entry(4, this.buffers.turbulenceA),
      this.#entry(5, this.buffers.turbulenceB),
      this.#entry(6, this.buffers.mask),
    ], this.grid);
    this.device.queue.submit([encoder.finish()]);
    this.amrTransferStats.restrictionPasses += 1;
    return {
      gpuResident: true,
      applied: true,
      method: "volume-weighted-2-to-1-gpu-restriction",
      ratio,
      haloCells: halo,
      cpuReadbacks: 0,
    };
  }

  refluxFieldsFromSolverGpu(childSolver, { haloCells = null } = {}) {
    this.#assertCompatibleAmrSolver(childSolver);
    const halo = Math.max(
      0,
      Math.floor(Number(haloCells ?? childSolver.options.fixedHaloCells) || 0),
    );
    const ratio = Number(this.domain.cellSize) / Math.max(Number(childSolver.domain.cellSize), 1e-12);
    if (ratio < 1.5 || ratio > 2.5) {
      return {
        gpuResident: true,
        applied: false,
        reason: "non-2-to-1-level",
        ratio,
        cpuReadbacks: 0,
      };
    }
    this.#writeAmrTransferParams(this, childSolver, { haloCells: halo, mode: 0 });
    const encoder = this.device.createCommandEncoder({ label: "FluidPeek GPU AMR face-flux reflux" });
    this.#dispatchGrid(encoder, "amrRefluxVelocity", [
      this.#entry(0, this.buffers.amrTransferParams),
      this.#entry(1, childSolver.buffers.velocityA),
      this.#entry(2, childSolver.buffers.mask),
      this.#entry(3, childSolver.buffers.sdf),
      this.#entry(4, this.buffers.velocityA),
      this.#entry(5, this.buffers.velocityB),
      this.#entry(6, this.buffers.mask),
      this.#entry(7, this.buffers.sdf),
    ], this.grid);
    this.device.queue.submit([encoder.finish()]);
    this.amrTransferStats.refluxPasses += 1;
    return {
      gpuResident: true,
      applied: true,
      method: "area-weighted-2-to-1-gpu-face-flux-reflux",
      ratio,
      haloCells: halo,
      cpuReadbacks: 0,
    };
  }

  setMask(mask) {
    if (!(mask instanceof Float32Array)) {
      throw new Error("Mask must be a Float32Array.");
    }
    if (mask.length !== this.cellCount) {
      throw new Error(`Mask length ${mask.length} does not match ${this.cellCount} cells.`);
    }
    this.currentMask = mask;
    if (this.device && this.buffers.mask) {
      this.device.queue.writeBuffer(this.buffers.mask, 0, mask);
    }
  }

  setSignedDistance(sdf) {
    if (!(sdf instanceof Float32Array)) {
      throw new Error("Signed distance field must be a Float32Array.");
    }
    if (sdf.length !== this.cellCount) {
      throw new Error(`SDF length ${sdf.length} does not match ${this.cellCount} cells.`);
    }
    this.currentSdf = sdf;
    if (this.device && this.buffers.sdf) {
      this.device.queue.writeBuffer(this.buffers.sdf, 0, sdf);
    }
  }

  advance(substeps = 1) {
    if (!this.device) return;
    if (this.#usesAsyncPressureSolver()) {
      throw new Error("The PCG pressure solver requires advanceAsync().");
    }
    if (!this.buffers.divergence) throw new Error('Deferred AMR pressure workspaces require advanceAsync().');
    const count = Math.max(1, Math.floor(substeps));

    if(this.options.autoTimeStep && count>1)throw new Error('AUTO multi-step advancement requires advanceAsync().');

    for (let step = 0; step < count; step += 1) {
      this.#applyAutoTimeStep();
      this.#writeParams();
      const encoder = this.device.createCommandEncoder({
        label: "FluidPeek CFD step",
      });

      this.#dispatchAdvection(encoder);
      this.#dispatchTurbulence(encoder);

      const diffusionIterations = validateDiffusionIterations(this.options);
      for (let i = 0; i < diffusionIterations; i += 1) {
        this.#dispatch(encoder, "diffuse", [
          this.#entry(0, this.buffers.params),
          this.#entry(1, this.buffers.velocityA),
          this.#entry(2, this.buffers.velocityB),
          this.#entry(3, this.buffers.mask),
          this.#entry(4, this.buffers.turbulenceParams),
          this.#entry(5, this.buffers.turbulenceA),
        ]);
        this.#swap("velocityA", "velocityB");
      }

      this.#dispatchIbm(encoder);

      this.#dispatch(encoder, "boundary", [
        this.#entry(0, this.buffers.params),
        this.#entry(1, this.buffers.velocityA),
        this.#entry(2, this.buffers.mask),
        this.#entry(3, this.buffers.turbulenceParams),
      ]);

      this.#dispatch(encoder, "divergence", [
        this.#entry(0, this.buffers.params),
        this.#entry(1, this.buffers.velocityA),
        this.#entry(2, this.buffers.divergence),
        this.#entry(3, this.buffers.mask),
        this.#entry(4, this.buffers.sdf),
      ]);

      const pressureIterations = Math.max(1, this.options.pressureIterations | 0);
      if (this.options.pressureSolver === "redBlackSor" && this.pipelines.has("redBlackPressure")) {
        this.#writeParams({ target: this.buffers.params, pressureParity: 0 });
        this.#writeParams({ target: this.buffers.paramsAlt, pressureParity: 1 });
        for (let i = 0; i < pressureIterations; i += 1) {
          this.#dispatch(encoder, "redBlackPressure", [
            this.#entry(0, this.buffers.params),
            this.#entry(1, this.buffers.pressureA),
            this.#entry(2, this.buffers.divergence),
            this.#entry(3, this.buffers.mask),
            this.#entry(4, this.buffers.sdf),
          ]);
          this.#dispatch(encoder, "redBlackPressure", [
            this.#entry(0, this.buffers.paramsAlt),
            this.#entry(1, this.buffers.pressureA),
            this.#entry(2, this.buffers.divergence),
            this.#entry(3, this.buffers.mask),
            this.#entry(4, this.buffers.sdf),
          ]);
        }
      } else {
        this.#writeParams({ target: this.buffers.params });
        for (let i = 0; i < pressureIterations; i += 1) {
          this.#dispatch(encoder, "jacobiPressure", [
            this.#entry(0, this.buffers.params),
            this.#entry(1, this.buffers.pressureA),
            this.#entry(2, this.buffers.pressureB),
            this.#entry(3, this.buffers.divergence),
            this.#entry(4, this.buffers.mask),
            this.#entry(5, this.buffers.sdf),
          ]);
          this.#swap("pressureA", "pressureB");
        }
      }

      this.#dispatch(encoder, "poissonResidual", [
        this.#entry(0, this.buffers.params),
        this.#entry(1, this.buffers.pressureA),
        this.#entry(2, this.buffers.divergence),
        this.#entry(3, this.buffers.pressureResidual),
        this.#entry(4, this.buffers.mask),
        this.#entry(5, this.buffers.sdf),
      ]);
      this.lastPressureSolve = {
        solver: this.options.pressureSolver === "redBlackSor" ? "redBlackSor" : "jacobi",
        iterations: pressureIterations,
        converged: false,
        residualL2: null,
      };

      this.#writeParams();

      this.#dispatch(encoder, "project", [
        this.#entry(0, this.buffers.params),
        this.#entry(1, this.buffers.pressureA),
        this.#entry(2, this.buffers.velocityA),
        this.#entry(3, this.buffers.velocityB),
        this.#entry(4, this.buffers.mask),
        this.#entry(5, this.buffers.sdf),
      ]);
      this.#swap("velocityA", "velocityB");

      this.#dispatchIbm(encoder);

      this.#dispatch(encoder, "boundary", [
        this.#entry(0, this.buffers.params),
        this.#entry(1, this.buffers.velocityA),
        this.#entry(2, this.buffers.mask),
        this.#entry(3, this.buffers.turbulenceParams),
      ]);

      this.#encodeMassConservationCleanup(encoder);

      this.device.queue.submit([encoder.finish()]);
      this.stepCount += 1;
      this.timeSeconds += Number(this.options.dt) || 0;
      this.lastSubmittedAt = performance.now();
    }
  }

  async advanceAsync(substeps = 1) {
    if (!this.device) return;
    await this.#ensureLocalPressureWorkspace();
    const count = Math.max(1, Math.floor(substeps));
    if (!this.#usesAsyncPressureSolver()) {
      for(let step=0;step<count;step++){
        if(this.options.autoTimeStep)await this.measureTimeStepRatesAsync();
        this.advance(1);
      }
      await this.device.queue.onSubmittedWorkDone();
      return;
    }

    for (let step = 0; step < count; step += 1) {
      if(this.options.autoTimeStep)await this.measureTimeStepRatesAsync();
      if (this.options.pressureSolver === "distributedSchwarz") {
        if (this.distributedStepSolver && !this.#usesTransportedTurbulence()) {
          try {
            await this.#advanceOneStepFullyDistributed();
          } catch (error) {
            console.warn("Distributed full CFD step failed; using the local/pressure fallback.", error);
            this.distributedStats.localFallbackSteps += 1;
            await this.#advanceOneStepDistributed();
          }
        } else {
          await this.#advanceOneStepDistributed();
        }
      } else {
        this.#advanceOneStepPcg();
      }
    }
  }

  async advancePredictorAsync({ wait = false, skipAdvection = false, encoder: suppliedEncoder = null } = {}) {
    if (!this.device) throw new Error("Solver has not been initialized.");
    if (suppliedEncoder) {
      if (wait) throw new Error('Submit the batched predictor before waiting.');
      this.predictorEncoders ||= new WeakSet();
      if (this.predictorEncoders.has(suppliedEncoder)) throw new Error('A predictor encoder cannot reuse one block uniform range.');
      this.predictorEncoders.add(suppliedEncoder);
    }
    if(this.options.autoTimeStep && (this.autoTimeStepEvidence?.step!==this.stepCount || this.autoTimeStepEvidence?.generation!==(this.fieldGeneration||0)))await this.measureTimeStepRatesAsync();
    this.#applyAutoTimeStep();
    this.#writeParams();
    const encoder = suppliedEncoder || this.device.createCommandEncoder({
      label: "FluidPeek composite AMR predictor",
    });
    this.#encodePredictorTransport(encoder, { skipAdvection });
    if (!suppliedEncoder) this.device.queue.submit([encoder.finish()]);
    if (wait) await this.device.queue.onSubmittedWorkDone();
    return {
      gpuResident: true,
      projected: false,
      step: this.stepCount,
      time: this.timeSeconds,
      cpuReadbacks: 0,
    };
  }

  async completeExternalProjectionAsync({ wait = false, applyIbm = false, preserveProjectedVelocity = false } = {}) {
    if (!this.device) throw new Error("Solver has not been initialized.");
    if (preserveProjectedVelocity && applyIbm) {
      throw new Error('Cannot reapply IBM while preserving a composite projected velocity.');
    }
    // The composite face operator already imposes physical boundary fluxes.
    // Replacing boundary-adjacent fluid-cell velocities after that projection
    // would desynchronize them from the retained global velocity and face flux.
    if (applyIbm || !preserveProjectedVelocity || !this.bufferArena) {
      this.#writeParams();
      const encoder = this.device.createCommandEncoder({label:"FluidPeek composite AMR projected boundary finalize"});
      if (applyIbm) this.#dispatchIbm(encoder);
      if (!preserveProjectedVelocity) this.#dispatch(encoder, "boundary", [
        this.#entry(0, this.buffers.params), this.#entry(1, this.buffers.velocityA),
        this.#entry(2, this.buffers.mask), this.#entry(3, this.buffers.turbulenceParams),
      ]);
      this.device.queue.submit([encoder.finish()]);
    }
    this.stepCount += 1;
    this.timeSeconds += Number(this.options.dt) || 0;
    this.lastSubmittedAt = performance.now();
    if (wait) await this.device.queue.onSubmittedWorkDone();
    return {
      gpuResident: true,
      projected: true,
      step: this.stepCount,
      time: this.timeSeconds,
      cpuReadbacks: 0,
    };
  }

  async enforceMassConservation({ iterations = null, wait = true } = {}) {
    if (!this.device) {
      throw new Error("Solver has not been initialized.");
    }
    await this.#ensureLocalPressureWorkspace();
    this.#writeParams();
    const encoder = this.device.createCommandEncoder({
      label: "FluidPeek GPU-resident mass conservation",
    });
    const result = this.#encodeMassConservationCleanup(encoder, {
      force: true,
      iterations,
    });
    this.device.queue.submit([encoder.finish()]);
    if (wait) await this.device.queue.onSubmittedWorkDone();
    return {
      ...result,
      step: this.stepCount,
      time: this.timeSeconds,
    };
  }

  async #advanceOneStepFullyDistributed() {
    this.#applyAutoTimeStep();
    const fields = await this.readFields({ pressure: true, mask: false, sdf: true });
    const inflow = flowToVector(this.options.flow, this.options.inletSpeed);
    const result = await this.distributedStepSolver({
      velocity: fields.velocity,
      pressure: fields.pressure,
      mask: fields.mask,
      sdf: fields.sdf,
      grid: { ...this.grid },
      step: this.stepCount,
      time: this.timeSeconds,
      dt: Number(this.options.dt),
      dx: Number(this.options.dx),
      viscosity: Number(this.options.viscosity),
        analysisMode: this.options.analysisMode === "unsteady" ? "unsteady" : "steady",
        turbulenceModel: normalizedTurbulenceModel(this.options),
      lesModel: this.options.lesModel || "none",
      smagorinskyConstant: Number(this.options.smagorinskyConstant) || 0.17,
      waleConstant: Number(this.options.waleConstant) || 0.325,
      lesMaxViscosityRatio: Number(this.options.lesMaxViscosityRatio) || 100,
      ibmRelaxation: Number(this.options.ibmRelaxation),
      wallModel: this.options.wallModel,
      inflow,
      bodyVelocity: Array.isArray(this.options.bodyVelocity) ? this.options.bodyVelocity : [0, 0, 0],
      flowAxis: flowAxisIndex(this.options.flow),
      flowPositive: flowSignPositive(this.options.flow),
      groundFace: groundFaceCode(
        this.options.groundEnabled,
        this.options.groundDirection,
        this.options.flow,
      ),
      diffusionIterations: validateDiffusionIterations(this.options),
      allowZeroDiffusion: this.options.allowZeroDiffusion === true,
      diffusionScheme: EXPLICIT_DIFFUSION_SCHEME,
      autoDtPolicy:AUTO_DT_POLICY,
      timeAccuracyDt:this.options.timeAccuracyDt,
      coupledStabilityDt:this.options.coupledStabilityDt,
      timeStepComposition:this.options.timeStepComposition,
      cflTarget: this.options.cflTarget,
      diffusionSafety: this.options.diffusionSafety,
      diffusionAccuracyDt: this.options.diffusionAccuracyDt,
      pressureIterations: Number(this.options.pressureIterations) || 20,
      pressureOmega: Math.min(1, Number(this.options.pressureOmega) || 0.85),
      pressureTolerance: Number(this.options.pressureTolerance),
      pressureRelativeTolerance: Number(this.options.pressureRelativeTolerance),
    });
    if (!(result?.velocity instanceof Float32Array) || result.velocity.length !== this.cellCount * 4) {
      throw new Error("Distributed full-step solver returned an invalid velocity field.");
    }
    if (!(result?.pressure instanceof Float32Array) || result.pressure.length !== this.cellCount) {
      throw new Error("Distributed full-step solver returned an invalid pressure field.");
    }
    if (result.metadata?.diffusionScheme !== EXPLICIT_DIFFUSION_SCHEME ||
        result.metadata?.autoDtPolicy !== AUTO_DT_POLICY ||
        result.metadata?.diffusionIterations !== validateDiffusionIterations(this.options) ||
        Number(result.metadata?.dt) !== Number(this.options.dt)) {
      throw new Error('Distributed full-step result has incompatible diffusion scheme, pass count or dt.');
    }
    this.device.queue.writeBuffer(this.buffers.velocityA, 0, result.velocity);
    this.device.queue.writeBuffer(this.buffers.velocityB, 0, result.velocity);
    this.device.queue.writeBuffer(this.buffers.pressureA, 0, result.pressure);
    this.device.queue.writeBuffer(this.buffers.pressureB, 0, result.pressure);
    this.#writeParams();
    const conservationEncoder = this.device.createCommandEncoder({
      label: "FluidPeek distributed result conservation",
    });
    this.#encodeMassConservationCleanup(conservationEncoder);
    this.device.queue.submit([conservationEncoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    this.stepCount += 1;
    this.timeSeconds += Number(this.options.dt) || 0;
    this.lastSubmittedAt = performance.now();
    this.distributedStats.remoteSteps += 1;
    this.distributedStats.acceptedBlocks += Number(result.metadata?.acceptedBlocks) || 0;
    this.distributedStats.spentPoints += Number(result.metadata?.spentPoints) || 0;
    this.lastPressureSolve = {
      solver: "distributed-full-step-jacobi",
      protocol: "full-cfd-step-v1",
      converged: result.metadata?.converged === true,
      iterations: Number(this.options.pressureIterations) || 0,
      residualL2: Number.isFinite(Number(result.metadata?.pressureResidualL2))
        ? Number(result.metadata.pressureResidualL2)
        : null,
      relativeResidual: Number.isFinite(Number(result.metadata?.pressureRelativeResidual))
        ? Number(result.metadata.pressureRelativeResidual)
        : null,
      massConservation: this.lastMassConservation,
      fallback: false,
      distributedStats: { ...this.distributedStats },
    };
  }

  async computeDiagnostics() {
    if (!this.device) {
      throw new Error("Solver has not been initialized.");
    }

    await this.#ensureLocalPressureWorkspace();
    this.#writeParams();
    const encoder = this.device.createCommandEncoder({
      label: "FluidPeek CFD diagnostics",
    });
    this.#dispatch(encoder, "divergence", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.divergence),
      this.#entry(3, this.buffers.mask),
      this.#entry(4, this.buffers.sdf),
    ]);
    const resultStride = 4 * Float32Array.BYTES_PER_ELEMENT;
    const readByteLength = resultStride * 4;
    const readBuffer = makeReadBuffer(this.device, "FluidPeek CFD diagnostics readback", readByteLength);
    const divergenceBuffer = this.#encodeDotReduction(
      encoder,
      this.buffers.divergence,
      this.buffers.divergence,
    );
    encoder.copyBufferToBuffer(divergenceBuffer, 0, readBuffer, 0, resultStride);
    const residualBuffer = this.#encodeDotReduction(
      encoder,
      this.buffers.pressureResidual,
      this.buffers.pressureResidual,
    );
    encoder.copyBufferToBuffer(residualBuffer, 0, readBuffer, resultStride, resultStride);
    const speedBuffer = this.#encodeSpeedReduction(encoder);
    encoder.copyBufferToBuffer(speedBuffer, 0, readBuffer, resultStride * 2, resultStride);
    const massFluxBuffer = this.#encodeMassFluxReduction(encoder);
    encoder.copyBufferToBuffer(massFluxBuffer, 0, readBuffer, resultStride * 3, resultStride);
    this.device.queue.submit([encoder.finish()]);
    await readBuffer.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(readBuffer.getMappedRange().slice(0));
    readBuffer.unmap();
    readBuffer.destroy();
    this.readbackStats.reductionCalls += 1;
    this.readbackStats.reductionBytes += readByteLength;

    const divergenceStats = { dot: values[0], a2: values[1], b2: values[2], count: values[3] };
    const residualStats = { dot: values[4], a2: values[5], b2: values[6], count: values[7] };
    const speedStats = { sumSpeed2: values[8], maxSpeed2: values[9], count: values[10] };
    const massFluxStats = {
      volumeIn: values[12],
      volumeOut: values[13],
      netOutwardVolumeFlux: values[14],
      boundaryOpenArea: values[15],
    };

    const fluidCells = Math.max(divergenceStats.count || residualStats.count || speedStats.count || 1, 1);
    const maxSpeed = Math.sqrt(Math.max(speedStats.maxSpeed2, 0));
    const distributedResidual = this.lastPressureSolve?.protocol === "full-cfd-step-v1" &&
      Number.isFinite(Number(this.lastPressureSolve?.residualL2))
      ? Number(this.lastPressureSolve.residualL2)
      : null;
    const pressureResidualL2 = distributedResidual ??
      Math.sqrt(Math.max(residualStats.dot / fluidCells, 0));
    const pressureRelativeResidual = Number.isFinite(Number(this.lastPressureSolve?.relativeResidual))
      ? Number(this.lastPressureSolve.relativeResidual)
      : Number.isFinite(Number(this.lastPressureSolve?.initialResidualL2))
        ? pressureResidualL2 / Math.max(Number(this.lastPressureSolve.initialResidualL2), 1e-20)
        : null;
    const velocityScale = Math.max(
      Math.abs(Number(this.options.inletSpeed) || 0),
      maxSpeed,
      1e-6,
    );
    const pressureNormalizedResidual = Number.isFinite(pressureRelativeResidual)
      ? pressureRelativeResidual
      : pressureResidualL2 * this.options.dx * this.options.dx / (velocityScale * velocityScale);
    const divergenceNormalizedL2 = Math.sqrt(Math.max(divergenceStats.dot / fluidCells, 0))
      * this.options.dx / velocityScale;
    const density = Math.max(Number(this.options.density) || 1, 1e-12);
    const hasPhysicalBoundaryFlux = !(Number(this.options.fixedHaloCells) > 0) &&
      massFluxStats.boundaryOpenArea > 0;
    const massIn = hasPhysicalBoundaryFlux ? Math.max(0, massFluxStats.volumeIn) * density : null;
    const massOut = hasPhysicalBoundaryFlux ? Math.max(0, massFluxStats.volumeOut) * density : null;
    const relativeMassImbalance = hasPhysicalBoundaryFlux
      ? Math.abs(massOut - massIn) / Math.max(massIn, massOut, 1e-12)
      : null;
    const diagnostics = {
      step: this.stepCount,
      dt: this.options.dt,
      cfl: maxSpeed * this.options.dt / Math.max(this.options.dx, 1e-6),
      explicitTimeStep: this.lastTimeStep ? { ...this.lastTimeStep } : null,
      maxSpeed,
      meanSpeed: Math.sqrt(Math.max(speedStats.sumSpeed2 / Math.max(speedStats.count, 1), 0)),
      fluidCells,
      divergenceL2: Math.sqrt(Math.max(divergenceStats.dot / fluidCells, 0)),
      pressureResidualL2,
      pressureRelativeResidual,
      pressureNormalizedResidual,
      divergenceNormalizedL2,
      massIn,
      massOut,
      relativeMassImbalance,
      turbulenceModel: normalizedTurbulenceModel(this.options),
      netBoundaryMassFlux: hasPhysicalBoundaryFlux
        ? massFluxStats.netOutwardVolumeFlux * density
        : null,
      boundaryOpenArea: hasPhysicalBoundaryFlux ? massFluxStats.boundaryOpenArea : null,
      pressureSolve: this.lastPressureSolve,
      massConservation: this.lastMassConservation,
    };
    this.lastDiagnostics = diagnostics;
    return diagnostics;
  }

  async readFields({ velocity = true, pressure = true, turbulence = false, mask = false, sdf = true } = {}) {
    if (!this.device) {
      throw new Error("Solver has not been initialized.");
    }

    const reads=await globalThis.FluidPeekGpuResources.allocationScope(this.device,device=>({
      velocity:velocity?makeReadBuffer(device,'velocity readback',this.byteSizes.velocity):null,
      pressure:pressure?makeReadBuffer(device,'pressure readback',this.byteSizes.scalar):null,
      mask:mask?makeReadBuffer(device,'mask readback',this.byteSizes.scalar):null,
      turbulence:turbulence?makeReadBuffer(device,'turbulence readback',this.byteSizes.velocity):null,
    }));
    try {
    const encoder = this.device.createCommandEncoder({
      label: "FluidPeek read fields",
    });
    let copiedBytes = 0;
    const velocityRead = reads.velocity;
    if (velocityRead) {
      encoder.copyBufferToBuffer(
        this.buffers.velocityA,
        0,
        velocityRead,
        0,
        this.byteSizes.velocity,
      );
      copiedBytes += this.byteSizes.velocity;
    }

    let pressureRead = null;
    if (pressure) {
      pressureRead = reads.pressure;
      encoder.copyBufferToBuffer(
        this.buffers.pressureA,
        0,
        pressureRead,
        0,
        this.byteSizes.scalar,
      );
      copiedBytes += this.byteSizes.scalar;
    }

    let maskRead = null;
    if (mask) {
      maskRead = reads.mask;
      encoder.copyBufferToBuffer(
        this.buffers.mask,
        0,
        maskRead,
        0,
        this.byteSizes.scalar,
      );
      copiedBytes += this.byteSizes.scalar;
    }

    let turbulenceRead = null;
    if (turbulence) {
      turbulenceRead = reads.turbulence;
      encoder.copyBufferToBuffer(
        this.buffers.turbulenceA,
        0,
        turbulenceRead,
        0,
        this.byteSizes.velocity,
      );
      copiedBytes += this.byteSizes.velocity;
    }

    this.device.queue.submit([encoder.finish()]);

    const mappings = [];
    if (velocityRead) mappings.push(velocityRead.mapAsync(GPUMapMode.READ));
    if (pressureRead) mappings.push(pressureRead.mapAsync(GPUMapMode.READ));
    if (maskRead) mappings.push(maskRead.mapAsync(GPUMapMode.READ));
    if (turbulenceRead) mappings.push(turbulenceRead.mapAsync(GPUMapMode.READ));
    await Promise.all(mappings);

    let velocityArray = null;
    if (velocityRead) {
      velocityArray = new Float32Array(velocityRead.getMappedRange().slice(0));
      velocityRead.unmap();
      velocityRead.destroy();
    }

    let pressureArray = null;
    if (pressureRead) {
      pressureArray = new Float32Array(pressureRead.getMappedRange().slice(0));
      pressureRead.unmap();
      pressureRead.destroy();
    }

    let maskArray = this.currentMask || null;
    if (maskRead) {
      maskArray = new Float32Array(maskRead.getMappedRange().slice(0));
      maskRead.unmap();
      maskRead.destroy();
    }

    let turbulenceArray = null;
    if (turbulenceRead) {
      turbulenceArray = new Float32Array(turbulenceRead.getMappedRange().slice(0));
      turbulenceRead.unmap();
      turbulenceRead.destroy();
    }

    this.readbackStats.fieldCalls += 1;
    this.readbackStats.fieldBytes += copiedBytes;
    return {
      grid: { ...this.grid },
      domain: {
        origin: { ...this.domain.origin },
        center: { ...this.domain.center },
        size: { ...this.domain.size },
        cellSize: this.domain.cellSize,
        unit: this.domain.unit,
      },
      velocity: velocityArray,
      pressure: pressureArray,
      turbulence: turbulenceArray,
      turbulenceModel: normalizedTurbulenceModel(this.options),
      mask: maskArray,
      boundaryConditions: {
        ground: {
          enabled: groundFaceCode(this.options.groundEnabled, this.options.groundDirection, this.options.flow) > 0,
          direction: this.options.groundDirection,
          velocity: [0, 0, 0],
          location: "domain-face",
          physicalFaceNoSlip: this.options.synchronizedCompositeAmr === true && this.options.groundFaceNoSlip === true,
        },
      },
      sdf: sdf ? this.currentSdf : null,
      step: this.stepCount,
      time: this.timeSeconds,
      readback: {
        bytes: copiedBytes,
        maskSource: maskRead ? "gpu" : (maskArray ? "cpu-cache" : "none"),
      },
    };
    } finally {
      for(const buffer of Object.values(reads))if(buffer){if(buffer.mapState==='mapped')buffer.unmap();buffer.destroy();}
    }
  }

  #encodePredictorTransport(encoder, { skipAdvection = false } = {}) {
    if (!skipAdvection) this.#dispatchAdvection(encoder);
    this.#dispatchTurbulence(encoder);

    const diffusionIterations = validateDiffusionIterations(this.options);
    for (let i = 0; i < diffusionIterations; i += 1) {
      this.#dispatch(encoder, "diffuse", [
        this.#entry(0, this.buffers.params),
        this.#entry(1, this.buffers.velocityA),
        this.#entry(2, this.buffers.velocityB),
        this.#entry(3, this.buffers.mask),
        this.#entry(4, this.buffers.turbulenceParams),
        this.#entry(5, this.buffers.turbulenceA),
      ]);
      this.#swap("velocityA", "velocityB");
    }

    this.#dispatchIbm(encoder);
    this.#dispatch(encoder, "boundary", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.mask),
      this.#entry(3, this.buffers.turbulenceParams),
    ]);
  }

  #advanceOneStepPcg() {
    this.#applyAutoTimeStep();
    this.#writeParams();
    const encoder = this.device.createCommandEncoder({
      label: "FluidPeek CFD PCG step",
    });
    this.#encodePredictorTransport(encoder);

    this.#dispatch(encoder, "divergence", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.divergence),
      this.#entry(3, this.buffers.mask),
      this.#entry(4, this.buffers.sdf),
    ]);
    this.#encodePressurePcg(encoder);
    this.#dispatch(encoder, "poissonResidual", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.pressureA),
      this.#entry(2, this.buffers.divergence),
      this.#entry(3, this.buffers.pressureResidual),
      this.#entry(4, this.buffers.mask),
      this.#entry(5, this.buffers.sdf),
    ]);

    this.#dispatch(encoder, "project", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.pressureA),
      this.#entry(2, this.buffers.velocityA),
      this.#entry(3, this.buffers.velocityB),
      this.#entry(4, this.buffers.mask),
      this.#entry(5, this.buffers.sdf),
    ]);
    this.#swap("velocityA", "velocityB");

    this.#dispatchIbm(encoder);

    this.#dispatch(encoder, "boundary", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.mask),
      this.#entry(3, this.buffers.turbulenceParams),
    ]);

    this.#encodeMassConservationCleanup(encoder);

    this.device.queue.submit([encoder.finish()]);
    this.stepCount += 1;
    this.timeSeconds += Number(this.options.dt) || 0;
    this.lastSubmittedAt = performance.now();
  }

  async #advanceOneStepDistributed() {
    this.#applyAutoTimeStep();
    this.#writeParams();
    let encoder = this.device.createCommandEncoder({
      label: "FluidPeek distributed CFD step pre-pressure",
    });

    this.#dispatchAdvection(encoder);
    this.#dispatchTurbulence(encoder);
    const diffusionIterations = validateDiffusionIterations(this.options);
    for (let i = 0; i < diffusionIterations; i += 1) {
      this.#dispatch(encoder, "diffuse", [
        this.#entry(0, this.buffers.params),
        this.#entry(1, this.buffers.velocityA),
        this.#entry(2, this.buffers.velocityB),
        this.#entry(3, this.buffers.mask),
        this.#entry(4, this.buffers.turbulenceParams),
        this.#entry(5, this.buffers.turbulenceA),
      ]);
      this.#swap("velocityA", "velocityB");
    }
    this.#dispatchIbm(encoder);
    this.#dispatch(encoder, "boundary", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.mask),
      this.#entry(3, this.buffers.turbulenceParams),
    ]);
    this.#dispatch(encoder, "divergence", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.divergence),
      this.#entry(3, this.buffers.mask),
      this.#entry(4, this.buffers.sdf),
    ]);
    this.device.queue.submit([encoder.finish()]);

    const distributedInterval = Math.max(1, Math.floor(Number(this.options.distributedIntervalSteps) || 10));
    const distributedAttempted = !!this.distributedPressureSolver && this.stepCount % distributedInterval === 0;
    let usedDistributed = false;
    if (distributedAttempted) {
      try {
        const pressureSystem = await this.#readPressureSystem();
        const result = await this.distributedPressureSolver({
          ...pressureSystem,
          grid: { ...this.grid },
          dx: this.options.dx,
          dt: this.options.dt,
          flowAxis: flowAxisIndex(this.options.flow),
          flowPositive: flowSignPositive(this.options.flow),
          step: this.stepCount,
          time: this.timeSeconds,
        });
        if (!(result?.pressure instanceof Float32Array) || result.pressure.length !== this.cellCount) {
          throw new Error("Distributed pressure solver returned an invalid field.");
        }
        this.device.queue.writeBuffer(this.buffers.pressureA, 0, result.pressure);
        this.device.queue.writeBuffer(this.buffers.pressureB, 0, result.pressure);
        this.lastPressureSolve = {
          solver: "distributed-overlapping-jacobi",
          converged: false,
          iterations: Number(result.metadata?.iterations) || 0,
          residualL2: Number.isFinite(result.metadata?.residualL2)
            ? result.metadata.residualL2
            : null,
          ...result.metadata,
          fallback: false,
        };
        this.distributedStats.remoteSteps += 1;
        this.distributedStats.acceptedBlocks += Number(result.metadata?.acceptedBlocks) || 0;
        this.distributedStats.spentPoints += Number(result.metadata?.spentPoints) || 0;
        this.lastPressureSolve.distributedStats = { ...this.distributedStats };
        usedDistributed = true;
      } catch (error) {
        console.warn("Distributed pressure solve failed; using local PCG for this step.", error);
      }
    }
    if (!usedDistributed) {
      this.#submitPressurePcg();
      if (distributedAttempted) this.distributedStats.localFallbackSteps += 1;
      else this.distributedStats.localScheduledSteps += 1;
      this.lastPressureSolve = {
        ...this.lastPressureSolve,
        fallback: distributedAttempted,
        scheduledLocal: !distributedAttempted,
        requestedSolver: "distributed-overlapping-jacobi",
        distributedInterval,
        distributedStats: { ...this.distributedStats },
      };
    }

    this.#writeParams();
    encoder = this.device.createCommandEncoder({
      label: "FluidPeek distributed CFD step projection",
    });
    this.#dispatch(encoder, "poissonResidual", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.pressureA),
      this.#entry(2, this.buffers.divergence),
      this.#entry(3, this.buffers.pressureResidual),
      this.#entry(4, this.buffers.mask),
      this.#entry(5, this.buffers.sdf),
    ]);
    this.#dispatch(encoder, "project", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.pressureA),
      this.#entry(2, this.buffers.velocityA),
      this.#entry(3, this.buffers.velocityB),
      this.#entry(4, this.buffers.mask),
      this.#entry(5, this.buffers.sdf),
    ]);
    this.#swap("velocityA", "velocityB");
    this.#dispatchIbm(encoder);
    this.#dispatch(encoder, "boundary", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.mask),
      this.#entry(3, this.buffers.turbulenceParams),
    ]);
    this.#encodeMassConservationCleanup(encoder);
    this.device.queue.submit([encoder.finish()]);
    this.stepCount += 1;
    this.timeSeconds += Number(this.options.dt) || 0;
    this.lastSubmittedAt = performance.now();
  }

  async #readPressureSystem() {
    await this.device.queue.onSubmittedWorkDone();
    const byteLength = this.byteSizes.scalar;
    const pressureRead = makeReadBuffer(this.device, "distributed pressure readback", byteLength);
    const divergenceRead = makeReadBuffer(this.device, "distributed divergence readback", byteLength);
    const encoder = this.device.createCommandEncoder({ label: "distributed pressure system readback" });
    encoder.copyBufferToBuffer(this.buffers.pressureA, 0, pressureRead, 0, byteLength);
    encoder.copyBufferToBuffer(this.buffers.divergence, 0, divergenceRead, 0, byteLength);
    this.device.queue.submit([encoder.finish()]);
    await Promise.all([
      pressureRead.mapAsync(GPUMapMode.READ),
      divergenceRead.mapAsync(GPUMapMode.READ),
    ]);
    const pressure = new Float32Array(pressureRead.getMappedRange().slice(0));
    const divergence = new Float32Array(divergenceRead.getMappedRange().slice(0));
    pressureRead.unmap();
    divergenceRead.unmap();
    pressureRead.destroy();
    divergenceRead.destroy();
    return {
      pressure,
      divergence,
      mask: this.currentMask || new Float32Array(this.cellCount).fill(1),
      sdf: this.currentSdf || new Float32Array(this.cellCount).fill(this.domain.cellSize * 4),
    };
  }

  #submitPressurePcg() {
    const encoder = this.device.createCommandEncoder({
      label: "GPU-resident PCG pressure solve",
    });
    this.#encodePressurePcg(encoder);
    this.device.queue.submit([encoder.finish()]);
  }

  #encodePressurePcg(encoder, {
    pressureBuffer = this.buffers.pressureA,
    stateBuffer = this.buffers.pcgState,
    maxIterationsOverride = null,
    absToleranceOverride = null,
    relToleranceOverride = null,
    reliableUpdateIntervalOverride = null,
    initPipeline = "pcgInit",
    laplacianPipeline = "applyLaplacian",
    updateResidualPipeline = "pcgUpdateResidual",
    record = true,
  } = {}) {
    if (!this.pipelines.has(initPipeline)) {
      throw new Error("PCG pressure shader pipeline is not available.");
    }

    const baseMaxIterations = Math.max(1, this.options.pressureIterations | 0);
    const absTolerance = Math.max(
      Number(absToleranceOverride ?? this.options.pressureTolerance) || DEFAULT_SOLVER_OPTIONS.pressureTolerance,
      1e-12,
    );
    const relTolerance = Math.max(
      Number(relToleranceOverride ?? this.options.pressureRelativeTolerance) ||
        DEFAULT_SOLVER_OPTIONS.pressureRelativeTolerance,
      0,
    );

    const extension = clampNumber(
      Number(this.options.pressureMaxIterationMultiplier) || DEFAULT_SOLVER_OPTIONS.pressureMaxIterationMultiplier,
      1,
      2,
    );
    const maxIterations = Number.isFinite(Number(maxIterationsOverride))
      ? Math.max(1, Math.min(128, Math.floor(Number(maxIterationsOverride))))
      : Math.min(128, Math.ceil(baseMaxIterations * extension));
    const reliableUpdateInterval = Math.max(
      0,
      Math.floor(Number(reliableUpdateIntervalOverride ?? this.options.pressureReliableUpdateInterval) || 0),
    );

    this.#writeParams();
    this.#writePcgState({
      maxIterations,
      absTolerance,
      relTolerance,
      target: stateBuffer,
    });
    this.#dispatch(encoder, initPipeline, [
      this.#entry(0, this.buffers.params),
      this.#entry(1, pressureBuffer),
      this.#entry(2, this.buffers.pressureResidual),
      this.#entry(3, this.buffers.pcgZ),
      this.#entry(4, this.buffers.pcgDirection),
      this.#entry(5, this.buffers.divergence),
      this.#entry(6, this.buffers.mask),
      this.#entry(7, this.buffers.sdf),
      this.#entry(8, stateBuffer),
    ]);
    let reduction = this.#encodePcgDot(
      encoder,
      this.buffers.pressureResidual,
      this.buffers.pcgZ,
      stateBuffer,
    );
    this.#dispatch1D(encoder, "pcgPrepare", [
      this.#entry(0, reduction),
      this.#entry(1, stateBuffer),
    ], 1);

    let reliableUpdates = 0;
    for (let iteration = 0; iteration < maxIterations; iteration += 1) {
      this.#dispatch(encoder, laplacianPipeline, [
        this.#entry(0, this.buffers.params),
        this.#entry(1, this.buffers.pcgDirection),
        this.#entry(2, this.buffers.pcgAp),
        this.#entry(3, this.buffers.mask),
        this.#entry(4, this.buffers.sdf),
        this.#entry(5, stateBuffer),
      ]);
      reduction = this.#encodePcgDot(
        encoder,
        this.buffers.pcgDirection,
        this.buffers.pcgAp,
        stateBuffer,
      );
      this.#dispatch1D(encoder, "pcgComputeAlpha", [
        this.#entry(0, reduction),
        this.#entry(1, stateBuffer),
      ], 1);

      this.#dispatch(encoder, updateResidualPipeline, [
        this.#entry(0, this.buffers.params),
        this.#entry(1, pressureBuffer),
        this.#entry(2, this.buffers.pressureResidual),
        this.#entry(3, this.buffers.pcgZ),
        this.#entry(4, this.buffers.pcgDirection),
        this.#entry(5, this.buffers.pcgAp),
        this.#entry(6, this.buffers.mask),
        this.#entry(7, this.buffers.sdf),
        this.#entry(8, stateBuffer),
      ]);
      reduction = this.#encodePcgDot(
        encoder,
        this.buffers.pressureResidual,
        this.buffers.pcgZ,
        stateBuffer,
      );
      this.#dispatch1D(encoder, "pcgComputeBeta", [
        this.#entry(0, reduction),
        this.#entry(1, stateBuffer),
      ], 1);

      if (reliableUpdateInterval > 0 && (iteration + 1) % reliableUpdateInterval === 0) {
        this.#dispatch(encoder, initPipeline, [
          this.#entry(0, this.buffers.params),
          this.#entry(1, pressureBuffer),
          this.#entry(2, this.buffers.pressureResidual),
          this.#entry(3, this.buffers.pcgZ),
          this.#entry(4, this.buffers.pcgDirection),
          this.#entry(5, this.buffers.divergence),
          this.#entry(6, this.buffers.mask),
          this.#entry(7, this.buffers.sdf),
          this.#entry(8, stateBuffer),
        ]);
        reduction = this.#encodePcgDot(
          encoder,
          this.buffers.pressureResidual,
          this.buffers.pcgZ,
          stateBuffer,
        );
        this.#dispatch1D(encoder, "pcgPrepare", [
          this.#entry(0, reduction),
          this.#entry(1, stateBuffer),
        ], 1);
        reliableUpdates += 1;
        continue;
      }

      this.#dispatch(encoder, "pcgUpdateDirection", [
        this.#entry(0, this.buffers.params),
        this.#entry(1, this.buffers.pcgZ),
        this.#entry(2, this.buffers.pcgDirection),
        this.#entry(3, this.buffers.mask),
        this.#entry(4, stateBuffer),
      ]);
    }

    const solve = {
      solver: "pcg-jacobi-preconditioned",
      iterations: maxIterations,
      converged: null,
      residualL2: null,
      initialResidualL2: null,
      relativeResidual: null,
      reliableUpdates,
      iterationBudget: maxIterations,
      gpuResident: true,
      cpuReadbacks: 0,
    };
    if (record) this.lastPressureSolve = solve;
    return solve;
  }

  #encodeMassConservationCleanup(encoder, {
    force = false,
    iterations = null,
  } = {}) {
    const enabled = force || this.options.massConservationEnabled !== false;
    if (!enabled) {
      const skipped = {
        applied: false,
        gpuResident: true,
        reason: "disabled",
        cpuReadbacks: 0,
      };
      this.lastMassConservation = skipped;
      return skipped;
    }

    const iterationBudget = Math.max(
      2,
      Math.min(
        48,
        Math.floor(Number(iterations ?? this.options.massConservationIterations) || 12),
      ),
    );
    const absTolerance = Math.max(
      Number(this.options.massConservationAbsoluteTolerance) || 1e-6,
      1e-12,
    );
    const relTolerance = Math.max(
      Number(this.options.massConservationRelativeTolerance) || 1e-3,
      0,
    );

    this.#dispatch(encoder, "divergence", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.divergence),
      this.#entry(3, this.buffers.mask),
      this.#entry(4, this.buffers.sdf),
    ]);
    encoder.clearBuffer(this.buffers.pressureCorrection);
    const correctionSolve = this.#encodePressurePcg(encoder, {
      pressureBuffer: this.buffers.pressureCorrection,
      stateBuffer: this.buffers.massPcgState,
      maxIterationsOverride: iterationBudget,
      absToleranceOverride: absTolerance,
      relToleranceOverride: relTolerance,
      reliableUpdateIntervalOverride: 0,
      initPipeline: "massPcgInit",
      laplacianPipeline: "massApplyLaplacian",
      updateResidualPipeline: "massPcgUpdateResidual",
      record: false,
    });
    this.#dispatch(encoder, "project", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.pressureCorrection),
      this.#entry(2, this.buffers.velocityA),
      this.#entry(3, this.buffers.velocityB),
      this.#entry(4, this.buffers.mask),
      this.#entry(5, this.buffers.sdf),
    ]);
    this.#swap("velocityA", "velocityB");
    this.#dispatch(encoder, "addPressureCorrection", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.pressureA),
      this.#entry(2, this.buffers.pressureCorrection),
      this.#entry(3, this.buffers.mask),
    ]);
    this.#dispatch(encoder, "boundary", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.mask),
      this.#entry(3, this.buffers.turbulenceParams),
    ]);
    this.#dispatch(encoder, "divergence", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.divergence),
      this.#entry(3, this.buffers.mask),
      this.#entry(4, this.buffers.sdf),
    ]);

    const result = {
      applied: true,
      method: "post-boundary-compatible-wide-stencil-pcg",
      gpuResident: true,
      iterations: correctionSolve.iterations,
      absoluteTolerance: absTolerance,
      relativeTolerance: relTolerance,
      persistentBytesPerCell: Float32Array.BYTES_PER_ELEMENT,
      cpuReadbacks: 0,
    };
    this.lastMassConservation = result;
    if (this.lastPressureSolve) {
      this.lastPressureSolve = {
        ...this.lastPressureSolve,
        massConservation: result,
      };
    }
    return result;
  }

  async #loadPipelines() {
    const entries = [];
    // Bound driver/compiler transient memory; block initializers share this job.
    for (const [name, file] of Object.entries(SHADER_FILES)) {
      const response = await fetch(new URL(file, this.shaderBaseUrl), {
        cache: "no-store",
      });
      if (!response.ok) {
        throw new Error(`Failed to load shader ${file}: ${response.status}`);
      }
      const code = await response.text();
      const module = this.device.createShaderModule({
        label: `${name} module`,
        code,
      });
      if (typeof module.getCompilationInfo === "function") {
        const compilationInfo = await module.getCompilationInfo();
        const diagnostics = compilationInfo.messages.map((message) => {
          const location = message.lineNum
            ? `${file}:${message.lineNum}:${message.linePos || 1}`
            : file;
          return `${location} [${message.type}] ${message.message}`;
        });
        const errors = compilationInfo.messages.filter(
          (message) => message.type === "error",
        );
        if (errors.length > 0) {
          throw new Error(`WGSL compilation failed:\n${diagnostics.join("\n")}`);
        }
        if (diagnostics.length > 0) {
          console.warn(`WGSL diagnostics for ${file}:\n${diagnostics.join("\n")}`);
        }
      }
      const pipeline = await this.device.createComputePipelineAsync({
        label: `${name} pipeline`,
        layout: "auto",
        compute: { module, entryPoint: "main" },
      });
      entries.push([name, pipeline]);
    }

    this.pipelines = new Map(entries);
  }

  #allocateBuffers(device = this.device) {
    const { scalar, velocity } = this.byteSizes;
    this.buffers = {
      params: device.createBuffer({
        label: "simulation params",
        size: PARAM_BUFFER_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
      turbulenceParams: device.createBuffer({
        label: "turbulence model params",
        size: TURBULENCE_PARAM_BUFFER_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
      amrTransferParams: device.createBuffer({
        label: "AMR GPU transfer params",
        size: AMR_TRANSFER_PARAM_BUFFER_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
      velocityA: makeStorageBuffer(device, "velocity A", velocity),
      velocityB: makeStorageBuffer(device, "velocity B", velocity),
      advectionScratch: makeStorageBuffer(device, "BFECC reverse velocity", velocity),
      turbulenceA: makeStorageBuffer(device, "SST turbulence A", velocity),
      turbulenceB: makeStorageBuffer(device, "SST turbulence B", velocity),
      pressureA: makeStorageBuffer(device, "pressure A", scalar),
      pressureB: makeStorageBuffer(device, "pressure B", scalar),
      mask: makeStorageBuffer(device, "IBM solid mask", scalar),
      sdf: makeStorageBuffer(device, "IBM signed distance field", scalar),
      ...(this.options.synchronizedCompositeAmr === true ? {} : this.#createLocalPressureWorkspace(device)),
    };
  }

  #createLocalPressureWorkspace(device) {
    const scalar = this.byteSizes.scalar;
    const reduction = this.reductionGroupCount * 4 * Float32Array.BYTES_PER_ELEMENT;
    return {
      paramsAlt: device.createBuffer({label:'simulation params alternate',size:PARAM_BUFFER_BYTES,usage:GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST}),
      pressureCorrection: makeStorageBuffer(device, 'mass conservation pressure correction', scalar),
      divergence: makeStorageBuffer(device, 'divergence', scalar),
      pressureResidual: makeStorageBuffer(device, 'pressure residual', scalar),
      pcgZ: makeStorageBuffer(device, 'PCG preconditioned residual', scalar),
      pcgDirection: makeStorageBuffer(device, 'PCG search direction', scalar),
      pcgAp: makeStorageBuffer(device, 'PCG Laplacian direction', scalar),
      pcgState: makeStorageBuffer(device, 'GPU-resident PCG state', PCG_STATE_BUFFER_BYTES),
      massPcgState: makeStorageBuffer(device, 'GPU-resident conservation PCG state', PCG_STATE_BUFFER_BYTES),
      reduction: makeStorageBuffer(device, 'reduction partial sums', reduction),
      reductionScratch: makeStorageBuffer(device, 'reduction collapse scratch', reduction),
    };
  }

  async #ensureLocalPressureWorkspace() {
    if (this.buffers.divergence) return;
    // Composite predictors do not use these buffers; standalone projection or
    // diagnostics can still request the identical FP32 workspace on demand.
    const workspace = await globalThis.FluidPeekGpuResources.allocationScope(this.device, device => this.#createLocalPressureWorkspace(device));
    Object.assign(this.buffers, workspace);
  }

  get reductionGroupCount() {
    return Math.max(1, ceilDiv(this.cellCount, REDUCTION_WORKGROUP_SIZE));
  }

  #writeParams({
    target = this.buffers.params,
    pressureParity = 0,
    pcgAlpha = null,
    pcgBeta = null,
  } = {}) {
    const arrayBuffer = new ArrayBuffer(PARAM_BUFFER_BYTES);
    const uints = new Uint32Array(arrayBuffer);
    const floats = new Float32Array(arrayBuffer);
    const inflow = flowToVector(this.options.flow, this.options.inletSpeed);
    const bodyVelocity = Array.isArray(this.options.bodyVelocity)
      ? this.options.bodyVelocity
      : [0, 0, 0];

    uints[0] = this.grid.x;
    uints[1] = this.grid.y;
    uints[2] = this.grid.z;
    uints[3] = this.cellCount;

    floats[4] = this.options.dt;
    floats[5] = this.options.dx;
    floats[6] = this.options.viscosity;
    floats[7] = this.options.ibmRelaxation;

    floats[8] = inflow[0];
    floats[9] = inflow[1];
    floats[10] = inflow[2];
    floats[11] = groundFaceCode(
      this.options.groundEnabled,
      this.options.groundDirection,
      this.options.flow,
    );

    floats[12] = pcgAlpha ?? finiteOr(bodyVelocity[0], 0);
    floats[13] = pcgBeta ?? finiteOr(bodyVelocity[1], 0);
    floats[14] = finiteOr(bodyVelocity[2], 0);
    floats[15] = Number.isFinite(this.options.pressureOmega)
      ? this.options.pressureOmega
      : DEFAULT_SOLVER_OPTIONS.pressureOmega;

    uints[16] = flowAxisIndex(this.options.flow);
    uints[17] = flowSignPositive(this.options.flow);
    uints[18] = pressureParity
      ? 1
      : Math.max(0, Math.min(31, Math.floor(Number(this.options.fixedHaloCells) || 0)));
    uints[19] = this.options.wallModel === "equilibrium" ? 1 : 0;

    this.device.queue.writeBuffer(target, 0, arrayBuffer);
    if (this.buffers.turbulenceParams) {
      const turbulenceBuffer = new ArrayBuffer(TURBULENCE_PARAM_BUFFER_BYTES);
      const turbulenceUints = new Uint32Array(turbulenceBuffer);
      const turbulenceFloats = new Float32Array(turbulenceBuffer);
      const model = normalizedTurbulenceModel(this.options);
      turbulenceUints[0] = turbulenceModelCode(this.options);
      turbulenceUints[1] = this.options.analysisMode === "unsteady" ? 1 : 0;
      // Opt-in until the separate long-time centre/face velocity defect is qualified.
      turbulenceUints[2] = this.options.synchronizedCompositeAmr && this.options.groundFaceNoSlip === true
        ? groundFaceCode(this.options.groundEnabled, this.options.groundDirection, this.options.flow)
        : 0;
      turbulenceUints[3] = physicalSlipFaceMask(this.grid,this.domain,{...this.options,groundFace:groundFaceCode(this.options.groundEnabled,this.options.groundDirection,this.options.flow)});
      turbulenceFloats[4] = clampNumber(Number(this.options.smagorinskyConstant) || 0.17, 0.01, 0.4);
      turbulenceFloats[5] = clampNumber(Number(this.options.waleConstant) || 0.325, 0.01, 0.8);
      turbulenceFloats[6] = model.startsWith("sst-")
        ? clampNumber(Number(this.options.sstMaxViscosityRatio) || 1000, 1, 10000)
        : clampNumber(Number(this.options.lesMaxViscosityRatio) || 100, 1, 1000);
      turbulenceFloats[7] = clampNumber(Number(this.options.turbulenceIntensity) || 0.05, 1e-4, 0.5);
      turbulenceFloats[8] = Math.max(
        Number(this.options.turbulenceLengthScale) ||
          (Number(this.options.characteristicLength) || this.options.dx) * 0.07,
        Number(this.options.dx) || 1e-6,
      );
      turbulenceFloats[9] = clampNumber(Number(this.options.sstBetaStar) || 0.09, 1e-4, 1);
      turbulenceFloats[10] = clampNumber(Number(this.options.sstA1) || 0.31, 0.01, 1);
      turbulenceFloats[11] = groundDistanceOffsetCells(this.grid, this.domain, this.options);
      this.device.queue.writeBuffer(this.buffers.turbulenceParams, 0, turbulenceBuffer);
    }
  }

  #dispatchIbm(encoder) {
    this.#dispatch(encoder, "ibm", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.velocityB),
      this.#entry(3, this.buffers.mask),
      this.#entry(4, this.buffers.sdf),
    ]);
    this.#swap("velocityA", "velocityB");
  }

  #dispatchAdvection(encoder) {
    this.#dispatch(encoder, "advect", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.velocityB),
      this.#entry(3, this.buffers.mask),
      this.#entry(4, this.buffers.turbulenceParams),
    ]);
    const useBfecc = this.options.advectionScheme !== "semiLagrangian" &&
      this.pipelines.has("advectReverse") && this.pipelines.has("advectCorrect");
    if (!useBfecc) {
      this.#swap("velocityA", "velocityB");
      return;
    }
    this.#dispatch(encoder, "advectReverse", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityB),
      this.#entry(2, this.buffers.advectionScratch),
      this.#entry(3, this.buffers.mask),
      this.#entry(4, this.buffers.turbulenceParams),
    ]);
    this.#dispatch(encoder, "advectCorrect", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.velocityB),
      this.#entry(3, this.buffers.advectionScratch),
      this.#entry(4, this.buffers.mask),
      this.#entry(5, this.buffers.turbulenceParams),
    ]);
    this.#swap("velocityA", "advectionScratch");
  }

  #dispatchTurbulence(encoder) {
    if (!this.#usesTransportedTurbulence() || !this.pipelines.has("sstTurbulence")) return;
    this.#dispatch(encoder, "sstTurbulence", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.turbulenceA),
      this.#entry(3, this.buffers.turbulenceB),
      this.#entry(4, this.buffers.mask),
      this.#entry(5, this.buffers.sdf),
      this.#entry(6, this.buffers.turbulenceParams),
    ]);
    this.#swap("turbulenceA", "turbulenceB");
  }

  #dispatch(encoder, pipelineName, entries) {
    this.#dispatchGrid(encoder, pipelineName, entries, this.grid);
  }

  #dispatchGrid(encoder, pipelineName, entries, grid) {
    const pipeline = this.pipelines.get(pipelineName);
    if (!pipeline) {
      throw new Error(`Pipeline not found: ${pipelineName}`);
    }
    const bindGroup = this.#getBindGroup(pipelineName, pipeline, entries);
    const pass = encoder.beginComputePass({ label: pipelineName });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(
      ceilDiv(grid.x, WORKGROUP.x),
      ceilDiv(grid.y, WORKGROUP.y),
      ceilDiv(grid.z, WORKGROUP.z),
    );
    pass.end();
  }

  #dispatch1D(encoder, pipelineName, entries, workgroups) {
    const pipeline = this.pipelines.get(pipelineName);
    if (!pipeline) {
      throw new Error(`Pipeline not found: ${pipelineName}`);
    }
    const bindGroup = this.#getBindGroup(pipelineName, pipeline, entries);
    const pass = encoder.beginComputePass({ label: pipelineName });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.max(1, workgroups | 0));
    pass.end();
  }

  #getBindGroup(pipelineName, pipeline, entries) {
    const pipelineId = this.#bindGroupResourceId(pipeline);
    const resourceKey = entries.map(({ binding, resource }) => {
      const target = resource?.buffer || resource;
      const resourceId = this.#bindGroupResourceId(target);
      const offset = resource?.offset ?? 0;
      const size = resource?.size ?? "all";
      return `${binding}:${resourceId}:${offset}:${size}`;
    }).join("|");
    const key = `${pipelineName}:${pipelineId}|${resourceKey}`;
    let bindGroup = this.bindGroupCache.get(key);
    if (!bindGroup) {
      bindGroup = this.device.createBindGroup({
        label: `${pipelineName} bind group`,
        layout: pipeline.getBindGroupLayout(0),
        entries,
      });
      this.bindGroupCache.set(key, bindGroup);
    }
    return bindGroup;
  }

  #bindGroupResourceId(resource) {
    if ((typeof resource !== "object" && typeof resource !== "function") || resource === null) {
      return String(resource);
    }
    let id = this.bindGroupResourceIds.get(resource);
    if (!id) {
      id = this.nextBindGroupResourceId;
      this.nextBindGroupResourceId += 1;
      this.bindGroupResourceIds.set(resource, id);
    }
    return id;
  }

  #writePcgState({
    maxIterations,
    absTolerance,
    relTolerance,
    target = this.buffers.pcgState,
  }) {
    const arrayBuffer = new ArrayBuffer(PCG_STATE_BUFFER_BYTES);
    const floats = new Float32Array(arrayBuffer);
    const uints = new Uint32Array(arrayBuffer);
    floats[4] = 0;
    floats[5] = 0;
    floats[6] = Math.max(Number(absTolerance) || 0, 1e-12);
    floats[7] = Math.max(Number(relTolerance) || 0, 0);
    uints[8] = 0;
    uints[9] = Math.max(1, Math.floor(maxIterations || 1));
    uints[10] = 0;
    uints[11] = 1;
    this.device.queue.writeBuffer(target, 0, arrayBuffer);
  }

  #encodePcgDot(encoder, fieldA, fieldB, state = this.buffers.pcgState) {
    this.#dispatch1D(encoder, "pcgDotProductReduce", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, fieldA),
      this.#entry(2, fieldB),
      this.#entry(3, this.buffers.mask),
      this.#entry(4, this.buffers.reduction),
      this.#entry(5, state),
    ], this.reductionGroupCount);
    return this.#collapseReduction(
      encoder,
      "sumPartialsReduce",
      this.reductionGroupCount,
    );
  }

  #encodeDotReduction(encoder, fieldA, fieldB) {
    this.#dispatch1D(encoder, "dotProductReduce", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, fieldA),
      this.#entry(2, fieldB),
      this.#entry(3, this.buffers.mask),
      this.#entry(4, this.buffers.reduction),
    ], this.reductionGroupCount);
    return this.#collapseReduction(
      encoder,
      "sumPartialsReduce",
      this.reductionGroupCount,
    );
  }

  #encodeSpeedReduction(encoder) {
    this.#dispatch1D(encoder, "speedReduce", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.mask),
      this.#entry(3, this.buffers.reduction),
    ], this.reductionGroupCount);
    return this.#collapseReduction(
      encoder,
      "speedPartialsReduce",
      this.reductionGroupCount,
    );
  }

  #encodeMassFluxReduction(encoder) {
    this.#dispatch1D(encoder, "massFluxReduce", [
      this.#entry(0, this.buffers.params),
      this.#entry(1, this.buffers.velocityA),
      this.#entry(2, this.buffers.mask),
      this.#entry(3, this.buffers.sdf),
      this.#entry(4, this.buffers.reduction),
    ], this.reductionGroupCount);
    return this.#collapseReduction(
      encoder,
      "sumPartialsReduce",
      this.reductionGroupCount,
    );
  }

  #collapseReduction(encoder, pipelineName, initialCount) {
    const byteLength = this.reductionGroupCount * 4 * Float32Array.BYTES_PER_ELEMENT;
    let input = this.buffers.reduction;
    let output = this.buffers.reductionScratch;
    let count = Math.max(1, initialCount | 0);
    while (count > 1) {
      const groups = ceilDiv(count, REDUCTION_WORKGROUP_SIZE);
      encoder.clearBuffer(output, 0, byteLength);
      this.#dispatch1D(encoder, pipelineName, [
        this.#entry(0, input),
        this.#entry(1, output),
      ], groups);
      [input, output] = [output, input];
      count = groups;
    }
    return input;
  }

  #assertCompatibleAmrSolver(other) {
    if (!this.device || !other?.device) {
      throw new Error("Both AMR solvers must be initialized before GPU field transfer.");
    }
    if (this.device !== other.device) {
      throw new Error("GPU-resident AMR transfer requires parent and child blocks on the same GPU device.");
    }
    const required = [
      "amrProlongateFlow",
      "amrProlongateTurbulence",
      "amrRestrictVelocity",
      "amrRestrictPressure",
      "amrRestrictTurbulence",
      "amrRefluxVelocity",
    ];
    const missing = required.filter((name) => !this.pipelines.has(name));
    if (missing.length) {
      throw new Error(`GPU-resident AMR pipelines are unavailable: ${missing.join(", ")}`);
    }
  }

  #writeAmrTransferParams(parentSolver, childSolver, { haloCells = 0, mode = 0 } = {}) {
    const arrayBuffer = new ArrayBuffer(AMR_TRANSFER_PARAM_BUFFER_BYTES);
    const uints = new Uint32Array(arrayBuffer);
    const floats = new Float32Array(arrayBuffer);
    uints[0] = parentSolver.grid.x;
    uints[1] = parentSolver.grid.y;
    uints[2] = parentSolver.grid.z;
    uints[3] = parentSolver.cellCount;
    uints[4] = childSolver.grid.x;
    uints[5] = childSolver.grid.y;
    uints[6] = childSolver.grid.z;
    uints[7] = childSolver.cellCount;
    floats[8] = finiteOr(parentSolver.domain?.origin?.x, 0);
    floats[9] = finiteOr(parentSolver.domain?.origin?.y, 0);
    floats[10] = finiteOr(parentSolver.domain?.origin?.z, 0);
    floats[11] = Math.max(finiteOr(parentSolver.domain?.cellSize, parentSolver.options?.dx), 1e-12);
    floats[12] = finiteOr(childSolver.domain?.origin?.x, 0);
    floats[13] = finiteOr(childSolver.domain?.origin?.y, 0);
    floats[14] = finiteOr(childSolver.domain?.origin?.z, 0);
    floats[15] = Math.max(finiteOr(childSolver.domain?.cellSize, childSolver.options?.dx), 1e-12);
    uints[16] = Math.max(0, Math.floor(Number(haloCells) || 0));
    uints[17] = Math.max(0, Math.floor(Number(mode) || 0));
    uints[18] = childSolver.options.synchronizedCompositeAmr && childSolver.options.groundFaceNoSlip === true
      ? groundFaceCode(childSolver.options.groundEnabled, childSolver.options.groundDirection, childSolver.options.flow)
      : 0;
    floats[19] = groundDistanceOffsetCells(parentSolver.grid, parentSolver.domain, {
      ...childSolver.options, groundDomain: childSolver.options.groundDomain || parentSolver.domain,
    });
    const parentSpan = amrParentSpanSlipBoundary(parentSolver.grid, parentSolver.domain, {
      ...parentSolver.options,
      groundDomain: childSolver.options.groundDomain || parentSolver.options.groundDomain || parentSolver.domain,
      groundFace: groundFaceCode(parentSolver.options.groundEnabled, parentSolver.options.groundDirection, parentSolver.options.flow),
    });
    uints[20] = parentSpan.halo;
    uints[21] = parentSpan.faces;
    this.device.queue.writeBuffer(this.buffers.amrTransferParams, 0, arrayBuffer);
  }

  #applyAutoTimeStep() {
    const decision=this.compositeTimeStepDecision;
    if(decision?.step===this.stepCount){
      if(this.options.dt>decision.maximumDt*(1+1e-7))throw new Error('AMR dt exceeds the pre-transport common decision.');
      this.lastTimeStep={...decision,dt:this.options.dt,automatic:false};return;
    }
    const evidence=this.autoTimeStepEvidence?.step===this.stepCount && this.autoTimeStepEvidence?.generation===(this.fieldGeneration||0)?this.autoTimeStepEvidence:{};
    if(this.options.autoTimeStep && !evidence.source)throw new Error('AUTO dt requires fresh local rates; use advanceAsync() or measureTimeStepRatesAsync().');
    this.lastTimeStep = resolveExplicitTimeStep(this.options, {
      maxSpeed: this.lastDiagnostics?.maxSpeed ?? 0,
      ...evidence,
    });
    this.lastTimeStep.step=this.stepCount;
    this.options.dt = this.lastTimeStep.dt;
  }

  async measureTimeStepRatesAsync(){
    if(!this.device)throw new Error('AUTO dt requires an initialized solver.');
    this.#writeParams();
    this.autoDtMonitor ||= new AutoTimeStepMonitor(this);
    const rates=await this.autoDtMonitor.measure();
    const previous=this.lastTimeStep?.step<this.stepCount?this.lastTimeStep.dt:this.autoTimeStepEvidence?.previousDt;
    this.autoTimeStepEvidence={...rates,step:this.stepCount,generation:this.fieldGeneration||0,
      ...(previous?{previousDt:previous}:{})};
    return this.autoTimeStepEvidence;
  }

  #usesAsyncPressureSolver() {
    return this.options.pressureSolver === "pcg" || this.options.pressureSolver === "distributedSchwarz";
  }

  #usesTransportedTurbulence() {
    return turbulenceModelCode(this.options) >= 3;
  }

  #entry(binding, buffer) {
    return { binding, resource: { buffer } };
  }

  #swap(a, b) {
    const tmp = this.buffers[a];
    this.buffers[a] = this.buffers[b];
    this.buffers[b] = tmp;
  }
}
