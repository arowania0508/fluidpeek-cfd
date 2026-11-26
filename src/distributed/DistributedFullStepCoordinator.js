import { extractPatchField } from "./BlockDecomposer.js";
import {assertExplicitTask, validateDiffusionIterations, EXPLICIT_DIFFUSION_SCHEME, AUTO_DT_POLICY} from '../ExplicitDiffusionPolicy.js';
import {
  compressDistributedBuffer,
  decompressDistributedBuffer,
} from "./PressureTaskCodec.js";
import {
  decodeFullStepResult,
  encodeFullStepTask,
  FULL_STEP_PROTOCOL,
} from "./FullStepTaskCodec.js?v=20261017-auto-sst1";

function sleep(milliseconds, signal = null) {
  if (signal?.aborted) return Promise.reject(cancellationError());
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(cancellationError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, milliseconds);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function cancellationError() {
  const error = new Error("Distributed WebGPU CFD was cancelled.");
  error.name = "AbortError";
  error.stage = "cancelled";
  error.state = "cancelled";
  return error;
}

function isCancellationError(error) {
  return error?.name === "AbortError" || error?.stage === "cancelled" || error?.state === "cancelled";
}

function boxSize(box) {
  return {
    x: box.max.x - box.min.x,
    y: box.max.y - box.min.y,
    z: box.max.z - box.min.z,
  };
}

function boxCellCount(box) {
  const size = boxSize(box);
  return size.x * size.y * size.z;
}

function allFinite(values) {
  for (let index = 0; index < values.length; index += 1) {
    if (!Number.isFinite(values[index])) return false;
  }
  return true;
}

function resolvedTurbulenceModel(system = {}) {
  const configured = String(system.turbulenceModel || "").toLowerCase();
  if (configured) return configured;
  const legacyLes = String(system.lesModel || "none").toLowerCase();
  if (legacyLes === "wale" || legacyLes === "smagorinsky") return legacyLes;
  return system.analysisMode === "unsteady" ? "sst-urans" : "sst-rans";
}

function usesTransportedTurbulence(system = {}) {
  const model = resolvedTurbulenceModel(system);
  return model === "sst-rans" || model === "sst-urans" || model === "rans" || model === "urans";
}

async function requestJson(path, options = {}) {
  const response = await fetch(path, {
    credentials: "same-origin",
    ...options,
    headers: {
      ...(options.body instanceof ArrayBuffer ? {} : { "Content-Type": "application/json" }),
      ...(options.headers || {}),
    },
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const error = new Error(payload?.error || `Distributed CFD request failed (${response.status}).`);
    error.status = response.status;
    error.payload = payload;
    throw error;
  }
  return payload;
}

function mergeCore(target, grid, block, values, components) {
  const size = boxSize(block.core);
  if (values.length !== boxCellCount(block.core) * components) {
    throw new Error(`Distributed full-step result length for ${block.id} is invalid.`);
  }
  let sourceCell = 0;
  for (let k = block.core.min.z; k < block.core.max.z; k += 1) {
    for (let j = block.core.min.y; j < block.core.max.y; j += 1) {
      const destinationCell = block.core.min.x + grid.x * (j + grid.y * k);
      const length = size.x * components;
      target.set(values.subarray(sourceCell * components, sourceCell * components + length), destinationCell * components);
      sourceCell += size.x;
    }
  }
}

export class DistributedFullStepCoordinator {
  constructor({ decomposition, timeoutMs = 120000, onProgress = null, onStatusRefresh = null } = {}) {
    if (!decomposition?.blocks?.length) throw new Error("A distributed block decomposition is required.");
    this.decomposition = decomposition;
    this.timeoutMs = Math.max(15000, Math.floor(timeoutMs));
    this.onProgress = onProgress;
    this.onStatusRefresh = onStatusRefresh;
    this.lastStep = null;
    this.cancelled = false;
    this.abortController = null;
    this.activeJobIds = new Set();
  }

  async cancel() {
    this.cancelled = true;
    this.abortController?.abort();
    const jobIds = [...this.activeJobIds];
    await Promise.allSettled(jobIds.map((jobId) => requestJson(
      `/api/distributed/jobs/${jobId}/cancel`,
      { method: "POST", body: "{}", keepalive: true }
    )));
    for (const jobId of jobIds) this.activeJobIds.delete(jobId);
  }

  async step(system) {
    if (this.cancelled) throw cancellationError();
    assertExplicitTask(system, system.velocity,{mask:system.mask,grid:this.decomposition.grid});
    const abortController = new AbortController();
    this.abortController = abortController;
    const { signal } = abortController;
    const totalCells = this.decomposition.grid.x * this.decomposition.grid.y * this.decomposition.grid.z;
    if (!(system.velocity instanceof Float32Array) || system.velocity.length !== totalCells * 4) {
      throw new Error("Distributed full-step velocity field is invalid.");
    }
    for (const name of ["pressure", "mask", "sdf"]) {
      if (!(system[name] instanceof Float32Array) || system[name].length !== totalCells) {
        throw new Error(`Distributed full-step ${name} field is invalid.`);
      }
    }
    const transportedTurbulence = usesTransportedTurbulence(system);
    if (transportedTurbulence && (
      !(system.turbulence instanceof Float32Array) || system.turbulence.length !== totalCells * 4
    )) {
      throw new Error("Distributed SST turbulence field is invalid.");
    }
    const status = await requestJson("/api/distributed/status", { method: "GET", signal });
    if ((Number(status.availableWorkerCount) || 0) < 1) {
      throw new Error("No other opted-in WebGPU worker is currently available.");
    }

    const prepared = [];
    for (const block of this.decomposition.blocks) {
      if (this.cancelled) throw cancellationError();
      const raw = encodeFullStepTask({
        metadata: {
          blockId: block.id,
          globalGrid: this.decomposition.grid,
          storage: block.storage,
          core: block.core,
          step: Number(system.step) || 0,
          dt: Number(system.dt),
          dx: Number(system.dx),
          viscosity: Number(system.viscosity),
          analysisMode: system.analysisMode === "unsteady" ? "unsteady" : "steady",
          turbulenceModel: resolvedTurbulenceModel(system),
          lesModel: system.lesModel || "none",
          smagorinskyConstant: Number(system.smagorinskyConstant) || 0.17,
          waleConstant: Number(system.waleConstant) || 0.325,
          lesMaxViscosityRatio: Number(system.lesMaxViscosityRatio) || 100,
          turbulenceIntensity: Number(system.turbulenceIntensity) || 0.05,
          turbulenceLengthScale: Number(system.turbulenceLengthScale) || Math.max(Number(system.dx) || 0, 1e-6),
          characteristicLength: Number(system.characteristicLength) || 0,
          sstBetaStar: Number(system.sstBetaStar) || 0.09,
          sstA1: Number(system.sstA1) || 0.31,
          sstMaxViscosityRatio: Number(system.sstMaxViscosityRatio) || 1000,
          ibmRelaxation: Number(system.ibmRelaxation),
          wallModel: system.wallModel || "equilibrium",
          inflow: system.inflow,
          bodyVelocity: system.bodyVelocity,
          flowAxis: Number(system.flowAxis) || 0,
          flowPositive: system.flowPositive !== false && system.flowPositive !== 0,
          groundFace: Math.max(0, Math.min(6, Math.floor(Number(system.groundFace) || 0))),
          diffusionIterations: validateDiffusionIterations(system),
          allowZeroDiffusion: system.allowZeroDiffusion === true,
          diffusionScheme: EXPLICIT_DIFFUSION_SCHEME,
          autoDtPolicy:AUTO_DT_POLICY,
          timeAccuracyDt:system.timeAccuracyDt,
          coupledStabilityDt:system.coupledStabilityDt,
          timeStepComposition:system.timeStepComposition,
          diffusionSafety: system.diffusionSafety,
          diffusionAccuracyDt: system.diffusionAccuracyDt,
          cflTarget: system.cflTarget,
          pressureIterations: Number(system.pressureIterations) || 20,
          pressureOmega: Number(system.pressureOmega) || 0.85,
          pressureTolerance: Number(system.pressureTolerance),
          pressureRelativeTolerance: Number(system.pressureRelativeTolerance),
        },
        velocity: extractPatchField(system.velocity, this.decomposition.grid, block, 4),
        pressure: extractPatchField(system.pressure, this.decomposition.grid, block),
        ...(transportedTurbulence
          ? { turbulence: extractPatchField(system.turbulence, this.decomposition.grid, block, 4) }
          : {}),
        mask: extractPatchField(system.mask, this.decomposition.grid, block),
        sdf: extractPatchField(system.sdf, this.decomposition.grid, block),
      });
      const compressed = await compressDistributedBuffer(raw);
      prepared.push({ block, buffer: compressed.buffer, encoding: compressed.encoding });
    }

    const workIterations = Math.max(1, Math.floor(Number(system.pressureIterations) || 20))
      + validateDiffusionIterations(system) + 6;
    let jobId = "";
    try {
      const job = await requestJson("/api/distributed/jobs", {
        method: "POST",
        signal,
        body: JSON.stringify({
          metadata: {
            kind: FULL_STEP_PROTOCOL,
            protocol: FULL_STEP_PROTOCOL,
            blockCount: prepared.length,
            step: Number(system.step) || 0,
          },
          tasks: prepared.map((item) => ({
            blockId: item.block.id,
            cellCount: item.block.storageCellCount,
            iterations: workIterations,
            inputBytes: item.buffer.byteLength,
            encoding: item.encoding,
          })),
        }),
      });
      jobId = job.jobId;
      this.activeJobIds.add(jobId);
      const tasksByBlock = new Map(job.tasks.map((task) => [task.blockId, task]));
      for (let index = 0; index < prepared.length; index += 1) {
        if (this.cancelled) throw cancellationError();
        const item = prepared[index];
        const task = tasksByBlock.get(item.block.id);
        if (!task) throw new Error(`Server did not create a full-step task for ${item.block.id}.`);
        item.taskId = task.taskId;
        item.reward = Number(task.reward) || 0;
        const response = await fetch(`/api/distributed/jobs/${jobId}/tasks/${task.taskId}/input`, {
          method: "PUT",
          credentials: "same-origin",
          headers: { "Content-Type": "application/octet-stream" },
          body: item.buffer,
          signal,
        });
        if (!response.ok) {
          const payload = await response.json().catch(() => null);
          throw new Error(payload?.error || `Unable to upload full-step block (${response.status}).`);
        }
        this.onProgress?.({ stage: "upload", done: index + 1, total: prepared.length });
      }
      await requestJson(`/api/distributed/jobs/${jobId}/commit`, { method: "POST", body: "{}", signal });

      const accepted = new Map();
      let spentPoints = 0;
      const deadline = performance.now() + this.timeoutMs;
      while (accepted.size < prepared.length && performance.now() < deadline) {
        if (this.cancelled) throw cancellationError();
        const state = await requestJson(`/api/distributed/jobs/${jobId}`, { method: "GET", signal });
        for (const taskState of state.tasks) {
          if (taskState.state !== "submitted" || accepted.has(taskState.taskId)) continue;
          const item = prepared.find((candidate) => candidate.taskId === taskState.taskId);
          if (!item) continue;
          try {
            const response = await fetch(taskState.resultUrl, {
              credentials: "same-origin",
              cache: "no-store",
              signal,
            });
            if (!response.ok) throw new Error(`Unable to download full-step result (${response.status}).`);
            const compressed = await response.arrayBuffer();
            const resultEncoding = taskState.metrics?.resultEncoding || item.encoding;
            const result = decodeFullStepResult(await decompressDistributedBuffer(compressed, resultEncoding));
            const coreCells = boxCellCount(item.block.core);
            if (
              result.metadata.diffusionScheme !== EXPLICIT_DIFFUSION_SCHEME ||
              result.metadata.autoDtPolicy !== AUTO_DT_POLICY ||
              result.metadata.diffusionIterations !== validateDiffusionIterations(system) ||
              Number(result.metadata.dt) !== Number(system.dt) ||
              String(result.metadata.blockId || "") !== item.block.id ||
              result.velocity.length !== coreCells * 4 ||
              result.pressure.length !== coreCells ||
              (transportedTurbulence && (
                !(result.turbulence instanceof Float32Array) ||
                result.turbulence.length !== coreCells * 4 ||
                !allFinite(result.turbulence)
              )) ||
              !allFinite(result.velocity) ||
              !allFinite(result.pressure) ||
              !Number.isFinite(Number(result.metadata.divergenceL2)) ||
              !Number.isFinite(Number(result.metadata.pressureResidualL2))
            ) {
              throw new Error(`Worker returned an invalid full-step result for ${item.block.id}.`);
            }
            await requestJson(`/api/distributed/jobs/${jobId}/tasks/${taskState.taskId}/decision`, {
              method: "POST",
              body: JSON.stringify({ decision: "accept" }),
              signal,
            });
            accepted.set(taskState.taskId, result);
            spentPoints += item.reward;
          } catch (error) {
            if (this.cancelled || isCancellationError(error)) throw cancellationError();
            await requestJson(`/api/distributed/jobs/${jobId}/tasks/${taskState.taskId}/decision`, {
              method: "POST",
              body: JSON.stringify({ decision: "reject", reason: error?.message || String(error) }),
            }).catch(() => null);
          }
        }
        this.onProgress?.({ stage: "compute", done: accepted.size, total: prepared.length });
        if (accepted.size < prepared.length) await sleep(350, signal);
      }
      if (accepted.size !== prepared.length) {
        throw new Error(`Distributed full CFD step timed out (${accepted.size}/${prepared.length} blocks accepted).`);
      }

      const velocity = new Float32Array(system.velocity);
      const pressure = new Float32Array(system.pressure);
      const turbulence = transportedTurbulence ? new Float32Array(system.turbulence) : null;
      let divergenceSquared = 0;
      let pressureResidualSquared = 0;
      let pressureRelativeSquared = 0;
      let diagnosticCells = 0;
      let allPressureSolvesConverged = true;
      for (const item of prepared) {
        const result = accepted.get(item.taskId);
        mergeCore(velocity, this.decomposition.grid, item.block, result.velocity, 4);
        mergeCore(pressure, this.decomposition.grid, item.block, result.pressure, 1);
        if (turbulence) {
          mergeCore(turbulence, this.decomposition.grid, item.block, result.turbulence, 4);
        }
        const weight = Math.max(
          1,
          Number(result.metadata.fluidCellCount) || boxCellCount(item.block.core),
        );
        divergenceSquared += Number(result.metadata.divergenceL2) ** 2 * weight;
        pressureResidualSquared += Number(result.metadata.pressureResidualL2) ** 2 * weight;
        pressureRelativeSquared += Number(result.metadata.pressureRelativeResidual || 0) ** 2 * weight;
        diagnosticCells += weight;
        allPressureSolvesConverged &&= result.metadata.converged === true;
      }
      this.lastStep = {
        protocol: FULL_STEP_PROTOCOL,
        diffusionScheme: EXPLICIT_DIFFUSION_SCHEME,
        autoDtPolicy:AUTO_DT_POLICY,
        diffusionIterations: validateDiffusionIterations(system),
        dt: Number(system.dt),
        acceptedBlocks: accepted.size,
        spentPoints: Math.round(spentPoints * 1000) / 1000,
        fluidCellCount: diagnosticCells,
        divergenceL2: Math.sqrt(divergenceSquared / Math.max(1, diagnosticCells)),
        pressureResidualL2: Math.sqrt(pressureResidualSquared / Math.max(1, diagnosticCells)),
        pressureRelativeResidual: Math.sqrt(pressureRelativeSquared / Math.max(1, diagnosticCells)),
        converged: allPressureSolvesConverged,
      };
      this.activeJobIds.delete(jobId);
      this.onStatusRefresh?.();
      return {
        velocity,
        pressure,
        ...(turbulence ? { turbulence } : {}),
        metadata: this.lastStep,
      };
    } catch (error) {
      if (jobId) {
        this.activeJobIds.delete(jobId);
        void requestJson(`/api/distributed/jobs/${jobId}/cancel`, {
          method: "POST",
          body: "{}",
          keepalive: true,
        }).catch(() => null);
      }
      if (this.cancelled || isCancellationError(error)) throw cancellationError();
      throw error;
    } finally {
      if (this.abortController === abortController) this.abortController = null;
    }
  }
}
