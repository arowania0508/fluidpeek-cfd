import { extractPatchField } from "./BlockDecomposer.js";
import {
  compressDistributedBuffer,
  decodePressureResult,
  decompressDistributedBuffer,
  encodePressureTask,
} from "./PressureTaskCodec.js";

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
  const error = new Error("Distributed pressure solve was cancelled.");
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

async function requestJson(path, options = {}) {
  const response = await fetch(path, {
    credentials: "same-origin",
    ...options,
    headers: {
      ...(options.body instanceof ArrayBuffer ? {} : { "Content-Type": "application/json" }),
      ...(options.headers || {}),
    },
  });
  let payload = null;
  try {
    payload = await response.json();
  } catch (_error) {
    payload = null;
  }
  if (!response.ok) {
    const error = new Error(payload?.error || `Distributed CFD request failed (${response.status}).`);
    error.status = response.status;
    error.payload = payload;
    throw error;
  }
  return payload;
}

function mergeCore(target, grid, block, coreValues) {
  const size = boxSize(block.core);
  if (coreValues.length !== size.x * size.y * size.z) {
    throw new Error(`Distributed result length for ${block.id} is invalid.`);
  }
  let source = 0;
  for (let k = block.core.min.z; k < block.core.max.z; k += 1) {
    for (let j = block.core.min.y; j < block.core.max.y; j += 1) {
      const destination = block.core.min.x + grid.x * (j + grid.y * k);
      target.set(coreValues.subarray(source, source + size.x), destination);
      source += size.x;
    }
  }
}

function allFinite(values) {
  for (let index = 0; index < values.length; index += 1) {
    if (!Number.isFinite(values[index])) return false;
  }
  return true;
}

export class DistributedSchwarzCoordinator {
  constructor({
    decomposition,
    iterations = 16,
    rounds = 1,
    timeoutMs = 90000,
    onProgress = null,
    onStatusRefresh = null,
  } = {}) {
    if (!decomposition?.blocks?.length) throw new Error("A distributed block decomposition is required.");
    this.decomposition = decomposition;
    this.iterations = Math.max(2, Math.min(256, Math.floor(iterations)));
    this.rounds = Math.max(1, Math.min(4, Math.floor(rounds)));
    this.timeoutMs = Math.max(10000, Math.floor(timeoutMs));
    this.onProgress = onProgress;
    this.onStatusRefresh = onStatusRefresh;
    this.lastSolve = null;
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

  async solve(system) {
    if (this.cancelled) throw cancellationError();
    const abortController = new AbortController();
    this.abortController = abortController;
    const expected = this.decomposition.grid.x * this.decomposition.grid.y * this.decomposition.grid.z;
    for (const name of ["pressure", "divergence", "mask", "sdf"]) {
      if (!(system[name] instanceof Float32Array) || system[name].length !== expected) {
        throw new Error(`Distributed pressure system ${name} is invalid.`);
      }
    }
    const status = await requestJson("/api/distributed/status", { method: "GET", signal: abortController.signal });
    if ((Number(status.availableWorkerCount) || 0) < 1) {
      throw new Error("No other opted-in WebGPU worker is currently available.");
    }

    let pressure = new Float32Array(system.pressure);
    let totalAccepted = 0;
    let totalPoints = 0;
    const startedAt = performance.now();
    try {
      for (let round = 0; round < this.rounds; round += 1) {
        if (this.cancelled) throw cancellationError();
        const result = await this.#solveRound({ ...system, pressure }, round, abortController.signal);
        pressure = result.pressure;
        totalAccepted += result.acceptedBlocks;
        totalPoints += result.spentPoints;
      }
    } finally {
      if (this.abortController === abortController) this.abortController = null;
    }
    this.lastSolve = {
      solver: "distributed-overlapping-jacobi",
      converged: false,
      rounds: this.rounds,
      iterations: this.iterations * this.rounds,
      acceptedBlocks: totalAccepted,
      spentPoints: Math.round(totalPoints * 1000) / 1000,
      elapsedMs: performance.now() - startedAt,
      residualL2: null,
    };
    this.onStatusRefresh?.();
    return { pressure, metadata: this.lastSolve };
  }

  async #solveRound(system, round, signal) {
    const prepared = [];
    for (const block of this.decomposition.blocks) {
      if (this.cancelled) throw cancellationError();
      const raw = encodePressureTask({
        metadata: {
          blockId: block.id,
          globalGrid: this.decomposition.grid,
          storage: block.storage,
          core: block.core,
          dx: Number(system.dx),
          dt: Number(system.dt),
          flowAxis: Math.max(0, Math.min(2, Math.floor(Number(system.flowAxis) || 0))),
          flowPositive: system.flowPositive !== false && system.flowPositive !== 0,
          iterations: this.iterations,
          round,
        },
        pressure: extractPatchField(system.pressure, this.decomposition.grid, block),
        divergence: extractPatchField(system.divergence, this.decomposition.grid, block),
        mask: extractPatchField(system.mask, this.decomposition.grid, block),
        sdf: extractPatchField(system.sdf, this.decomposition.grid, block),
      });
      const compressed = await compressDistributedBuffer(raw);
      prepared.push({ block, buffer: compressed.buffer, encoding: compressed.encoding });
    }

    let jobId = "";
    try {
      const job = await requestJson("/api/distributed/jobs", {
        method: "POST",
        signal,
        body: JSON.stringify({
          metadata: {
            kind: "pressure-poisson-schwarz-v1",
            blockCount: prepared.length,
            round,
          },
          tasks: prepared.map((item) => ({
            blockId: item.block.id,
            cellCount: item.block.storageCellCount,
            iterations: this.iterations,
            inputBytes: item.buffer.byteLength,
            encoding: item.encoding,
          })),
        }),
      });
      jobId = job.jobId;
      this.activeJobIds.add(jobId);
      const taskByBlock = new Map(job.tasks.map((item) => [item.blockId, item]));
      for (let index = 0; index < prepared.length; index += 1) {
        if (this.cancelled) throw cancellationError();
        const item = prepared[index];
        const task = taskByBlock.get(item.block.id);
        if (!task) throw new Error(`Server did not create task for ${item.block.id}.`);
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
          throw new Error(payload?.error || `Unable to upload distributed block (${response.status}).`);
        }
        this.onProgress?.({ stage: "upload", round, done: index + 1, total: prepared.length });
      }
      await requestJson(`/api/distributed/jobs/${jobId}/commit`, { method: "POST", body: "{}", signal });

      const deadline = performance.now() + this.timeoutMs;
      const accepted = new Map();
      let spentPoints = 0;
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
            if (!response.ok) throw new Error(`Unable to download result (${response.status}).`);
            const compressed = await response.arrayBuffer();
            const resultEncoding = taskState.metrics?.resultEncoding || item.encoding;
            const raw = await decompressDistributedBuffer(compressed, resultEncoding);
            const result = decodePressureResult(raw);
            const expectedCoreCells = boxCellCount(item.block.core);
            if (
              String(result.metadata.blockId || "") !== item.block.id ||
              result.pressure.length !== expectedCoreCells ||
              !allFinite(result.pressure) ||
              !Number.isFinite(Number(result.metadata.residualL2))
            ) {
              throw new Error(`Worker returned an invalid result for ${item.block.id}.`);
            }
            await requestJson(`/api/distributed/jobs/${jobId}/tasks/${taskState.taskId}/decision`, {
              method: "POST",
              body: JSON.stringify({ decision: "accept" }),
              signal,
            });
            accepted.set(taskState.taskId, result.pressure);
            spentPoints += item.reward;
          } catch (error) {
            if (this.cancelled || isCancellationError(error)) throw cancellationError();
            await requestJson(`/api/distributed/jobs/${jobId}/tasks/${taskState.taskId}/decision`, {
              method: "POST",
              body: JSON.stringify({ decision: "reject", reason: error?.message || String(error) }),
            }).catch(() => null);
          }
        }
        this.onProgress?.({ stage: "compute", round, done: accepted.size, total: prepared.length });
        if (accepted.size < prepared.length) await sleep(300, signal);
      }
      if (accepted.size !== prepared.length) {
        throw new Error(`Distributed pressure solve timed out (${accepted.size}/${prepared.length} blocks accepted).`);
      }
      const merged = new Float32Array(system.pressure);
      for (const item of prepared) mergeCore(merged, this.decomposition.grid, item.block, accepted.get(item.taskId));
      this.activeJobIds.delete(jobId);
      return { pressure: merged, acceptedBlocks: accepted.size, spentPoints };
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
    }
  }
}
