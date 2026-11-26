import { geometryTriangleBvh } from "./GeometryTriangleBvh.js";
import "./GpuResources.js";

const axes = ["x", "y", "z"];
const maxJobs = 32;
const batchBytes = 2 * 1024 ** 2;
const scratchLimit = 96 * 1024 ** 2;
const pipelinesByDevice = new WeakMap();

function checkAbort(signal) {
  if (signal?.aborted) throw new DOMException("Geometry preparation cancelled", "AbortError");
}

function pipelines(device) {
  let pending = pipelinesByDevice.get(device);
  if (!pending) {
    pending = (async () => {
      const response = await fetch(new URL("../shaders/amrGeometry.wgsl", import.meta.url));
      if (!response.ok) throw new Error("GPU AMR geometry shader could not be loaded.");
      const module = device.createShaderModule({ label: "Fixed AMR geometry", code: await response.text() });
      return Promise.all(["classify", "measure"].map(entryPoint =>
        device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } })));
    })();
    pipelinesByDevice.set(device, pending);
    pending.catch(() => pipelinesByDevice.delete(device));
  }
  return pending;
}

function packGeometry(records) {
  const tree = geometryTriangleBvh(records);
  const root = tree.nodes[0];
  const reference = axes.map((_, i) => root ? (root.min[i] + root.max[i]) * 0.5 : 0);
  const nodes = new ArrayBuffer(Math.max(1, tree.nodes.length) * 32);
  const nf = new Float32Array(nodes), nu = new Uint32Array(nodes);
  for (let i = 0; i < tree.nodes.length; i++) {
    const n = tree.nodes[i], offset = i * 8;
    for (let a = 0; a < 3; a++) {
      nf[offset + a] = n.min[a] - reference[a];
      nf[offset + 4 + a] = n.max[a] - reference[a];
    }
    nu[offset + 3] = n.skip;
    nu[offset + 7] = n.start;
  }
  const triangles = new Float32Array(Math.max(1, records.length) * 9);
  for (let i = 0; i < tree.order.length; i++) {
    const { a, b, c } = records[tree.order[i]];
    for (let j = 0; j < 3; j++) {
      const axis = axes[j], r = reference[j];
      triangles[9 * i + j] = a[axis] - r;
      triangles[9 * i + 3 + j] = b[axis] - r;
      triangles[9 * i + 6 + j] = c[axis] - r;
    }
  }
  return { nodes, triangles, reference, nodeCount: tree.nodes.length };
}

function dispatchSize(count, limit) {
  const groups = Math.ceil(count / 64);
  const x = Math.min(groups, limit), y = Math.ceil(groups / x);
  if (x <= 0 || y > limit) throw new Error("AMR geometry exceeds WebGPU dispatch limits.");
  return [x, y];
}

function blockParameters(job, base, packed, data, offset, limit) {
  const { grid, domain, cellCount } = job.solver;
  const dx = base.dx / (2 ** job.level);
  if (!(dx > 0) || Math.abs(domain.cellSize - dx) > dx * 2e-5) {
    throw new Error("GPU AMR geometry needs a common 2:1 lattice.");
  }
  const origin = axes.map((a, i) => base.domain.origin[a] - packed.reference[i]);
  const start = axes.map(a => {
    const v = (domain.origin[a] - base.domain.origin[a]) / dx;
    const k = Math.round(v);
    if (Math.abs(v - k) > 2e-5 || !Number.isFinite(v) || Math.abs(k) + grid[a] > 2 ** 23) {
      throw new Error("GPU AMR geometry block is not aligned with its level lattice.");
    }
    return k;
  });
  const ray = dispatchSize(grid.y * grid.z, limit), distance = dispatchSize(cellCount, limit);
  new Float32Array(data, offset, 4).set([...origin, dx]);
  new Int32Array(data, offset + 16, 4).set(start);
  new Uint32Array(data, offset + 32, 8).set([grid.x, grid.y, grid.z, packed.nodeCount, ray[0] * 64, distance[0] * 64]);
  return [ray, distance];
}

// Geometry is written straight to solver storage. The CPU composite topology
// still needs the two geometry fields; take one snapshot per bounded batch.
export async function prepareFixedAmrGpuGeometry({ records, base, jobs, device, signal, onBlock }) {
  checkAbort(signal);
  if (!jobs.length) return;
  const limit = device.limits;
  const bindingLimit = Math.min(limit.maxStorageBufferBindingSize, limit.maxBufferSize);
  if (records.length * 36 > Math.min(bindingLimit, scratchLimit)) {
    throw new Error("GPU AMR triangles exceed the temporary buffer budget. Reduce model complexity.");
  }
  const pipelinePromise = pipelines(device);
  const packed = packGeometry(records);
  const alignment = limit.minUniformBufferOffsetAlignment || 256;
  const stride = Math.ceil(64 / alignment) * alignment;
  const sceneBytes = packed.nodes.byteLength + packed.triangles.byteLength;
  const largest = jobs.reduce((bytes, { solver }) => Math.max(bytes, solver.cellCount * 8), 0);
  const stagingBytes = Math.max(largest, Math.min(batchBytes, jobs.reduce((bytes, { solver }) => bytes + solver.cellCount * 8, 0)));
  if (Math.max(packed.nodes.byteLength, packed.triangles.byteLength) > bindingLimit ||
      stagingBytes > limit.maxBufferSize || sceneBytes + stagingBytes + stride * maxJobs > scratchLimit) {
    throw new Error("GPU AMR geometry exceeds the temporary buffer budget. Reduce model complexity or cell count.");
  }
  const programs = await pipelinePromise;
  const scope = globalThis.FluidPeekGpuResources.allocationScope;
  const [nodes, triangles, uniforms, staging] = await scope(device, d => [
    d.createBuffer({ size: packed.nodes.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
    d.createBuffer({ size: packed.triangles.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
    d.createBuffer({ size: stride * maxJobs, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
    d.createBuffer({ size: stagingBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
  ]);
  try {
    device.queue.writeBuffer(nodes, 0, packed.nodes);
    device.queue.writeBuffer(triangles, 0, packed.triangles);
    for (let first = 0; first < jobs.length;) {
      checkAbort(signal);
      let end = first, bytes = 0;
      while (end < jobs.length && end - first < maxJobs) {
        const next = jobs[end].solver.cellCount * 8;
        if (bytes + next > stagingBytes) break;
        bytes += next; end++;
      }
      const batch = jobs.slice(first, end);
      const params = new ArrayBuffer(stride * batch.length);
      const dimensions = batch.map((job, i) => blockParameters(job, base, packed, params, i * stride, limit.maxComputeWorkgroupsPerDimension));
      await scope(device, d => {
        d.queue.writeBuffer(uniforms, 0, params);
        const encoder = d.createCommandEncoder({ label: "Fixed AMR geometry batch" });
        for (const [phase, pipeline] of programs.entries()) {
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipeline);
          batch.forEach(({ solver }, i) => {
            const buffers = [nodes, triangles, solver.buffers.mask];
            if (phase === 1) buffers.push(solver.buffers.sdf);
            const entries = [{ binding: 0, resource: { buffer: uniforms, offset: i * stride, size: 64 } },
              ...buffers.map((buffer, index) => ({ binding: index + 1, resource: { buffer } }))];
            pass.setBindGroup(0, d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
            pass.dispatchWorkgroups(...dimensions[i][phase]);
          });
          pass.end();
        }
        let offset = 0;
        for (const { solver } of batch) {
          for (const field of ["mask", "sdf"]) {
            encoder.copyBufferToBuffer(solver.buffers[field], 0, staging, offset, solver.cellCount * 4);
            offset += solver.cellCount * 4;
          }
        }
        d.queue.submit([encoder.finish()]);
      });
      await staging.mapAsync(GPUMapMode.READ, 0, bytes);
      const snapshot = new Float32Array(staging.getMappedRange(0, bytes).slice(0));
      staging.unmap();
      checkAbort(signal);
      let offset = 0;
      for (const job of batch) {
        const count = job.solver.cellCount;
        job.solver.currentMask = snapshot.subarray(offset, offset + count);
        job.solver.currentSdf = snapshot.subarray(offset + count, offset + 2 * count);
        onBlock?.(job);
        offset += 2 * count;
      }
      first = end;
    }
  } finally {
    for (const buffer of [nodes, triangles, uniforms, staging]) buffer.destroy();
  }
}
