import './GpuResources.js';

const FIELDS = Object.freeze({
  params: {bytes:80, uniform:true},
  turbulenceParams: {bytes:48, uniform:true},
  amrTransferParams: {bytes:96, uniform:true},
  velocityA: {stride:16}, velocityB: {stride:16}, advectionScratch: {stride:16},
  turbulenceA: {stride:16}, turbulenceB: {stride:16},
  pressureA: {stride:4}, pressureB: {stride:4}, mask: {stride:4}, sdf: {stride:4},
});
const align = (value, alignment) => Math.ceil(value / alignment) * alignment;

export function planAmrBufferArena(blocks, limits, maximumChunkBytes = Infinity) {
  const cap = Math.floor(Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize, maximumChunkBytes) / 4) * 4;
  if (!(cap >= 96)) throw new Error('GPU buffer limit is too small for AMR blocks.');
  const ids = new Set();
  for (const block of blocks) {
    if (ids.has(block.id) || !Number.isSafeInteger(block.cellCount) || block.cellCount <= 0) throw new Error('Invalid AMR block allocation.');
    ids.add(block.id);
  }
  const chunks = [], bindings = new Map(blocks.map(block => [block.id, {}]));
  for (const [name, field] of Object.entries(FIELDS)) {
    const alignment = field.uniform ? limits.minUniformBufferOffsetAlignment || 256 : limits.minStorageBufferOffsetAlignment || 256;
    const byLevel = new Map();
    for (const block of blocks) {
      const level = Number(block.level) || 0;
      let chunk = byLevel.get(level);
      const size = field.bytes || field.stride * block.cellCount;
      if (!Number.isSafeInteger(size) || size > cap) throw new Error('AMR block exceeds GPU buffer chunk limit: ' + block.id + '/' + name);
      let offset = chunk ? align(chunk.bytes, alignment) : 0;
      if (!chunk || offset + size > cap) {
        // Parent/child transfers mix storage-read and storage-write. WebGPU
        // validates these usages for whole buffers, even for disjoint ranges.
        chunk = {index:chunks.length, name, level, uniform:!!field.uniform, bytes:0};
        byLevel.set(level, chunk);
        chunks.push(chunk); offset = 0;
      }
      bindings.get(block.id)[name] = {chunk:chunk.index, offset, size};
      chunk.bytes = offset + size;
    }
  }
  return {chunks, bindings};
}

export async function createAmrBufferArena(device, patches, maximumChunkBytes = Infinity) {
  const blocks = patches.map(patch => ({id:patch.id, level:patch.level,
    cellCount:patch.storageGrid.x * patch.storageGrid.y * patch.storageGrid.z}));
  const layout = planAmrBufferArena(blocks, device.limits, maximumChunkBytes);
  const buffers = [];
  await globalThis.FluidPeekGpuResources.allocationScope(device, scoped => {
    for (const chunk of layout.chunks) buffers.push(scoped.createBuffer({
      label:`AMR SoA ${chunk.name} chunk ${chunk.index}`, size:chunk.bytes,
      usage:(chunk.uniform ? GPUBufferUsage.UNIFORM : GPUBufferUsage.STORAGE) | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    }));
  });
  let disposed = false;
  const claimed = new Set();
  return {
    buffers, layout,
    acquire(id, cellCount) {
      if (disposed || claimed.has(id)) throw new Error('AMR buffer block is unavailable: ' + id);
      const binding = layout.bindings.get(id);
      if (!binding || binding.velocityA.size !== cellCount * 16) throw new Error('AMR buffer layout changed: ' + id);
      claimed.add(id);
      const regions = Object.fromEntries(Object.entries(binding).map(([name, r]) => [name,
        globalThis.FluidPeekGpuResources.createBufferRegion(buffers[r.chunk], r.offset, r.size, 'AMR ' + id + '/' + name)]));
      let released = false;
      return {buffers:regions, release() {
        if (released) return;
        released = true;
        for (const region of Object.values(regions)) region.destroy();
        claimed.delete(id);
      }};
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const buffer of buffers) buffer.destroy();
      claimed.clear();
    },
  };
}
