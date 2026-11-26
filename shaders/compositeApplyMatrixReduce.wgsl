struct Params { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct Cell { offset: u32, count: u32, flags: u32, level: u32, diagonal: f32, inverse: f32, volume: f32, dx: f32 };
struct Edge { neighbor: u32, metadata: u32, weight: f32, area: f32 };
struct PcgState { scalars: vec4<f32>, tolerances: vec4<f32>, counters: vec4<u32> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> edges: array<Edge>;
@group(0) @binding(3) var<storage, read> direction: array<f32>;
@group(0) @binding(4) var<storage, read_write> ap: array<f32>;
@group(0) @binding(5) var<storage, read> state: PcgState;
@group(0) @binding(6) var<storage, read_write> partials: array<vec4<f32>>;
var<workgroup> sums: array<vec4<f32>, 256>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let id = gid.x;
  var value = vec4<f32>(0.0);
  if (id < params.counts.x && state.counters.w != 0u) {
    let cell = cells[id];
    if ((cell.flags & 0x80000001u) != 0u) {
      ap[id] = 0.0;
      if ((cell.flags & 1u) == 0u) { value.w = 1.0; }
    }
    else {
      let x = direction[id];
      var ax = cell.diagonal * x;
      for (var e = cell.offset; e < cell.offset + cell.count; e++) {
        let edge = edges[e];
        if (edge.neighbor != 0xffffffffu && edge.weight > 0.0) { ax -= edge.weight * direction[edge.neighbor]; }
      }
      ap[id] = ax;
      value = vec4<f32>(x * ax, x * x, ax * ax, 1.0);
    }
  }
  sums[lid] = value;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (lid < stride) { sums[lid] += sums[lid + stride]; }
    workgroupBarrier();
    if (stride == 1u) { break; }
    stride /= 2u;
  }
  if (lid == 0u) { partials[wid.x] = sums[0]; }
}
