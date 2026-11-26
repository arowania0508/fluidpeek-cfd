struct CompositeParams { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct CellData { edgeOffset: u32, edgeCount: u32, flags: u32, level: u32, diagonal: f32, inverseDiagonal: f32, volume: f32, cellWidth: f32 };
struct PcgState { scalars: vec4<f32>, tolerances: vec4<f32>, counters: vec4<u32> };

const PRESSURE_DIRICHLET = 1u;
const GROUP_SIZE = 256u;

@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var<storage, read> cells: array<CellData>;
@group(0) @binding(2) var<storage, read> fieldA: array<f32>;
@group(0) @binding(3) var<storage, read> fieldB: array<f32>;
@group(0) @binding(4) var<storage, read_write> partialSums: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> state: PcgState;

var<workgroup> partial: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let id = gid.x;
  var value = vec4<f32>(0.0);
  if (state.counters.w != 0u && id < params.counts.x &&
      (cells[id].flags & PRESSURE_DIRICHLET) == 0u) {
    let a = fieldA[id];
    let b = fieldB[id];
    value = vec4<f32>(a * b, a * a, b * b, 1.0);
  }
  partial[lid] = value;
  workgroupBarrier();
  var stride = GROUP_SIZE / 2u;
  loop {
    if (lid < stride) { partial[lid] += partial[lid + stride]; }
    workgroupBarrier();
    if (stride == 1u) { break; }
    stride /= 2u;
  }
  if (lid == 0u) { partialSums[wid.x] = partial[0]; }
}
