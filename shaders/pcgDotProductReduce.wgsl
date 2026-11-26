struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

struct PcgState {
  scalars: vec4<f32>,
  tolerances: vec4<f32>,
  counters: vec4<u32>,
};

const GROUP_SIZE = 256u;

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> fieldA: array<f32>;
@group(0) @binding(2) var<storage, read> fieldB: array<f32>;
@group(0) @binding(3) var<storage, read> solidMask: array<f32>;
@group(0) @binding(4) var<storage, read_write> partialSums: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> state: PcgState;

var<workgroup> partial: array<vec4<f32>, 256>;

fn fixedHalo(id: u32) -> bool {
  let plane = params.grid.x * params.grid.y;
  let z = id / plane;
  let remainder = id - z * plane;
  let y = remainder / params.grid.x;
  let x = remainder - y * params.grid.x;
  let cell = vec3<u32>(x, y, z);
  let h = params.boundary.z;
  return h > 0u && (any(cell < vec3<u32>(h)) || any(cell >= params.grid.xyz - vec3<u32>(h)));
}

fn pressureOutlet(id: u32) -> bool {
  if (params.boundary.z > 0u) { return false; }
  let plane = params.grid.x * params.grid.y;
  let z = id / plane;
  let remainder = id - z * plane;
  let y = remainder / params.grid.x;
  let x = remainder - y * params.grid.x;
  let axis = params.boundary.x;
  let positive = params.boundary.y == 1u;
  if (axis == 0u) { return select(x == 0u, x + 1u == params.grid.x, positive); }
  if (axis == 1u) { return select(y == 0u, y + 1u == params.grid.y, positive); }
  return select(z == 0u, z + 1u == params.grid.z, positive);
}

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let id = gid.x;
  var value = vec4<f32>(0.0);
  if (state.counters.w != 0u && id < params.grid.w && !fixedHalo(id) && !pressureOutlet(id) && solidMask[id] >= 0.5) {
    let a = fieldA[id];
    let b = fieldB[id];
    value = vec4<f32>(a * b, a * a, b * b, 1.0);
  }

  partial[lid] = value;
  workgroupBarrier();

  var stride = GROUP_SIZE / 2u;
  loop {
    if (lid < stride) {
      partial[lid] = partial[lid] + partial[lid + stride];
    }
    workgroupBarrier();
    if (stride == 1u) {
      break;
    }
    stride = stride / 2u;
  }

  if (lid == 0u) {
    partialSums[wid.x] = partial[0];
  }
}
