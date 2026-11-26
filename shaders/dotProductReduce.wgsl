struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

const GROUP_SIZE = 256u;

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> fieldA: array<f32>;
@group(0) @binding(2) var<storage, read> fieldB: array<f32>;
@group(0) @binding(3) var<storage, read> solidMask: array<f32>;
@group(0) @binding(4) var<storage, read_write> partialSums: array<vec4<f32>>;

var<workgroup> partial: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let id = gid.x;
  var value = vec4<f32>(0.0);
  if (id < params.grid.w && solidMask[id] >= 0.5) {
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
