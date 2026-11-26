const GROUP_SIZE = 256u;

@group(0) @binding(0) var<storage, read> inputPartials: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> outputPartials: array<vec4<f32>>;

var<workgroup> partial: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  var value = vec4<f32>(0.0);
  if (gid.x < arrayLength(&inputPartials)) {
    value = inputPartials[gid.x];
  }
  partial[lid] = value;
  workgroupBarrier();

  var stride = GROUP_SIZE / 2u;
  loop {
    if (lid < stride) {
      let a = partial[lid];
      let b = partial[lid + stride];
      partial[lid] = vec4<f32>(a.x + b.x, max(a.y, b.y), a.z + b.z, 0.0);
    }
    workgroupBarrier();
    if (stride == 1u) {
      break;
    }
    stride = stride / 2u;
  }

  if (lid == 0u) {
    outputPartials[wid.x] = partial[0];
  }
}
