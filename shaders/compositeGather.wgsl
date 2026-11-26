const INVALID_INDEX = 0xffffffffu;

@group(0) @binding(0) var<storage, read> localToLeaf: array<u32>;
@group(0) @binding(1) var<storage, read> localVelocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> localPressure: array<f32>;
@group(0) @binding(3) var<storage, read_write> leafVelocity: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> leafPressure: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let local = gid.x;
  if (local >= arrayLength(&localToLeaf)) { return; }
  let leaf = localToLeaf[local];
  if (leaf == INVALID_INDEX) { return; }
  leafVelocity[leaf] = localVelocity[local];
  leafPressure[leaf] = localPressure[local];
}
