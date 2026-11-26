const INVALID_INDEX = 0xffffffffu;

@group(0) @binding(0) var<storage, read> localToLeaf: array<u32>;
@group(0) @binding(1) var<storage, read> leafVelocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> leafPressure: array<f32>;
@group(0) @binding(3) var<storage, read_write> localVelocityA: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> localVelocityB: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> localPressureA: array<f32>;
@group(0) @binding(6) var<storage, read_write> localPressureB: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let local = gid.x;
  if (local >= arrayLength(&localToLeaf)) { return; }
  let leaf = localToLeaf[local];
  if (leaf == INVALID_INDEX) { return; }
  let velocity = leafVelocity[leaf];
  let pressure = leafPressure[leaf];
  localVelocityA[local] = velocity;
  localVelocityB[local] = velocity;
  localPressureA[local] = pressure;
  localPressureB[local] = pressure;
}
