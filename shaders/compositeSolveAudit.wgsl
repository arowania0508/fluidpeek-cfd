struct PcgState { scalars: vec4<f32>, tolerances: vec4<f32>, counters: vec4<u32> };
struct Control { counters: vec4<u32>, values: vec4<f32>, limits: vec4<f32> };
struct Audit { solves: atomic<u32>, unconverged: atomic<u32>, failed: atomic<u32>, maximumRelativeBits: atomic<u32> };
@group(0) @binding(0) var<storage, read> state: PcgState;
@group(0) @binding(1) var<storage, read> norms: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> control: Control;
@group(0) @binding(3) var<storage, read_write> audit: Audit;
@compute @workgroup_size(1)
fn main() {
  let residual = sqrt(max(norms[0].y, 0.0) / max(norms[0].w, 1.0));
  let reference = sqrt(max(norms[0].z, 0.0) / max(norms[0].w, 1.0));
  let linear = state.counters.z == 0u && state.tolerances.x <= max(control.limits.x, control.limits.y * state.tolerances.y);
  let coupled = residual <= max(control.limits.x, control.limits.y * reference);
  atomicAdd(&audit.solves, 1u);
  if (!(linear && coupled)) { atomicAdd(&audit.unconverged, 1u); }
  if (state.counters.z != 0u) { atomicAdd(&audit.failed, 1u); }
  let relative = residual / max(reference, 1e-20);
  if (relative == relative) { atomicMax(&audit.maximumRelativeBits, bitcast<u32>(relative)); }
}
