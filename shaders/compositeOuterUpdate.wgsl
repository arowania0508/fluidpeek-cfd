struct Control { counters: vec4<u32>, values: vec4<f32>, limits: vec4<f32> };
struct PcgState { scalars: vec4<f32>, tolerances: vec4<f32>, counters: vec4<u32> };
@group(0) @binding(0) var<storage, read_write> control: Control;
@group(0) @binding(1) var<storage, read> state: PcgState;
@group(0) @binding(2) var<storage, read> norms: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dispatch: array<u32>;
@compute @workgroup_size(1)
fn main() {
  if (control.counters.x == 0u) { return; }
  control.counters.y += 1u;
  control.counters.z += state.counters.x;
  let residual = sqrt(max(norms[0].y, 0.0) / max(norms[0].w, 1.0));
  let reference = sqrt(max(norms[0].z, 0.0) / max(norms[0].w, 1.0));
  let innerConverged = state.counters.z == 0u && state.tolerances.x <=
    max(control.limits.x, control.limits.y * state.tolerances.y);
  // A stricter full-operator limit prevents an inner PCG convergence from
  // masking an unconverged explicit nonorthogonal correction.
  let limit = control.values.x * max(control.limits.x, control.limits.y * reference);
  control.values.y = residual;
  control.values.z = reference;
  if ((innerConverged && residual <= limit) || state.counters.z != 0u) {
    control.counters.x = 0u;
    control.counters.w = select(0u, 1u, innerConverged && residual <= limit);
    dispatch[0] = 0u;
  }
}
