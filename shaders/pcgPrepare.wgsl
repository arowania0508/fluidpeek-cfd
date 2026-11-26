struct PcgState {
  scalars: vec4<f32>,
  tolerances: vec4<f32>,
  counters: vec4<u32>,
};

@group(0) @binding(0) var<storage, read> reduction: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> state: PcgState;

fn finiteValue(value: f32) -> bool {
  return value == value && abs(value) < 1e30;
}

@compute @workgroup_size(1)
fn main() {
  if (state.counters.w == 0u) {
    return;
  }

  let values = reduction[0];
  let count = max(values.w, 1.0);
  let residual = sqrt(max(values.y / count, 0.0));
  let first = state.counters.x == 0u && state.tolerances.y <= 0.0;
  if (first) {
    state.tolerances.y = max(residual, 1e-20);
  }

  state.scalars.z = values.x;
  state.tolerances.x = residual;
  let convergenceLimit = max(state.tolerances.z, state.tolerances.w * state.tolerances.y);
  let valid = finiteValue(values.x) && finiteValue(residual);
  state.counters.z = select(1u, 0u, valid);
  state.counters.w = select(0u, 1u, valid && residual > convergenceLimit);
}
