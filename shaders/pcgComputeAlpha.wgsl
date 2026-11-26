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
    state.scalars.x = 0.0;
    return;
  }

  let denominator = reduction[0].x;
  let numerator = state.scalars.z;
  let valid = finiteValue(denominator) && finiteValue(numerator) && denominator > 1e-20;
  if (!valid) {
    state.scalars.x = 0.0;
    state.counters.z = 1u;
    state.counters.w = 0u;
    return;
  }
  state.scalars.x = numerator / denominator;
}
