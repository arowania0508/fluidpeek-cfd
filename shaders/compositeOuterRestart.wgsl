struct Control { counters: vec4<u32>, values: vec4<f32>, limits: vec4<f32> };
struct PcgState { scalars: vec4<f32>, tolerances: vec4<f32>, counters: vec4<u32> };
@group(0) @binding(0) var<storage, read> control: Control;
@group(0) @binding(1) var<storage, read> reset: PcgState;
@group(0) @binding(2) var<storage, read_write> state: PcgState;
@compute @workgroup_size(1)
fn main() {
  if (control.counters.x != 0u) {
    state = reset;
    if (control.values.w > 0.0) {
      var previousRelative = 1.0;
      if (control.counters.y > 0u) { previousRelative = control.values.y / max(control.values.z, 1e-20); }
      state.tolerances.w = max(reset.tolerances.w, min(control.values.w, 0.1 * previousRelative));
    }
  }
  else { state.counters.w = 0u; }
}
