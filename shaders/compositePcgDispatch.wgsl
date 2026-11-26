struct CompositeParams { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct PcgState { scalars: vec4<f32>, tolerances: vec4<f32>, counters: vec4<u32> };
@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var<storage, read> state: PcgState;
@group(0) @binding(2) var<storage, read_write> arguments: array<u32>;

@compute @workgroup_size(1)
fn main() {
  var groups = (params.counts.x + 255u) / 256u;
  for (var level = 0u; level < arrayLength(&arguments) / 3u; level += 1u) {
    arguments[level * 3u] = select(0u, groups, state.counters.w != 0u);
    arguments[level * 3u + 1u] = 1u;
    arguments[level * 3u + 2u] = 1u;
    groups = (groups + 255u) / 256u;
  }
}
