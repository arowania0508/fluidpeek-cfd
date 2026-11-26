struct Params { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct Cell { offset: u32, count: u32, flags: u32, level: u32, diagonal: f32, inverse: f32, volume: f32, dx: f32 };
struct Edge { neighbor: u32, metadata: u32, weight: f32, area: f32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> edges: array<Edge>;
@group(0) @binding(3) var<storage, read> velocity: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> previous: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> gradients: array<vec4<f32>>;
fn value(id: u32) -> vec3<f32> {
  if (params.counts.w != 0u) { return velocity[id].xyz - previous[id].xyz; }
  return velocity[id].xyz;
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  let cell = cells[id]; let center = value(id);
  var gx = vec3<f32>(0.0); var gy = gx; var gz = gx;
  for (var e = cell.offset; e < cell.offset + cell.count; e++) {
    let n = edges[e].neighbor;
    if (n == 0xffffffffu) { continue; }
    let w = vec3<f32>(weights[e * 3u], weights[e * 3u + 1u], weights[e * 3u + 2u]);
    let du = value(n) - center;
    gx += w * du.x; gy += w * du.y; gz += w * du.z;
  }
  gradients[id * 3u] = vec4<f32>(gx, 0.0);
  gradients[id * 3u + 1u] = vec4<f32>(gy, 0.0);
  gradients[id * 3u + 2u] = vec4<f32>(gz, 0.0);
}
