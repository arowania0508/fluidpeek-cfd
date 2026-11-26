struct Params { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct Cell { offset: u32, count: u32, flags: u32, level: u32, diagonal: f32, inverse: f32, volume: f32, dx: f32 };
struct Edge { neighbor: u32, metadata: u32, weight: f32, area: f32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> edges: array<Edge>;
@group(0) @binding(3) var<storage, read> velocity: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(5) var<storage, read_write> faceFlux: array<f32>;
@group(0) @binding(6) var<storage, read> previous: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> gradients: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> positions: array<vec4<f32>>;
fn value(id: u32, axis: u32) -> f32 {
  if (params.counts.w != 0u) { return velocity[id][axis] - previous[id][axis]; }
  return velocity[id][axis];
}
fn interiorValue(id: u32, n: u32, axis: u32) -> f32 {
  // Equal averaging is valid only for equal widths. At a 2:1 subface the
  // centres also differ tangentially: reconstruct at the shared subface first.
  let a = min(id, n); let b = max(id, n);
  if (cells[a].level == cells[b].level) { return 0.5 * (value(a, axis) + value(b, axis)); }
  var fine = a;
  if (cells[b].dx < cells[a].dx) { fine = b; }
  var da = positions[fine].xyz - positions[a].xyz;
  var db = positions[fine].xyz - positions[b].xyz;
  da[axis] = 0.0; db[axis] = 0.0;
  let ua = value(a, axis) + dot(gradients[a * 3u + axis].xyz, da);
  let ub = value(b, axis) + dot(gradients[b * 3u + axis].xyz, db);
  return (cells[b].dx * ua + cells[a].dx * ub) / (cells[a].dx + cells[b].dx);
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  let cell = cells[id]; var net = 0.0;
  for (var e = cell.offset; e < cell.offset + cell.count; e++) {
    let edge = edges[e]; let axis = edge.metadata & 3u; let kind = (edge.metadata >> 3u) & 3u;
    let sign = select(-1.0, 1.0, (edge.metadata & 4u) != 0u);
    var u = value(id, axis);
    if (kind == 0u && edge.neighbor != 0xffffffffu) { u = interiorValue(id, edge.neighbor, axis); }
    var flux = sign * edge.area * u;
    if (params.counts.w != 0u) { flux += faceFlux[e]; }
    if (kind == 2u) { flux = sign * edge.area * params.body[axis]; }
    if (kind == 1u && params.padding.w > 0.5) {
      if (axis != u32(params.padding.x)) { flux = 0.0; }
      else if (sign * params.padding.y < 0.0) { flux = sign * edge.area * velocity[id][axis]; }
    }
    faceFlux[e] = flux; net += flux;
  }
  rhs[id] = select(-net / max(params.numbers.x, 1e-8), 0.0, (cell.flags & 1u) != 0u);
}
