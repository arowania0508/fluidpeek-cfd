struct Params { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct Cell { offset: u32, count: u32, flags: u32, level: u32, diagonal: f32, inverse: f32, volume: f32, dx: f32 };
struct Edge { neighbor: u32, metadata: u32, weight: f32, area: f32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> edges: array<Edge>;
@group(0) @binding(3) var<storage, read> pressure: array<f32>;
@group(0) @binding(4) var<storage, read_write> velocity: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> faceFlux: array<f32>;
@group(0) @binding(6) var<storage, read> correction: array<f32>;
@group(0) @binding(7) var<storage, read> gradient: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> positions: array<vec4<f32>>;

fn sharedFacePressure(id: u32, neighbor: u32, axis: u32) -> f32 {
  // Canonical evaluation order gives both directed copies exactly the same
  // pressure, including the tangential coarse-to-fine displacement.
  let left = min(id, neighbor);
  let right = max(id, neighbor);
  let a = cells[left]; let b = cells[right];
  var face = positions[left].xyz;
  if (b.dx < a.dx) { face = positions[right].xyz; }
  var da = face - positions[left].xyz;
  var db = face - positions[right].xyz;
  da[axis] = 0.0; db[axis] = 0.0;
  let pa = pressure[left] + dot(gradient[left].xyz, da);
  let pb = pressure[right] + dot(gradient[right].xyz, db);
  return (b.dx * pa + a.dx * pb) / (a.dx + b.dx);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  let cell = cells[id];
  var impulse = vec3<f32>(0.0);
  for (var e = cell.offset; e < cell.offset + cell.count; e++) {
    let edge = edges[e];
    if (edge.weight <= 0.0) { continue; }
    let axis = edge.metadata & 3u;
    let sign = select(-1.0, 1.0, (edge.metadata & 4u) != 0u);
    // The pressure operator and corrected face flux are unchanged.
    var neighborPressure = 0.0;
    var pf = 0.0;
    if (edge.neighbor != 0xffffffffu) {
      neighborPressure = pressure[edge.neighbor];
      pf = sharedFacePressure(id, edge.neighbor, axis);
    }
    faceFlux[e] -= params.numbers.x *
      (edge.weight * (neighborPressure - pressure[id]) + correction[e]);
    // p(id) subtracts the aperture-closure pressure. It vanishes on closed
    // Cartesian cells; near SDF walls it is an explicit wall-pressure force,
    // not an artificial mass flux or a global momentum renormalization.
    impulse[axis] -= sign * edge.area * (pf - pressure[id]);
  }
  velocity[id] = vec4<f32>(velocity[id].xyz + params.numbers.x * impulse / cell.volume, 0.0);
}
