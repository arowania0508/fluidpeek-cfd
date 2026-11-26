struct CompositeParams { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct CellData { edgeOffset: u32, edgeCount: u32, flags: u32, level: u32, diagonal: f32, inverseDiagonal: f32, volume: f32, cellWidth: f32 };
struct EdgeData { neighbor: u32, metadata: u32, conductance: f32, fluxArea: f32 };
@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var<storage, read> cells: array<CellData>;
@group(0) @binding(2) var<storage, read> edges: array<EdgeData>;
@group(0) @binding(3) var<storage, read> gradient: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> baseRhs: array<f32>;
@group(0) @binding(6) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(7) var<storage, read_write> correction: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  let cell = cells[id];
  var sum = 0.0;
  for (var e = cell.edgeOffset; e < cell.edgeOffset + cell.edgeCount; e += 1u) {
    let edge = edges[e];
    var value = 0.0;
    if (edge.neighbor != 0xffffffffu && cells[edge.neighbor].level != cell.level) {
      var tangent = positions[edge.neighbor].xyz - positions[id].xyz;
      tangent[edge.metadata & 3u] = 0.0;
      let faceGradient = 0.5 * (gradient[id].xyz + gradient[edge.neighbor].xyz);
      value = -edge.conductance * dot(faceGradient, tangent);
    }
    correction[e] = value;
    sum += value;
  }
  // The very same frozen correction is used by the final velocity projection.
  rhs[id] = select(baseRhs[id] + sum, 0.0, (cell.flags & 1u) != 0u);
}
