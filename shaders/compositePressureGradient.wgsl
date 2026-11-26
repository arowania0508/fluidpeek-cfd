struct CompositeParams { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct CellData { edgeOffset: u32, edgeCount: u32, flags: u32, level: u32, diagonal: f32, inverseDiagonal: f32, volume: f32, cellWidth: f32 };
struct EdgeData { neighbor: u32, metadata: u32, conductance: f32, fluxArea: f32 };
@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var<storage, read> cells: array<CellData>;
@group(0) @binding(2) var<storage, read> edges: array<EdgeData>;
@group(0) @binding(3) var<storage, read> pressure: array<f32>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> gradient: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  let cell = cells[id];
  var value = vec3<f32>(0.0);
  if ((cell.flags & 2u) != 0u) {
    for (var e = cell.edgeOffset; e < cell.edgeOffset + cell.edgeCount; e += 1u) {
      if (edges[e].neighbor == 0xffffffffu) { continue; }
      let w = vec3<f32>(weights[3u*e], weights[3u*e+1u], weights[3u*e+2u]);
      value += w * (pressure[edges[e].neighbor] - pressure[id]);
    }
  }
  gradient[id] = vec4<f32>(value, 0.0);
}
