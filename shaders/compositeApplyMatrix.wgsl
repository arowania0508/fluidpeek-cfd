struct CompositeParams { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct CellData { edgeOffset: u32, edgeCount: u32, flags: u32, level: u32, diagonal: f32, inverseDiagonal: f32, volume: f32, cellWidth: f32 };
struct EdgeData { neighbor: u32, metadata: u32, conductance: f32, fluxArea: f32 };
struct PcgState { scalars: vec4<f32>, tolerances: vec4<f32>, counters: vec4<u32> };

const INVALID_INDEX = 0xffffffffu;
const PRESSURE_DIRICHLET = 0x80000001u;

@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var<storage, read> cells: array<CellData>;
@group(0) @binding(2) var<storage, read> edges: array<EdgeData>;
@group(0) @binding(3) var<storage, read> xField: array<f32>;
@group(0) @binding(4) var<storage, read_write> axField: array<f32>;
@group(0) @binding(5) var<storage, read> state: PcgState;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x || state.counters.w == 0u) { return; }
  let cell = cells[id];
  if ((cell.flags & PRESSURE_DIRICHLET) != 0u) { axField[id] = 0.0; return; }
  var value = cell.diagonal * xField[id];
  let end = cell.edgeOffset + cell.edgeCount;
  for (var edgeIndex = cell.edgeOffset; edgeIndex < end; edgeIndex += 1u) {
    let edge = edges[edgeIndex];
    if (edge.neighbor != INVALID_INDEX && edge.conductance > 0.0) {
      value -= edge.conductance * xField[edge.neighbor];
    }
  }
  axField[id] = value;
}
