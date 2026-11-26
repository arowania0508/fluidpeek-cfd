struct CompositeParams { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct CellData { edgeOffset: u32, edgeCount: u32, flags: u32, level: u32, diagonal: f32, inverseDiagonal: f32, volume: f32, cellWidth: f32 };
struct PcgState { scalars: vec4<f32>, tolerances: vec4<f32>, counters: vec4<u32> };

const PRESSURE_DIRICHLET = 0x80000001u;

@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var<storage, read> cells: array<CellData>;
@group(0) @binding(2) var<storage, read_write> pressure: array<f32>;
@group(0) @binding(3) var<storage, read_write> residual: array<f32>;
@group(0) @binding(4) var<storage, read_write> zField: array<f32>;
@group(0) @binding(5) var<storage, read> direction: array<f32>;
@group(0) @binding(6) var<storage, read> apField: array<f32>;
@group(0) @binding(7) var<storage, read> state: PcgState;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x || state.counters.w == 0u) { return; }
  let cell = cells[id];
  if ((cell.flags & PRESSURE_DIRICHLET) != 0u) {
    pressure[id] = 0.0;
    residual[id] = 0.0;
    zField[id] = 0.0;
    return;
  }
  let r = residual[id] - state.scalars.x * apField[id];
  pressure[id] += state.scalars.x * direction[id];
  residual[id] = r;
  zField[id] = r * cell.inverseDiagonal;
}
