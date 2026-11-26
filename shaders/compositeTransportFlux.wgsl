struct Params { counts: vec4<u32>, time: vec4<f32>, inflow: vec4<f32>, body: vec4<f32> };
struct Cell { offset: u32, count: u32, flags: u32, level: u32, diagonal: f32, inverse: f32, volume: f32, dx: f32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> currentFlux: array<f32>;
@group(0) @binding(3) var<storage, read> previousFlux: array<f32>;
@group(0) @binding(4) var<storage, read_write> transportFlux: array<f32>;
@group(0) @binding(5) var<storage, read_write> control: array<atomic<u32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  let cell = cells[id];
  var outgoing = 0.0;
  for (var e = cell.offset; e < cell.offset + cell.count; e++) {
    // A linear combination of two projected face fields retains their
    // divergence and equal/opposite subface pairing, including 2:1 faces.
    let flux = currentFlux[e] + params.time.y * (currentFlux[e] - previousFlux[e]);
    transportFlux[e] = flux;
    outgoing += max(flux, 0.0);
  }
  let courant = params.time.x * outgoing / cell.volume;
  if (!(courant >= 0.0 && courant < 1e20)) { atomicStore(&control[1], 1u); return; }
  atomicMax(&control[0], bitcast<u32>(courant));
}
