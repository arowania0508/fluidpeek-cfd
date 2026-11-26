struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

struct PcgState {
  scalars: vec4<f32>,
  tolerances: vec4<f32>,
  counters: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> zField: array<f32>;
@group(0) @binding(2) var<storage, read_write> direction: array<f32>;
@group(0) @binding(3) var<storage, read> solidMask: array<f32>;
@group(0) @binding(4) var<storage, read> state: PcgState;

fn idx(i: u32, j: u32, k: u32) -> u32 {
  return i + params.grid.x * (j + params.grid.y * k);
}

fn fixedHalo(cell: vec3<u32>) -> bool {
  let h = params.boundary.z;
  return h > 0u && (any(cell < vec3<u32>(h)) || any(cell >= params.grid.xyz - vec3<u32>(h)));
}

fn pressureOutlet(cell: vec3<u32>) -> bool {
  if (params.boundary.z > 0u) { return false; }
  let axis = params.boundary.x;
  let positive = params.boundary.y == 1u;
  if (axis == 0u) { return select(cell.x == 0u, cell.x + 1u == params.grid.x, positive); }
  if (axis == 1u) { return select(cell.y == 0u, cell.y + 1u == params.grid.y, positive); }
  return select(cell.z == 0u, cell.z + 1u == params.grid.z, positive);
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.grid.x || gid.y >= params.grid.y || gid.z >= params.grid.z) {
    return;
  }


  if (state.counters.w == 0u) {
    return;
  }

  let id = idx(gid.x, gid.y, gid.z);
  if (fixedHalo(gid)) { direction[id] = 0.0; return; }
  if (pressureOutlet(gid)) { direction[id] = 0.0; return; }
  if (solidMask[id] < 0.5) {
    direction[id] = 0.0;
    return;
  }

  direction[id] = zField[id] + state.scalars.y * direction[id];
}
