struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

struct TurbulenceParams { model: vec4<u32>, constants: vec4<f32>, rans: vec4<f32> };

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> velocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> solidMask: array<f32>;
@group(0) @binding(3) var<uniform> turbulence: TurbulenceParams;

fn idx(i: u32, j: u32, k: u32) -> u32 {
  return i + params.grid.x * (j + params.grid.y * k);
}

fn fixedHalo(cell: vec3<u32>) -> bool {
  let h = params.boundary.z;
  return h > 0u && (any(cell < vec3<u32>(h)) || any(cell >= params.grid.xyz - vec3<u32>(h)));
}

fn isInlet(i: u32, j: u32, k: u32) -> bool {
  let axis = params.boundary.x;
  let positive = params.boundary.y == 1u;
  if (axis == 0u) {
    return (positive && i == 0u) || (!positive && i == params.grid.x - 1u);
  }
  if (axis == 1u) {
    return (positive && j == 0u) || (!positive && j == params.grid.y - 1u);
  }
  return (positive && k == 0u) || (!positive && k == params.grid.z - 1u);
}

fn isOutlet(i: u32, j: u32, k: u32) -> bool {
  let axis = params.boundary.x;
  let positive = params.boundary.y == 1u;
  if (axis == 0u) {
    return (positive && i == params.grid.x - 1u) || (!positive && i == 0u);
  }
  if (axis == 1u) {
    return (positive && j == params.grid.y - 1u) || (!positive && j == 0u);
  }
  return (positive && k == params.grid.z - 1u) || (!positive && k == 0u);
}

fn isGround(i: u32, j: u32, k: u32) -> bool {
  let face = u32(max(params.inflow.w, 0.0) + 0.5);
  if (face == 1u) { return i == 0u; }
  if (face == 2u) { return i == params.grid.x - 1u; }
  if (face == 3u) { return j == 0u; }
  if (face == 4u) { return j == params.grid.y - 1u; }
  if (face == 5u) { return k == 0u; }
  if (face == 6u) { return k == params.grid.z - 1u; }
  return false;
}

fn outletNeighbor(i: u32, j: u32, k: u32) -> u32 {
  let axis = params.boundary.x;
  let positive = params.boundary.y == 1u;
  if (axis == 0u) {
    let ni = select(1u, params.grid.x - 2u, positive);
    return idx(ni, j, k);
  }
  if (axis == 1u) {
    let nj = select(1u, params.grid.y - 2u, positive);
    return idx(i, nj, k);
  }
  let nk = select(1u, params.grid.z - 2u, positive);
  return idx(i, j, nk);
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.grid.x || gid.y >= params.grid.y || gid.z >= params.grid.z) {
    return;
  }

  let id = idx(gid.x, gid.y, gid.z);
  if (fixedHalo(gid)) { return; }
  if (solidMask[id] < 0.5) {
    velocity[id] = vec4<f32>(params.body.xyz, 0.0);
    return;
  }

  // Composite FVM imposes no-slip at the physical face through reflected samples,
  // not at this first fluid-cell centre. Keep the legacy standalone convention.
  if (turbulence.model.z == 0u && isGround(gid.x, gid.y, gid.z)) {
    velocity[id] = vec4<f32>(0.0);
    return;
  }

  if (isInlet(gid.x, gid.y, gid.z)) {
    velocity[id] = vec4<f32>(params.inflow.xyz, 0.0);
    return;
  }

  if (isOutlet(gid.x, gid.y, gid.z)) {
    velocity[id] = velocity[outletNeighbor(gid.x, gid.y, gid.z)];
    return;
  }

  var v = velocity[id].xyz;
  let groundAxis = (turbulence.model.z + 1u) / 2u;
  let physicalGround = turbulence.model.z > 0u && isGround(gid.x, gid.y, gid.z);
  if ((gid.x == 0u || gid.x == params.grid.x - 1u) && !(physicalGround && groundAxis == 1u)) {
    v.x = 0.0;
  }
  if ((gid.y == 0u || gid.y == params.grid.y - 1u) && !(physicalGround && groundAxis == 2u)) {
    v.y = 0.0;
  }
  if ((gid.z == 0u || gid.z == params.grid.z - 1u) && !(physicalGround && groundAxis == 3u)) {
    v.z = 0.0;
  }
  velocity[id] = vec4<f32>(v, 0.0);
}
