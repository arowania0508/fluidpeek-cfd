struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> pressure: array<f32>;
@group(0) @binding(2) var<storage, read> velocityIn: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> velocityOut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> solidMask: array<f32>;
@group(0) @binding(5) var<storage, read> signedDistance: array<f32>;

fn idx(i: u32, j: u32, k: u32) -> u32 {
  return i + params.grid.x * (j + params.grid.y * k);
}

fn fixedHalo(cell: vec3<u32>) -> bool {
  let h = params.boundary.z;
  return h > 0u && (any(cell < vec3<u32>(h)) || any(cell >= params.grid.xyz - vec3<u32>(h)));
}

fn clampCell(i: i32, j: i32, k: i32) -> vec3<u32> {
  return vec3<u32>(
    u32(clamp(i, 0, i32(params.grid.x) - 1)),
    u32(clamp(j, 0, i32(params.grid.y) - 1)),
    u32(clamp(k, 0, i32(params.grid.z) - 1)),
  );
}

fn fluidFraction(phi: f32, dx: f32) -> f32 {
  let halfDiagonal = 0.8660254 * dx;
  let t = clamp(0.5 + phi / (2.0 * halfDiagonal), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

fn pressureDifference(
  cell: vec3<u32>,
  centerId: u32,
  centerPressure: f32,
  centerFraction: f32,
  dx: f32,
) -> vec2<f32> {
  let neighborId = idx(cell.x, cell.y, cell.z);
  if (neighborId == centerId || solidMask[neighborId] < 0.5) {
    return vec2<f32>(0.0, 0.0);
  }
  let weight = min(centerFraction, fluidFraction(signedDistance[neighborId], dx));
  return vec2<f32>(weight * (pressure[neighborId] - centerPressure), weight);
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.grid.x || gid.y >= params.grid.y || gid.z >= params.grid.z) {
    return;
  }

  let id = idx(gid.x, gid.y, gid.z);
  if (fixedHalo(gid)) { velocityOut[id] = velocityIn[id]; return; }
  if (solidMask[id] < 0.5) {
    velocityOut[id] = vec4<f32>(params.body.xyz, 0.0);
    return;
  }

  let i = i32(gid.x);
  let j = i32(gid.y);
  let k = i32(gid.z);
  let centerPressure = pressure[id];
  let dt = max(params.numbers.x, 1e-6);
  let dx = max(params.numbers.y, 1e-9);
  let centerFraction = fluidFraction(signedDistance[id], dx);
  let pR = pressureDifference(clampCell(i + 1, j, k), id, centerPressure, centerFraction, dx);
  let pL = pressureDifference(clampCell(i - 1, j, k), id, centerPressure, centerFraction, dx);
  let pT = pressureDifference(clampCell(i, j + 1, k), id, centerPressure, centerFraction, dx);
  let pB = pressureDifference(clampCell(i, j - 1, k), id, centerPressure, centerFraction, dx);
  let pF = pressureDifference(clampCell(i, j, k + 1), id, centerPressure, centerFraction, dx);
  let pBack = pressureDifference(clampCell(i, j, k - 1), id, centerPressure, centerFraction, dx);
  let grad = vec3<f32>(
    (pR.x - pL.x) / max(pR.y + pL.y, 0.125),
    (pT.x - pB.x) / max(pT.y + pB.y, 0.125),
    (pF.x - pBack.x) / max(pF.y + pBack.y, 0.125),
  ) / dx;
  velocityOut[id] = vec4<f32>(velocityIn[id].xyz - dt * grad, 0.0);
}
