struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> velocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> divergence: array<f32>;
@group(0) @binding(3) var<storage, read> solidMask: array<f32>;
@group(0) @binding(4) var<storage, read> signedDistance: array<f32>;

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

fn component(value: vec3<f32>, axis: u32) -> f32 {
  if (axis == 0u) {
    return value.x;
  }
  if (axis == 1u) {
    return value.y;
  }
  return value.z;
}

fn faceFlux(
  cell: vec3<u32>,
  centerId: u32,
  centerVelocity: vec3<f32>,
  centerFraction: f32,
  dx: f32,
  axis: u32,
) -> f32 {
  let neighborId = idx(cell.x, cell.y, cell.z);
  if (neighborId == centerId) {
    return centerFraction * component(centerVelocity, axis);
  }
  if (solidMask[neighborId] < 0.5) {
    return centerFraction * component(params.body.xyz, axis);
  }
  let aperture = min(centerFraction, fluidFraction(signedDistance[neighborId], dx));
  let faceVelocity = 0.5 * (centerVelocity + velocity[neighborId].xyz);
  return aperture * component(faceVelocity, axis);
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.grid.x || gid.y >= params.grid.y || gid.z >= params.grid.z) {
    return;
  }

  let id = idx(gid.x, gid.y, gid.z);
  if (fixedHalo(gid)) { divergence[id] = 0.0; return; }
  if (solidMask[id] < 0.5) {
    divergence[id] = 0.0;
    return;
  }

  let i = i32(gid.x);
  let j = i32(gid.y);
  let k = i32(gid.z);
  let dx = max(params.numbers.y, 1e-9);
  let centerVelocity = velocity[id].xyz;
  let centerFraction = fluidFraction(signedDistance[id], dx);
  let uR = faceFlux(clampCell(i + 1, j, k), id, centerVelocity, centerFraction, dx, 0u);
  let uL = faceFlux(clampCell(i - 1, j, k), id, centerVelocity, centerFraction, dx, 0u);
  let vT = faceFlux(clampCell(i, j + 1, k), id, centerVelocity, centerFraction, dx, 1u);
  let vB = faceFlux(clampCell(i, j - 1, k), id, centerVelocity, centerFraction, dx, 1u);
  let wF = faceFlux(clampCell(i, j, k + 1), id, centerVelocity, centerFraction, dx, 2u);
  let wB = faceFlux(clampCell(i, j, k - 1), id, centerVelocity, centerFraction, dx, 2u);

  divergence[id] = ((uR - uL) + (vT - vB) + (wF - wB)) /
    (max(centerFraction, 0.125) * dx);
}
