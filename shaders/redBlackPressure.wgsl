struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> pressure: array<f32>;
@group(0) @binding(2) var<storage, read> divergence: array<f32>;
@group(0) @binding(3) var<storage, read> solidMask: array<f32>;
@group(0) @binding(4) var<storage, read> signedDistance: array<f32>;

fn idx(i: u32, j: u32, k: u32) -> u32 {
  return i + params.grid.x * (j + params.grid.y * k);
}

fn pressureOutlet(cell: vec3<u32>) -> bool {
  let axis = params.boundary.x;
  let positive = params.boundary.y == 1u;
  if (axis == 0u) { return select(cell.x == 0u, cell.x + 1u == params.grid.x, positive); }
  if (axis == 1u) { return select(cell.y == 0u, cell.y + 1u == params.grid.y, positive); }
  return select(cell.z == 0u, cell.z + 1u == params.grid.z, positive);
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

fn weightedNeighbor(cell: vec3<u32>, centerId: u32, centerFraction: f32, dx: f32) -> vec2<f32> {
  let neighborId = idx(cell.x, cell.y, cell.z);
  if (neighborId == centerId || solidMask[neighborId] < 0.5) {
    return vec2<f32>(0.0, 0.0);
  }
  let weight = min(centerFraction, fluidFraction(signedDistance[neighborId], dx));
  return vec2<f32>(weight * pressure[neighborId], weight);
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.grid.x || gid.y >= params.grid.y || gid.z >= params.grid.z) {
    return;
  }

  let id = idx(gid.x, gid.y, gid.z);
  if (pressureOutlet(gid)) {
    pressure[id] = 0.0;
    return;
  }

  let color = (gid.x + gid.y + gid.z) & 1u;
  if (color != params.boundary.z) {
    return;
  }

  if (solidMask[id] < 0.5) {
    pressure[id] = 0.0;
    return;
  }

  let i = i32(gid.x);
  let j = i32(gid.y);
  let k = i32(gid.z);
  let center = pressure[id];
  let dt = max(params.numbers.x, 1e-6);
  let dx = max(params.numbers.y, 1e-9);
  let centerFraction = fluidFraction(signedDistance[id], dx);
  var sum = 0.0;
  var diagonal = 0.0;

  var n = weightedNeighbor(clampCell(i - 1, j, k), id, centerFraction, dx);
  sum += n.x;
  diagonal += n.y;
  n = weightedNeighbor(clampCell(i + 1, j, k), id, centerFraction, dx);
  sum += n.x;
  diagonal += n.y;
  n = weightedNeighbor(clampCell(i, j - 1, k), id, centerFraction, dx);
  sum += n.x;
  diagonal += n.y;
  n = weightedNeighbor(clampCell(i, j + 1, k), id, centerFraction, dx);
  sum += n.x;
  diagonal += n.y;
  n = weightedNeighbor(clampCell(i, j, k - 1), id, centerFraction, dx);
  sum += n.x;
  diagonal += n.y;
  n = weightedNeighbor(clampCell(i, j, k + 1), id, centerFraction, dx);
  sum += n.x;
  diagonal += n.y;

  let rhs = divergence[id] / dt;
  let gaussSeidel = (sum - rhs * dx * dx * centerFraction) / max(diagonal, 0.125);
  let omega = clamp(params.body.w, 1.0, 1.95);
  pressure[id] = center + omega * (gaussSeidel - center);
}
