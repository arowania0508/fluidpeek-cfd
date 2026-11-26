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
@group(0) @binding(1) var<storage, read_write> pressure: array<f32>;
@group(0) @binding(2) var<storage, read_write> residual: array<f32>;
@group(0) @binding(3) var<storage, read_write> zField: array<f32>;
@group(0) @binding(4) var<storage, read_write> direction: array<f32>;
@group(0) @binding(5) var<storage, read> divergence: array<f32>;
@group(0) @binding(6) var<storage, read> solidMask: array<f32>;
@group(0) @binding(7) var<storage, read> signedDistance: array<f32>;
@group(0) @binding(8) var<storage, read> state: PcgState;

fn idx(cell: vec3<u32>) -> u32 {
  return cell.x + params.grid.x * (cell.y + params.grid.y * cell.z);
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

fn wideNeighbor(
  nearCell: vec3<u32>,
  farCell: vec3<u32>,
  centerId: u32,
  centerFraction: f32,
  dx: f32,
) -> vec2<f32> {
  let nearId = idx(nearCell);
  let farId = idx(farCell);
  if (farId == centerId || solidMask[nearId] < 0.5 || solidMask[farId] < 0.5) {
    return vec2<f32>(0.0);
  }
  let weight = min(
    centerFraction,
    min(fluidFraction(signedDistance[nearId], dx), fluidFraction(signedDistance[farId], dx))
  );
  return vec2<f32>(weight * pressure[farId], weight);
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid >= params.grid.xyz) || state.counters.w == 0u) {
    return;
  }
  let id = idx(gid);
  if (fixedHalo(gid) || solidMask[id] < 0.5) {
    residual[id] = 0.0;
    zField[id] = 0.0;
    direction[id] = 0.0;
    return;
  }
  if (pressureOutlet(gid)) {
    pressure[id] = 0.0;
    residual[id] = 0.0;
    zField[id] = 0.0;
    direction[id] = 0.0;
    return;
  }

  let i = i32(gid.x);
  let j = i32(gid.y);
  let k = i32(gid.z);
  let dx = max(params.numbers.y, 1e-9);
  let centerFraction = fluidFraction(signedDistance[id], dx);
  var sum = 0.0;
  var count = 0.0;
  var n = wideNeighbor(clampCell(i - 1, j, k), clampCell(i - 2, j, k), id, centerFraction, dx);
  sum += n.x; count += n.y;
  n = wideNeighbor(clampCell(i + 1, j, k), clampCell(i + 2, j, k), id, centerFraction, dx);
  sum += n.x; count += n.y;
  n = wideNeighbor(clampCell(i, j - 1, k), clampCell(i, j - 2, k), id, centerFraction, dx);
  sum += n.x; count += n.y;
  n = wideNeighbor(clampCell(i, j + 1, k), clampCell(i, j + 2, k), id, centerFraction, dx);
  sum += n.x; count += n.y;
  n = wideNeighbor(clampCell(i, j, k - 1), clampCell(i, j, k - 2), id, centerFraction, dx);
  sum += n.x; count += n.y;
  n = wideNeighbor(clampCell(i, j, k + 1), clampCell(i, j, k + 2), id, centerFraction, dx);
  sum += n.x; count += n.y;

  let dt = max(params.numbers.x, 1e-6);
  let ax = (count * pressure[id] - sum) / (4.0 * dx * dx);
  let rhs = -divergence[id] * centerFraction / dt;
  let r = rhs - ax;
  let inverseDiagonal = (4.0 * dx * dx) / max(count, 0.125);
  let z = r * inverseDiagonal;
  residual[id] = r;
  zField[id] = z;
  direction[id] = z;
}
