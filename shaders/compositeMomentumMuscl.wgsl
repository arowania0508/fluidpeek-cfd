struct Params { counts: vec4<u32>, time: vec4<f32>, inflow: vec4<f32>, body: vec4<f32> };
struct Cell { offset: u32, count: u32, flags: u32, level: u32, diagonal: f32, inverse: f32, volume: f32, dx: f32 };
struct Edge { neighbor: u32, metadata: u32, weight: f32, area: f32 };
const INVALID = 0xffffffffu;
// Relative FP32 comparison budget: three products, additions and bound tests.
// No fixed velocity floor; a zero field has a zero comparison band.
const LIMITER_ROUNDOFF = 9.5367431640625e-7; // 8 * 2^-23
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> edges: array<Edge>;
@group(0) @binding(3) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> inputVelocity: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> gradients: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> faceFlux: array<f32>;
@group(0) @binding(7) var<storage, read_write> outputVelocity: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> weights: array<f32>;

fn facePosition(id: u32, edge: Edge) -> vec3<f32> {
  let axis = edge.metadata & 3u;
  if (edge.neighbor == INVALID) {
    var face = positions[id].xyz;
    face[axis] += select(-0.5, 0.5, (edge.metadata & 4u) != 0u) * cells[id].dx;
    return face;
  }
  // Both directed edges must evaluate exactly the same face state.
  let left = min(id, edge.neighbor); let right = max(id, edge.neighbor);
  var face = positions[left].xyz;
  if (cells[right].dx < cells[left].dx) { face = positions[right].xyz; }
  let direction = select(-1.0, 1.0, positions[right][axis] > positions[left][axis]);
  face[axis] = positions[left][axis] + direction * 0.5 * cells[left].dx;
  return face;
}

fn inlet(edge: Edge) -> bool {
  let axis = edge.metadata & 3u;
  let sign = select(-1.0, 1.0, (edge.metadata & 4u) != 0u);
  return ((edge.metadata >> 3u) & 3u) == 1u && sign * params.inflow[axis] < 0.0;
}

@compute @workgroup_size(256)
fn gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  let cell = cells[id]; let center = inputVelocity[id].xyz;
  var gx = vec3<f32>(0.0); var gy = gx; var gz = gx; var denominator = gx;
  var lower = center; var upper = center;
  for (var e = cell.offset; e < cell.offset + cell.count; e++) {
    let edge = edges[e]; let n = edge.neighbor;
    if (n == INVALID) {
      if (inlet(edge)) { lower = min(lower, params.inflow.xyz); upper = max(upper, params.inflow.xyz); }
      continue;
    }
    let neighbor = inputVelocity[n].xyz;
    let du = neighbor - center;
    lower = min(lower, neighbor); upper = max(upper, neighbor);
    if ((cell.flags & 2u) != 0u) {
      let w = vec3<f32>(weights[e * 3u], weights[e * 3u + 1u], weights[e * 3u + 2u]);
      gx += w * du.x; gy += w * du.y; gz += w * du.z;
    } else {
      let axis = edge.metadata & 3u;
      let distance = positions[n][axis] - positions[id][axis];
      let w = edge.weight;
      gx[axis] += w * distance * du.x;
      gy[axis] += w * distance * du.y;
      gz[axis] += w * distance * du.z;
      denominator[axis] += w * distance * distance;
    }
  }
  if ((cell.flags & 2u) == 0u) {
    gx /= max(denominator, vec3<f32>(1e-30));
    gy /= max(denominator, vec3<f32>(1e-30));
    gz /= max(denominator, vec3<f32>(1e-30));
  }
  var theta = vec3<f32>(1.0);
  for (var e = cell.offset; e < cell.offset + cell.count; e++) {
    let edge = edges[e];
    if (edge.neighbor == INVALID) { continue; }
    let delta = facePosition(id, edge) - positions[id].xyz;
    let change = vec3<f32>(dot(gx, delta), dot(gy, delta), dot(gz, delta));
    let gradientScale = vec3<f32>(dot(abs(gx), abs(delta)), dot(abs(gy), abs(delta)), dot(abs(gz), abs(delta)));
    let band = LIMITER_ROUNDOFF * max(max(abs(lower), abs(upper)), gradientScale);
    for (var a = 0u; a < 3u; a++) {
      if (change[a] > band[a]) { theta[a] = min(theta[a], (upper[a] - center[a] + band[a]) / change[a]); }
      if (change[a] < -band[a]) { theta[a] = min(theta[a], (lower[a] - center[a] - band[a]) / change[a]); }
    }
  }
  gradients[id * 3u] = vec4<f32>(gx, clamp(theta.x, 0.0, 1.0));
  gradients[id * 3u + 1u] = vec4<f32>(gy, clamp(theta.y, 0.0, 1.0));
  gradients[id * 3u + 2u] = vec4<f32>(gz, clamp(theta.z, 0.0, 1.0));
}

fn transportedValue(id: u32, edge: Edge, flux: f32) -> vec3<f32> {
  if (edge.neighbor == INVALID) {
    if (((edge.metadata >> 3u) & 3u) == 2u) { return params.body.xyz; }
    if (inlet(edge) && flux < 0.0) { return params.inflow.xyz; }
    return inputVelocity[id].xyz;
  }
  let donor = select(edge.neighbor, id, flux >= 0.0);
  let delta = facePosition(id, edge) - positions[donor].xyz;
  let gx = gradients[donor * 3u]; let gy = gradients[donor * 3u + 1u]; let gz = gradients[donor * 3u + 2u];
  return inputVelocity[donor].xyz + vec3<f32>(gx.w * dot(gx.xyz, delta), gy.w * dot(gy.xyz, delta), gz.w * dot(gz.xyz, delta));
}

fn momentumDerivative(id: u32) -> vec3<f32> {
  let cell = cells[id]; var transported = vec3<f32>(0.0);
  for (var e = cell.offset; e < cell.offset + cell.count; e++) {
    let flux = faceFlux[e];
    transported += flux * transportedValue(id, edges[e], flux);
  }
  return -transported / cell.volume;
}

@compute @workgroup_size(256)
fn euler(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  outputVelocity[id] = vec4<f32>(inputVelocity[id].xyz + params.time.x * momentumDerivative(id), 0.0);
}

@compute @workgroup_size(256)
fn heun(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  let old = outputVelocity[id].xyz;
  outputVelocity[id] = vec4<f32>(0.5 * (old + inputVelocity[id].xyz + params.time.x * momentumDerivative(id)), 0.0);
}
