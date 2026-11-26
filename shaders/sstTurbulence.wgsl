struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

struct TurbulenceParams {
  model: vec4<u32>,
  constants: vec4<f32>,
  rans: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> velocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> srcTurbulence: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dstTurbulence: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> solidMask: array<f32>;
@group(0) @binding(5) var<storage, read> wallDistanceField: array<f32>;
@group(0) @binding(6) var<uniform> turbulence: TurbulenceParams;

const SST_BETA_1: f32 = 0.075;
const SST_BETA_2: f32 = 0.0828;
const SST_GAMMA_1: f32 = 0.5555556;
const SST_GAMMA_2: f32 = 0.44;
const SST_SIGMA_K_1: f32 = 0.85;
const SST_SIGMA_K_2: f32 = 1.0;
const SST_SIGMA_W_1: f32 = 0.5;
const SST_SIGMA_W_2: f32 = 0.856;

fn idx(cell: vec3<u32>) -> u32 {
  return cell.x + params.grid.x * (cell.y + params.grid.y * cell.z);
}

fn clampCell(cell: vec3<i32>) -> vec3<u32> {
  return vec3<u32>(
    u32(clamp(cell.x, 0, i32(params.grid.x) - 1)),
    u32(clamp(cell.y, 0, i32(params.grid.y) - 1)),
    u32(clamp(cell.z, 0, i32(params.grid.z) - 1)),
  );
}

fn fixedHalo(cell: vec3<u32>) -> bool {
  let halo = params.boundary.z;
  return halo > 0u && (any(cell < vec3<u32>(halo)) || any(cell >= params.grid.xyz - vec3<u32>(halo)));
}

fn isInlet(cell: vec3<u32>) -> bool {
  let axis = params.boundary.x;
  let positive = params.boundary.y == 1u;
  if (axis == 0u) { return select(cell.x + 1u == params.grid.x, cell.x == 0u, positive); }
  if (axis == 1u) { return select(cell.y + 1u == params.grid.y, cell.y == 0u, positive); }
  return select(cell.z + 1u == params.grid.z, cell.z == 0u, positive);
}

fn groundDistance(cell: vec3<u32>, dx: f32) -> f32 {
  let face = u32(max(params.inflow.w, 0.0) + 0.5);
  // Signed storage-boundary distance to the common domain Ground, in cell units.
  let offset = turbulence.rans.w;
  if (face == 1u) { return (offset + f32(cell.x) + 0.5) * dx; }
  if (face == 2u) { return (offset + f32(params.grid.x - cell.x) - 0.5) * dx; }
  if (face == 3u) { return (offset + f32(cell.y) + 0.5) * dx; }
  if (face == 4u) { return (offset + f32(params.grid.y - cell.y) - 0.5) * dx; }
  if (face == 5u) { return (offset + f32(cell.z) + 0.5) * dx; }
  if (face == 6u) { return (offset + f32(params.grid.z - cell.z) - 0.5) * dx; }
  return 1e30;
}

fn isGround(cell: vec3<u32>) -> bool {
  return groundDistance(cell, 1.0) <= 0.5;
}

fn inletState() -> vec2<f32> {
  let inletSpeed = max(length(params.inflow.xyz), 1e-6);
  let intensity = clamp(turbulence.constants.w, 0.0001, 0.5);
  let inletK = max(1.5 * intensity * intensity * inletSpeed * inletSpeed, 1e-12);
  let lengthScale = max(turbulence.rans.x, params.numbers.y);
  let betaStar = max(turbulence.rans.y, 1e-4);
  let inletOmega = max(sqrt(inletK) / (pow(betaStar, 0.25) * lengthScale), 1e-6);
  return vec2<f32>(inletK, inletOmega);
}

fn fluidState(cell: vec3<u32>) -> vec2<f32> {
  let id = idx(cell);
  let state = srcTurbulence[id].xy;
  if (solidMask[id] < 0.5 || isGround(cell)) {
    let nu = max(params.numbers.z, 1e-12);
    let dx = max(params.numbers.y, 1e-9);
    let distance = max(min(abs(wallDistanceField[id]), groundDistance(cell, dx)), 0.5 * dx);
    let wallOmega = min(60.0 * nu / (SST_BETA_1 * distance * distance), 1e9);
    return vec2<f32>(0.0, wallOmega);
  }
  return vec2<f32>(max(state.x, 1e-12), max(state.y, 1e-6));
}

fn groundCell(raw: vec3<i32>) -> vec4<i32> {
  var cell = raw;
  var sign = 1;
  let face = turbulence.model.z;
  if (face > 0u) {
    let axis = (face - 1u) / 2u;
    let positive = (face & 1u) == 0u;
    let plane = select(-turbulence.rans.w, f32(params.grid[axis]) + turbulence.rans.w, positive);
    let distance = select(f32(cell[axis]) + 0.5 - plane, plane - f32(cell[axis]) - 0.5, positive);
    if (distance < 0.0) {
      cell[axis] = i32(round(2.0 * plane - f32(cell[axis]) - 1.0));
      sign = -1;
    }
  }
  return vec4<i32>(cell, sign);
}

fn velocityAt(raw: vec3<i32>) -> vec3<f32> {
  let reflected = groundCell(raw);
  let cell = clampCell(reflected.xyz);
  let id = idx(cell);
  if (solidMask[id] < 0.5) { return params.body.xyz; }
  return f32(reflected.w) * velocity[id].xyz;
}

fn velocityGradient(cell: vec3<i32>) -> mat3x3<f32> {
  let inv = 0.5 / max(params.numbers.y, 1e-9);
  let dx = (velocityAt(cell + vec3<i32>(1, 0, 0)) - velocityAt(cell - vec3<i32>(1, 0, 0))) * inv;
  let dy = (velocityAt(cell + vec3<i32>(0, 1, 0)) - velocityAt(cell - vec3<i32>(0, 1, 0))) * inv;
  let dz = (velocityAt(cell + vec3<i32>(0, 0, 1)) - velocityAt(cell - vec3<i32>(0, 0, 1))) * inv;
  return mat3x3<f32>(dx, dy, dz);
}

fn strainMagnitude(gradient: mat3x3<f32>) -> f32 {
  let sxx = gradient[0].x;
  let syy = gradient[1].y;
  let szz = gradient[2].z;
  let sxy = 0.5 * (gradient[1].x + gradient[0].y);
  let sxz = 0.5 * (gradient[2].x + gradient[0].z);
  let syz = 0.5 * (gradient[2].y + gradient[1].z);
  let sij2 = sxx * sxx + syy * syy + szz * szz + 2.0 * (sxy * sxy + sxz * sxz + syz * syz);
  return sqrt(max(2.0 * sij2, 0.0));
}

fn upwindDerivative(center: f32, negative: f32, positive: f32, speed: f32, dx: f32) -> f32 {
  return select((positive - center) / dx, (center - negative) / dx, speed >= 0.0);
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.grid.x || gid.y >= params.grid.y || gid.z >= params.grid.z) { return; }
  let id = idx(gid);
  if (fixedHalo(gid)) { dstTurbulence[id] = srcTurbulence[id]; return; }

  let nu = max(params.numbers.z, 1e-12);
  let dx = max(params.numbers.y, 1e-9);
  let dt = max(params.numbers.x, 1e-9);
  let betaStar = max(turbulence.rans.y, 1e-4);
  let a1 = max(turbulence.rans.z, 1e-4);
  let maxRatio = max(turbulence.constants.z, 1.0);
  let inlet = inletState();
  let wallDistance = max(min(abs(wallDistanceField[id]), groundDistance(gid, dx)), 0.5 * dx);
  let wallOmega = min(60.0 * nu / (SST_BETA_1 * wallDistance * wallDistance), 1e9);

  if (solidMask[id] < 0.5) {
    dstTurbulence[id] = vec4<f32>(0.0, wallOmega, 0.0, 1.0);
    return;
  }
  if (isGround(gid)) {
    dstTurbulence[id] = vec4<f32>(0.0, wallOmega, 0.0, 1.0);
    return;
  }
  if (isInlet(gid)) {
    dstTurbulence[id] = vec4<f32>(inlet.x, inlet.y, min(inlet.x / inlet.y, maxRatio * nu), 1.0);
    return;
  }

  let cell = vec3<i32>(gid);
  let xm = fluidState(clampCell(cell + vec3<i32>(-1, 0, 0)));
  let xp = fluidState(clampCell(cell + vec3<i32>(1, 0, 0)));
  let ym = fluidState(clampCell(cell + vec3<i32>(0, -1, 0)));
  let yp = fluidState(clampCell(cell + vec3<i32>(0, 1, 0)));
  let zm = fluidState(clampCell(cell + vec3<i32>(0, 0, -1)));
  let zp = fluidState(clampCell(cell + vec3<i32>(0, 0, 1)));
  let center = fluidState(gid);
  let k = max(center.x, 1e-12);
  let omega = max(center.y, 1e-6);
  let localVelocity = velocity[id].xyz;

  let gradK = vec3<f32>(xp.x - xm.x, yp.x - ym.x, zp.x - zm.x) * (0.5 / dx);
  let gradOmega = vec3<f32>(xp.y - xm.y, yp.y - ym.y, zp.y - zm.y) * (0.5 / dx);
  let crossDiffusionDenominator = max(2.0 * SST_SIGMA_W_2 * dot(gradK, gradOmega) / omega, 1e-10);
  let arg1 = min(
    max(sqrt(k) / (betaStar * omega * wallDistance), 500.0 * nu / (wallDistance * wallDistance * omega)),
    4.0 * SST_SIGMA_W_2 * k / (crossDiffusionDenominator * wallDistance * wallDistance),
  );
  // tanh(16) rounds to 1 in FP32; avoid overflow in driver tanh expansions.
  var f1: f32;
  if (arg1 >= 2.0) { f1 = 1.0; }
  else { f1 = tanh(pow(clamp(arg1, 0.0, 1e3), 4.0)); }
  let arg2 = max(2.0 * sqrt(k) / (betaStar * omega * wallDistance), 500.0 * nu / (wallDistance * wallDistance * omega));
  var f2: f32;
  if (arg2 >= 4.0) { f2 = 1.0; }
  else { f2 = tanh(pow(clamp(arg2, 0.0, 1e3), 2.0)); }
  let strain = strainMagnitude(velocityGradient(cell));
  let nuT = min(a1 * k / max(max(a1 * omega, strain * f2), 1e-9), maxRatio * nu);

  let sigmaK = mix(SST_SIGMA_K_2, SST_SIGMA_K_1, f1);
  let sigmaOmega = mix(SST_SIGMA_W_2, SST_SIGMA_W_1, f1);
  let beta = mix(SST_BETA_2, SST_BETA_1, f1);
  let gamma = mix(SST_GAMMA_2, SST_GAMMA_1, f1);
  let lapK = (xm.x + xp.x + ym.x + yp.x + zm.x + zp.x - 6.0 * k) / (dx * dx);
  let lapOmega = (xm.y + xp.y + ym.y + yp.y + zm.y + zp.y - 6.0 * omega) / (dx * dx);
  let convectionK =
    localVelocity.x * upwindDerivative(k, xm.x, xp.x, localVelocity.x, dx) +
    localVelocity.y * upwindDerivative(k, ym.x, yp.x, localVelocity.y, dx) +
    localVelocity.z * upwindDerivative(k, zm.x, zp.x, localVelocity.z, dx);
  let convectionOmega =
    localVelocity.x * upwindDerivative(omega, xm.y, xp.y, localVelocity.x, dx) +
    localVelocity.y * upwindDerivative(omega, ym.y, yp.y, localVelocity.y, dx) +
    localVelocity.z * upwindDerivative(omega, zm.y, zp.y, localVelocity.z, dx);
  let productionK = min(nuT * strain * strain, 10.0 * betaStar * k * omega);
  let crossDiffusion = (1.0 - f1) * 2.0 * SST_SIGMA_W_2 * dot(gradK, gradOmega) / omega;
  let rateK = -convectionK + productionK - betaStar * k * omega + (nu + sigmaK * nuT) * lapK;
  let rateOmega = -convectionOmega + gamma * strain * strain - beta * omega * omega +
    (nu + sigmaOmega * nuT) * lapOmega + crossDiffusion;

  let deltaK = clamp(dt * rateK, -0.65 * k, 0.65 * max(k, inlet.x));
  let deltaOmega = clamp(dt * rateOmega, -0.65 * omega, 0.65 * max(omega, inlet.y));
  let nextK = max(k + deltaK, 1e-12);
  var nextOmega = max(omega + deltaOmega, 1e-6);
  if (wallDistance <= 1.5 * dx) { nextOmega = max(nextOmega, wallOmega); }
  let nextNuT = min(a1 * nextK / max(max(a1 * nextOmega, strain * f2), 1e-9), maxRatio * nu);
  dstTurbulence[id] = vec4<f32>(nextK, nextOmega, nextNuT, f1);
}
