struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> velocityIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> velocityOut: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> solidMask: array<f32>;
@group(0) @binding(4) var<storage, read> signedDistance: array<f32>;

fn idx(i: u32, j: u32, k: u32) -> u32 {
  return i + params.grid.x * (j + params.grid.y * k);
}

fn fixedHalo(cell: vec3<u32>) -> bool {
  let h = params.boundary.z;
  return h > 0u && (any(cell < vec3<u32>(h)) || any(cell >= params.grid.xyz - vec3<u32>(h)));
}

fn sampleSignedDistance(i: i32, j: i32, k: i32) -> f32 {
  let ci = u32(clamp(i, 0, i32(params.grid.x) - 1));
  let cj = u32(clamp(j, 0, i32(params.grid.y) - 1));
  let ck = u32(clamp(k, 0, i32(params.grid.z) - 1));
  return signedDistance[idx(ci, cj, ck)];
}

fn wallNormal(i: i32, j: i32, k: i32) -> vec3<f32> {
  let grad = vec3<f32>(
    sampleSignedDistance(i + 1, j, k) - sampleSignedDistance(i - 1, j, k),
    sampleSignedDistance(i, j + 1, k) - sampleSignedDistance(i, j - 1, k),
    sampleSignedDistance(i, j, k + 1) - sampleSignedDistance(i, j, k - 1),
  );
  let len = length(grad);
  if (len < 1e-6) {
    return vec3<f32>(0.0, 0.0, 0.0);
  }
  return grad / len;
}

fn sampleVelocity(gridPosition: vec3<f32>) -> vec3<f32> {
  let upper = vec3<f32>(
    f32(params.grid.x - 1u),
    f32(params.grid.y - 1u),
    f32(params.grid.z - 1u),
  );
  let p = clamp(gridPosition, vec3<f32>(0.0), upper);
  let lo = vec3<u32>(floor(p));
  let hi = min(lo + vec3<u32>(1u), params.grid.xyz - vec3<u32>(1u));
  let t = fract(p);

  let c000 = velocityIn[idx(lo.x, lo.y, lo.z)].xyz;
  let c100 = velocityIn[idx(hi.x, lo.y, lo.z)].xyz;
  let c010 = velocityIn[idx(lo.x, hi.y, lo.z)].xyz;
  let c110 = velocityIn[idx(hi.x, hi.y, lo.z)].xyz;
  let c001 = velocityIn[idx(lo.x, lo.y, hi.z)].xyz;
  let c101 = velocityIn[idx(hi.x, lo.y, hi.z)].xyz;
  let c011 = velocityIn[idx(lo.x, hi.y, hi.z)].xyz;
  let c111 = velocityIn[idx(hi.x, hi.y, hi.z)].xyz;
  let z0 = mix(mix(c000, c100, t.x), mix(c010, c110, t.x), t.y);
  let z1 = mix(mix(c001, c101, t.x), mix(c011, c111, t.x), t.y);
  return mix(z0, z1, t.z);
}

fn lawOfWallUPlus(yPlus: f32) -> f32 {
  if (yPlus <= 11.06) {
    return yPlus;
  }
  return log(max(9.8 * yPlus, 1.000001)) / 0.41;
}

fn equilibriumWallVelocity(
  relativeOuter: vec3<f32>,
  normal: vec3<f32>,
  targetDistance: f32,
  sampleDistance: f32,
  viscosity: f32,
) -> vec3<f32> {
  let tangent = relativeOuter - normal * dot(relativeOuter, normal);
  let outerSpeed = length(tangent);
  if (outerSpeed <= 1e-7) {
    return vec3<f32>(0.0);
  }
  let nu = max(viscosity, 1e-9);
  var frictionVelocity = sqrt(max(nu * outerSpeed / max(sampleDistance, 1e-9), 1e-12));
  for (var iteration = 0u; iteration < 4u; iteration += 1u) {
    let sampleYPlus = sampleDistance * frictionVelocity / nu;
    let estimate = outerSpeed / max(lawOfWallUPlus(sampleYPlus), 1e-4);
    frictionVelocity = mix(frictionVelocity, estimate, 0.65);
  }
  let targetYPlus = targetDistance * frictionVelocity / nu;
  let targetSpeed = min(outerSpeed, frictionVelocity * lawOfWallUPlus(targetYPlus));
  return tangent * (targetSpeed / outerSpeed);
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.grid.x || gid.y >= params.grid.y || gid.z >= params.grid.z) {
    return;
  }

  let id = idx(gid.x, gid.y, gid.z);
  if (fixedHalo(gid)) { velocityOut[id] = velocityIn[id]; return; }
  let bodyVelocity = params.body.xyz;
  let phi = signedDistance[id];
  if (solidMask[id] < 0.5 || phi <= 0.0) {
    velocityOut[id] = vec4<f32>(bodyVelocity, 0.0);
    return;
  }

  let dx = max(params.numbers.y, 1e-9);
  let sharpBand = 1.5 * dx;
  if (phi >= sharpBand) {
    velocityOut[id] = velocityIn[id];
    return;
  }

  let i = i32(gid.x);
  let j = i32(gid.y);
  let k = i32(gid.z);

  let n = wallNormal(i, j, k);
  if (dot(n, n) < 0.5) {
    velocityOut[id] = velocityIn[id];
    return;
  }

  let sampleOffset = max(1.25 * dx, 2.0 * phi);
  let sampleWallDistance = phi + sampleOffset;
  let outerVelocity = sampleVelocity(vec3<f32>(gid) + n * (sampleOffset / dx));
  let wallFraction = clamp(phi / sampleWallDistance, 0.0, 1.0);
  let sharpRelative = (outerVelocity - bodyVelocity) * wallFraction;
  let sharpTarget = bodyVelocity + sharpRelative;
  var targetVelocity = sharpTarget;
  if (params.boundary.w == 1u) {
    let wallTangent = equilibriumWallVelocity(
      outerVelocity - bodyVelocity,
      n,
      max(phi, 0.02 * dx),
      sampleWallDistance,
      params.numbers.z,
    );
    let sharpNormal = n * dot(sharpRelative, n);
    targetVelocity = bodyVelocity + sharpNormal + wallTangent;
  }
  let relax = clamp(params.numbers.w, 0.0, 1.0);
  velocityOut[id] = vec4<f32>(mix(velocityIn[id].xyz, targetVelocity, relax), 0.0);
}
