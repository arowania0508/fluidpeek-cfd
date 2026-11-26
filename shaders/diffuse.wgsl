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
@group(0) @binding(1) var<storage, read> srcVelocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dstVelocity: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> solidMask: array<f32>;
@group(0) @binding(4) var<uniform> turbulence: TurbulenceParams;
@group(0) @binding(5) var<storage, read> turbulenceState: array<vec4<f32>>;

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

fn diffusionCell(raw: vec3<i32>) -> vec4<i32> {
  let reflected = groundCell(raw);
  var mapped = reflected.xyz;
  var odd = select(0, 7, reflected.w < 0);
  let halo = i32(params.boundary.z);
  // Physical slip ghosts use the CURRENT advection output, not a frozen halo
  // from t^n. Tangential values are even, normal values odd about the face.
  // Internal AMR interfaces retain their existing halo treatment.
  for (var axis = 0u; axis < 3u; axis = axis + 1u) {
    let hi = i32(params.grid[axis]) - halo;
    if ((turbulence.model.w & (1u << (2u * axis))) != 0u && mapped[axis] < halo) {
      mapped[axis] = 2 * halo - 1 - mapped[axis];
      odd = odd ^ (1 << axis);
    } else if ((turbulence.model.w & (1u << (2u * axis + 1u))) != 0u && mapped[axis] >= hi) {
      mapped[axis] = 2 * hi - 1 - mapped[axis];
      odd = odd ^ (1 << axis);
    }
  }
  return vec4<i32>(mapped, odd);
}

fn diffusionParity(odd: i32) -> vec3<f32> {
  return vec3<f32>(select(1.0, -1.0, (odd & 1) != 0), select(1.0, -1.0, (odd & 2) != 0), select(1.0, -1.0, (odd & 4) != 0));
}

fn sample(raw: vec3<i32>) -> vec3<f32> {
  let mapped = diffusionCell(raw);
  let cell = clampCell(mapped.x, mapped.y, mapped.z);
  let id = idx(cell.x, cell.y, cell.z);
  if (solidMask[id] < 0.5) {
    return params.body.xyz;
  }
  return diffusionParity(mapped.w) * srcVelocity[id].xyz;
}

fn velocity_gradient(cell: vec3<i32>) -> mat3x3<f32> {
  let inv = 0.5 / max(params.numbers.y, 1e-9);
  let dx = (sample(cell + vec3<i32>(1, 0, 0)) - sample(cell - vec3<i32>(1, 0, 0))) * inv;
  let dy = (sample(cell + vec3<i32>(0, 1, 0)) - sample(cell - vec3<i32>(0, 1, 0))) * inv;
  let dz = (sample(cell + vec3<i32>(0, 0, 1)) - sample(cell - vec3<i32>(0, 0, 1))) * inv;
  return mat3x3<f32>(dx, dy, dz);
}

fn strain_norm(gradient: mat3x3<f32>) -> f32 {
  let sxx = gradient[0].x;
  let syy = gradient[1].y;
  let szz = gradient[2].z;
  let sxy = 0.5 * (gradient[1].x + gradient[0].y);
  let sxz = 0.5 * (gradient[2].x + gradient[0].z);
  let syz = 0.5 * (gradient[2].y + gradient[1].z);
  let sij2 = sxx * sxx + syy * syy + szz * szz + 2.0 * (sxy * sxy + sxz * sxz + syz * syz);
  return sqrt(max(2.0 * sij2, 0.0));
}

fn wale_viscosity(gradient: mat3x3<f32>, filter_width: f32, coefficient: f32) -> f32 {
  let g00 = gradient[0].x; let g01 = gradient[1].x; let g02 = gradient[2].x;
  let g10 = gradient[0].y; let g11 = gradient[1].y; let g12 = gradient[2].y;
  let g20 = gradient[0].z; let g21 = gradient[1].z; let g22 = gradient[2].z;
  let a00 = g00*g00 + g01*g10 + g02*g20;
  let a01 = g00*g01 + g01*g11 + g02*g21;
  let a02 = g00*g02 + g01*g12 + g02*g22;
  let a10 = g10*g00 + g11*g10 + g12*g20;
  let a11 = g10*g01 + g11*g11 + g12*g21;
  let a12 = g10*g02 + g11*g12 + g12*g22;
  let a20 = g20*g00 + g21*g10 + g22*g20;
  let a21 = g20*g01 + g21*g11 + g22*g21;
  let a22 = g20*g02 + g21*g12 + g22*g22;
  let trace_third = (a00 + a11 + a22) / 3.0;
  let sd00 = a00 - trace_third;
  let sd11 = a11 - trace_third;
  let sd22 = a22 - trace_third;
  let sd01 = 0.5 * (a01 + a10);
  let sd02 = 0.5 * (a02 + a20);
  let sd12 = 0.5 * (a12 + a21);
  let sd2 = max(sd00*sd00 + sd11*sd11 + sd22*sd22 + 2.0*(sd01*sd01 + sd02*sd02 + sd12*sd12), 0.0);
  let s = strain_norm(gradient);
  let s2 = 0.5 * s * s;
  let numerator = pow(sd2, 1.5);
  let denominator = pow(s2, 2.5) + pow(sd2, 1.25) + 1e-24;
  let length_scale = coefficient * filter_width;
  return length_scale * length_scale * numerator / denominator;
}

fn effective_viscosity(cell: vec3<i32>) -> f32 {
  let molecular = max(params.numbers.z, 0.0);
  let model = turbulence.model.x;
  if (model == 0u) { return molecular; }
  if (model >= 3u) {
    let id = idx(u32(cell.x), u32(cell.y), u32(cell.z));
    let turbulent = clamp(turbulenceState[id].z, 0.0, max(molecular, 1e-9) * max(turbulence.constants.z, 1.0));
    return molecular + turbulent;
  }
  let gradient = velocity_gradient(cell);
  let width = max(params.numbers.y, 1e-9);
  var turbulent = 0.0;
  if (model == 1u) {
    let length_scale = turbulence.constants.x * width;
    turbulent = length_scale * length_scale * strain_norm(gradient);
  } else {
    turbulent = wale_viscosity(gradient, width, turbulence.constants.y);
  }
  let reference = max(molecular, 1e-9);
  return molecular + min(max(turbulent, 0.0), reference * max(turbulence.constants.z, 1.0));
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.grid.x || gid.y >= params.grid.y || gid.z >= params.grid.z) {
    return;
  }

  let id = idx(gid.x, gid.y, gid.z);
  if (fixedHalo(gid)) { dstVelocity[id] = srcVelocity[id]; return; }
  if (solidMask[id] < 0.5) {
    dstVelocity[id] = vec4<f32>(params.body.xyz, 0.0);
    return;
  }

  let i = i32(gid.x);
  let j = i32(gid.y);
  let k = i32(gid.z);
  let center = srcVelocity[id].xyz;
  let sum =
    sample(vec3<i32>(i - 1, j, k)) +
    sample(vec3<i32>(i + 1, j, k)) +
    sample(vec3<i32>(i, j - 1, k)) +
    sample(vec3<i32>(i, j + 1, k)) +
    sample(vec3<i32>(i, j, k - 1)) +
    sample(vec3<i32>(i, j, k + 1));

  let dt = params.numbers.x;
  let dx = max(params.numbers.y, 1e-6);
  let viscosity = effective_viscosity(vec3<i32>(i, j, k));
  let alpha = viscosity * dt / (dx * dx);
  let next = center + alpha * (sum - 6.0 * center);
  dstVelocity[id] = vec4<f32>(next, 0.0);
}
