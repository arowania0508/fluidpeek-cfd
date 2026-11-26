struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

struct TurbulenceParams { model: vec4<u32>, constants: vec4<f32>, rans: vec4<f32> };
@group(0) @binding(4) var<uniform> turbulence: TurbulenceParams;
@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> srcVelocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dstVelocity: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> solidMask: array<f32>;

fn idx(i: u32, j: u32, k: u32) -> u32 {
  return i + params.grid.x * (j + params.grid.y * k);
}

fn fixedHalo(cell: vec3<u32>) -> bool {
  let h = params.boundary.z;
  return h > 0u && (any(cell < vec3<u32>(h)) ||
    any(cell >= params.grid.xyz - vec3<u32>(h)));
}

fn clampCell(p: vec3<i32>) -> vec3<u32> {
  return vec3<u32>(
    u32(clamp(p.x, 0, i32(params.grid.x) - 1)),
    u32(clamp(p.y, 0, i32(params.grid.y) - 1)),
    u32(clamp(p.z, 0, i32(params.grid.z) - 1)),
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

fn clampTrace(raw: vec3<f32>) -> vec3<f32> {
  var low = vec3<f32>(0.0);
  var high = vec3<f32>(params.grid.xyz) - vec3<f32>(1.0);
  let face = turbulence.model.z;
  if (face > 0u) {
    let axis = (face - 1u) / 2u;
    let positive = (face & 1u) == 0u;
    let plane = select(-turbulence.rans.w, f32(params.grid[axis]) + turbulence.rans.w, positive) - 0.5;
    if (plane >= -0.5 && plane <= f32(params.grid[axis]) - 0.5) {
      if (positive) { high[axis] = plane; } else { low[axis] = plane; }
    }
  }
  return clamp(raw, low, high);
}

fn velocityAt(raw: vec3<i32>) -> vec3<f32> {
  let reflected = groundCell(raw);
  let cell = clampCell(reflected.xyz);
  let id = idx(cell.x, cell.y, cell.z);
  if (solidMask[id] < 0.5) {
    return params.body.xyz;
  }
  return f32(reflected.w) * srcVelocity[id].xyz;
}

fn sampleVelocity(p: vec3<f32>) -> vec3<f32> {
  let base = floor(p);
  let f = fract(p);
  let p000 = vec3<i32>(base);
  let p100 = vec3<i32>(base) + vec3<i32>(1, 0, 0);
  let p010 = vec3<i32>(base) + vec3<i32>(0, 1, 0);
  let p110 = vec3<i32>(base) + vec3<i32>(1, 1, 0);
  let p001 = vec3<i32>(base) + vec3<i32>(0, 0, 1);
  let p101 = vec3<i32>(base) + vec3<i32>(1, 0, 1);
  let p011 = vec3<i32>(base) + vec3<i32>(0, 1, 1);
  let p111 = vec3<i32>(base) + vec3<i32>(1, 1, 1);

  let c00 = mix(velocityAt(p000), velocityAt(p100), f.x);
  let c10 = mix(velocityAt(p010), velocityAt(p110), f.x);
  let c01 = mix(velocityAt(p001), velocityAt(p101), f.x);
  let c11 = mix(velocityAt(p011), velocityAt(p111), f.x);
  let c0 = mix(c00, c10, f.y);
  let c1 = mix(c01, c11, f.y);
  return mix(c0, c1, f.z);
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

  let dt = params.numbers.x;
  let dx = max(params.numbers.y, 1e-6);
  let gridPos = vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z));
  let velocity = srcVelocity[id].xyz;
  let maxCell = vec3<f32>(
    f32(params.grid.x - 1u),
    f32(params.grid.y - 1u),
    f32(params.grid.z - 1u),
  );
  let halfTrace = clampTrace(gridPos - (0.5 * dt / dx) * velocity);
  let midpointVelocity = sampleVelocity(halfTrace);
  let backTrace = gridPos - (dt / dx) * midpointVelocity;
  let clampedBackTrace = clampTrace(backTrace);
  dstVelocity[id] = vec4<f32>(sampleVelocity(clampedBackTrace), 0.0);
}
