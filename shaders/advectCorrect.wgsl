struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

struct TurbulenceParams { model: vec4<u32>, constants: vec4<f32>, rans: vec4<f32> };
@group(0) @binding(5) var<uniform> turbulence: TurbulenceParams;
@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> originalVelocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> predictedVelocity: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> reverseAndCorrected: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> solidMask: array<f32>;

fn idx(i: u32, j: u32, k: u32) -> u32 {
  return i + params.grid.x * (j + params.grid.y * k);
}

fn fixedHalo(cell: vec3<u32>) -> bool {
  let h = params.boundary.z;
  return h > 0u && (any(cell < vec3<u32>(h)) || any(cell >= params.grid.xyz - vec3<u32>(h)));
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

fn sampleOriginal(i: i32, j: i32, k: i32) -> vec3<f32> {
  let reflected = groundCell(vec3<i32>(i, j, k));
  let cell = vec3<u32>(
    u32(clamp(reflected.x, 0, i32(params.grid.x) - 1)),
    u32(clamp(reflected.y, 0, i32(params.grid.y) - 1)),
    u32(clamp(reflected.z, 0, i32(params.grid.z) - 1)),
  );
  let id = idx(cell.x, cell.y, cell.z);
  if (solidMask[id] < 0.5) { return params.body.xyz; }
  return f32(reflected.w) * originalVelocity[id].xyz;
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.grid.x || gid.y >= params.grid.y || gid.z >= params.grid.z) { return; }
  let id = idx(gid.x, gid.y, gid.z);
  if (fixedHalo(gid)) { reverseAndCorrected[id] = originalVelocity[id]; return; }
  if (solidMask[id] < 0.5) {
    reverseAndCorrected[id] = vec4<f32>(params.body.xyz, 0.0);
    return;
  }

  let original = originalVelocity[id].xyz;
  let predicted = predictedVelocity[id].xyz;
  let reversed = reverseAndCorrected[id].xyz;
  let corrected = predicted + 0.5 * (original - reversed);
  let i = i32(gid.x);
  let j = i32(gid.y);
  let k = i32(gid.z);
  var localMin = original;
  var localMax = original;
  let xm = sampleOriginal(i - 1, j, k); let xp = sampleOriginal(i + 1, j, k);
  let ym = sampleOriginal(i, j - 1, k); let yp = sampleOriginal(i, j + 1, k);
  let zm = sampleOriginal(i, j, k - 1); let zp = sampleOriginal(i, j, k + 1);
  localMin = min(localMin, min(min(xm, xp), min(min(ym, yp), min(zm, zp))));
  localMax = max(localMax, max(max(xm, xp), max(max(ym, yp), max(zm, zp))));
  reverseAndCorrected[id] = vec4<f32>(clamp(corrected, localMin, localMax), 0.0);
}
