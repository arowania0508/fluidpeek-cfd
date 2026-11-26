struct TransferParams {
  parentGrid: vec4<u32>,
  childGrid: vec4<u32>,
  parentOriginDx: vec4<f32>,
  childOriginDx: vec4<f32>,
  control: vec4<u32>,
  parentSpan: vec4<u32>, // parent halo, physical z slip face bits, reserved
};

@group(0) @binding(0) var<uniform> params: TransferParams;
@group(0) @binding(1) var<storage, read> parentVelocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> parentPressure: array<f32>;
@group(0) @binding(3) var<storage, read> parentMask: array<f32>;
@group(0) @binding(4) var<storage, read_write> childVelocityA: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> childVelocityB: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> childPressureA: array<f32>;
@group(0) @binding(7) var<storage, read_write> childPressureB: array<f32>;
@group(0) @binding(8) var<storage, read> childMask: array<f32>;

fn parentIndex(cell: vec3<u32>) -> u32 {
  return cell.x + params.parentGrid.x * (cell.y + params.parentGrid.y * cell.z);
}

fn childIndex(cell: vec3<u32>) -> u32 {
  return cell.x + params.childGrid.x * (cell.y + params.childGrid.y * cell.z);
}

fn clampParent(cell: vec3<i32>) -> vec3<u32> {
  return vec3<u32>(
    u32(clamp(cell.x, 0, i32(params.parentGrid.x) - 1)),
    u32(clamp(cell.y, 0, i32(params.parentGrid.y) - 1)),
    u32(clamp(cell.z, 0, i32(params.parentGrid.z) - 1)),
  );
}

fn parentSample(raw: vec3<i32>) -> vec4<f32> {
  var cell = raw;
  var sign = 1.0;
  let face = params.control.z;
  if (face > 0u) {
    let axis = (face - 1u) / 2u;
    let offset = bitcast<f32>(params.control.w);
    let positive = (face & 1u) == 0u;
    let plane = select(-offset, f32(params.parentGrid[axis]) + offset, positive);
    let distance = select(f32(cell[axis]) + 0.5 - plane, plane - f32(cell[axis]) - 0.5, positive);
    if (distance < 0.0) {
      cell[axis] = i32(round(2.0 * plane - f32(cell[axis]) - 1.0));
      sign = -1.0;
    }
  }
  // Read the CURRENT same-level mirror directly, rather than a physical
  // ghost filled by a coarser interpolation. Never reflect x/y here.
  // Ground faces are excluded from parentSpan, so its reflection is not repeated.
  var spanParity = 1.0;
  let lo = i32(params.parentSpan.x);
  let hi = i32(params.parentGrid.z) - lo;
  if ((params.parentSpan.y & 1u) != 0u && cell.z < lo) {
    cell.z = 2 * lo - 1 - cell.z;
    spanParity = -1.0;
  } else if ((params.parentSpan.y & 2u) != 0u && cell.z >= hi) {
    cell.z = 2 * hi - 1 - cell.z;
    spanParity = -1.0;
  }
  let id = parentIndex(clampParent(cell));
  if (parentMask[id] < 0.5) {
    return vec4<f32>(0.0);
  }
  let velocity = sign * parentVelocity[id].xyz;
  return vec4<f32>(velocity.xy, spanParity * velocity.z, parentPressure[id]);
}

fn sampleParent(world: vec3<f32>) -> vec4<f32> {
  let p = (world - params.parentOriginDx.xyz) / max(params.parentOriginDx.w, 1e-12) - vec3<f32>(0.5);
  let base = vec3<i32>(floor(p));
  let f = fract(p);
  let p000 = base;
  let p100 = base + vec3<i32>(1, 0, 0);
  let p010 = base + vec3<i32>(0, 1, 0);
  let p110 = base + vec3<i32>(1, 1, 0);
  let p001 = base + vec3<i32>(0, 0, 1);
  let p101 = base + vec3<i32>(1, 0, 1);
  let p011 = base + vec3<i32>(0, 1, 1);
  let p111 = base + vec3<i32>(1, 1, 1);
  let c00 = mix(parentSample(p000), parentSample(p100), f.x);
  let c10 = mix(parentSample(p010), parentSample(p110), f.x);
  let c01 = mix(parentSample(p001), parentSample(p101), f.x);
  let c11 = mix(parentSample(p011), parentSample(p111), f.x);
  return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

fn isHalo(cell: vec3<u32>) -> bool {
  let halo = params.control.x;
  return halo > 0u && (any(cell < vec3<u32>(halo)) || any(cell >= params.childGrid.xyz - vec3<u32>(halo)));
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid >= params.childGrid.xyz)) { return; }
  if (params.control.y == 1u && !isHalo(gid)) { return; }
  let id = childIndex(gid);
  if (childMask[id] < 0.5) {
    childVelocityA[id] = vec4<f32>(0.0);
    childVelocityB[id] = vec4<f32>(0.0);
    childPressureA[id] = 0.0;
    childPressureB[id] = 0.0;
    return;
  }
  let world = params.childOriginDx.xyz + (vec3<f32>(gid) + vec3<f32>(0.5)) * params.childOriginDx.w;
  let sampled = sampleParent(world);
  let velocity = vec4<f32>(sampled.xyz, 0.0);
  childVelocityA[id] = velocity;
  childVelocityB[id] = velocity;
  childPressureA[id] = sampled.w;
  childPressureB[id] = sampled.w;
}
