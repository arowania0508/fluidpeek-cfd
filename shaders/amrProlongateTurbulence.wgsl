struct TransferParams {
  parentGrid: vec4<u32>,
  childGrid: vec4<u32>,
  parentOriginDx: vec4<f32>,
  childOriginDx: vec4<f32>,
  control: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: TransferParams;
@group(0) @binding(1) var<storage, read> parentTurbulence: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> parentMask: array<f32>;
@group(0) @binding(3) var<storage, read_write> childTurbulenceA: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> childTurbulenceB: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> childMask: array<f32>;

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

fn parentSample(cell: vec3<u32>) -> vec4<f32> {
  let id = parentIndex(cell);
  return select(vec4<f32>(0.0), parentTurbulence[id], parentMask[id] >= 0.5);
}

fn sampleParent(world: vec3<f32>) -> vec4<f32> {
  let p = (world - params.parentOriginDx.xyz) / max(params.parentOriginDx.w, 1e-12) - vec3<f32>(0.5);
  let base = vec3<i32>(floor(p));
  let f = fract(p);
  let c00 = mix(parentSample(clampParent(base)), parentSample(clampParent(base + vec3<i32>(1, 0, 0))), f.x);
  let c10 = mix(parentSample(clampParent(base + vec3<i32>(0, 1, 0))), parentSample(clampParent(base + vec3<i32>(1, 1, 0))), f.x);
  let c01 = mix(parentSample(clampParent(base + vec3<i32>(0, 0, 1))), parentSample(clampParent(base + vec3<i32>(1, 0, 1))), f.x);
  let c11 = mix(parentSample(clampParent(base + vec3<i32>(0, 1, 1))), parentSample(clampParent(base + vec3<i32>(1, 1, 1))), f.x);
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
    childTurbulenceA[id] = vec4<f32>(0.0);
    childTurbulenceB[id] = vec4<f32>(0.0);
    return;
  }
  let world = params.childOriginDx.xyz + (vec3<f32>(gid) + vec3<f32>(0.5)) * params.childOriginDx.w;
  let sampled = sampleParent(world);
  childTurbulenceA[id] = sampled;
  childTurbulenceB[id] = sampled;
}
