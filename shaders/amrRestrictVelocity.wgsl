struct TransferParams {
  parentGrid: vec4<u32>,
  childGrid: vec4<u32>,
  parentOriginDx: vec4<f32>,
  childOriginDx: vec4<f32>,
  control: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: TransferParams;
@group(0) @binding(1) var<storage, read> childVelocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> childMask: array<f32>;
@group(0) @binding(3) var<storage, read> childSdf: array<f32>;
@group(0) @binding(4) var<storage, read_write> parentVelocityA: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> parentVelocityB: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> parentMask: array<f32>;

fn parentIndex(cell: vec3<u32>) -> u32 {
  return cell.x + params.parentGrid.x * (cell.y + params.parentGrid.y * cell.z);
}

fn childIndex(cell: vec3<u32>) -> u32 {
  return cell.x + params.childGrid.x * (cell.y + params.childGrid.y * cell.z);
}

fn fluidFraction(phi: f32) -> f32 {
  let halfDiagonal = 0.8660254037844386 * max(params.childOriginDx.w, 1e-12);
  let t = clamp(0.5 + phi / (2.0 * halfDiagonal), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

fn insideChildCore(minimum: vec3<f32>, maximum: vec3<f32>) -> bool {
  let halo = f32(params.control.x);
  let coreMin = params.childOriginDx.xyz + vec3<f32>(halo * params.childOriginDx.w);
  let coreMax = params.childOriginDx.xyz + (vec3<f32>(params.childGrid.xyz) - vec3<f32>(halo)) * params.childOriginDx.w;
  let epsilon = max(params.childOriginDx.w, params.parentOriginDx.w) * 1e-4;
  return all(minimum >= coreMin - vec3<f32>(epsilon)) && all(maximum <= coreMax + vec3<f32>(epsilon));
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid >= params.parentGrid.xyz)) { return; }
  let parentId = parentIndex(gid);
  if (parentMask[parentId] < 0.5) { return; }
  let parentMin = params.parentOriginDx.xyz + vec3<f32>(gid) * params.parentOriginDx.w;
  let parentMax = parentMin + vec3<f32>(params.parentOriginDx.w);
  if (!insideChildCore(parentMin, parentMax)) { return; }

  let start = clamp(vec3<i32>(floor((parentMin - params.childOriginDx.xyz) / params.childOriginDx.w + vec3<f32>(1e-4))), vec3<i32>(0), vec3<i32>(params.childGrid.xyz));
  let end = clamp(vec3<i32>(ceil((parentMax - params.childOriginDx.xyz) / params.childOriginDx.w - vec3<f32>(1e-4))), start + vec3<i32>(1), vec3<i32>(params.childGrid.xyz));
  var sum = vec3<f32>(0.0);
  var weight = 0.0;
  for (var k = start.z; k < end.z; k += 1) {
    for (var j = start.y; j < end.y; j += 1) {
      for (var i = start.x; i < end.x; i += 1) {
        let childId = childIndex(vec3<u32>(u32(i), u32(j), u32(k)));
        if (childMask[childId] < 0.5) { continue; }
        let fraction = fluidFraction(childSdf[childId]);
        sum += childVelocity[childId].xyz * fraction;
        weight += fraction;
      }
    }
  }
  if (weight <= 1e-8) { return; }
  let restricted = vec4<f32>(sum / weight, 0.0);
  parentVelocityA[parentId] = restricted;
  parentVelocityB[parentId] = restricted;
}
