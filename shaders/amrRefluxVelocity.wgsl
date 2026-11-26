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
@group(0) @binding(7) var<storage, read> parentSdf: array<f32>;

fn parentIndex(cell: vec3<u32>) -> u32 {
  return cell.x + params.parentGrid.x * (cell.y + params.parentGrid.y * cell.z);
}

fn childIndex(cell: vec3<u32>) -> u32 {
  return cell.x + params.childGrid.x * (cell.y + params.childGrid.y * cell.z);
}

fn component(value: vec3<f32>, axis: u32) -> f32 {
  if (axis == 0u) { return value.x; }
  if (axis == 1u) { return value.y; }
  return value.z;
}

fn withComponent(value: vec3<f32>, axis: u32, replacement: f32) -> vec3<f32> {
  if (axis == 0u) { return vec3<f32>(replacement, value.y, value.z); }
  if (axis == 1u) { return vec3<f32>(value.x, replacement, value.z); }
  return vec3<f32>(value.x, value.y, replacement);
}

fn axisValue(value: vec3<f32>, axis: u32) -> f32 {
  return component(value, axis);
}

fn axisCell(normal: u32, tangentA: u32, tangentB: u32, axis: u32) -> vec3<u32> {
  if (axis == 0u) { return vec3<u32>(normal, tangentA, tangentB); }
  if (axis == 1u) { return vec3<u32>(tangentA, normal, tangentB); }
  return vec3<u32>(tangentA, tangentB, normal);
}

fn adjacentCell(cell: vec3<u32>, axis: u32, positive: bool) -> vec3<u32> {
  var result = cell;
  if (axis == 0u) { result.x = select(result.x - 1u, result.x + 1u, positive); }
  if (axis == 1u) { result.y = select(result.y - 1u, result.y + 1u, positive); }
  if (axis == 2u) { result.z = select(result.z - 1u, result.z + 1u, positive); }
  return result;
}

fn fluidFraction(phi: f32, dx: f32) -> f32 {
  let halfDiagonal = 0.8660254037844386 * max(dx, 1e-12);
  let t = clamp(0.5 + phi / (2.0 * halfDiagonal), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

fn correctFace(
  parentCell: vec3<u32>,
  parentMin: vec3<f32>,
  parentMax: vec3<f32>,
  axis: u32,
  side: u32,
  velocity: vec3<f32>,
) -> vec3<f32> {
  let halo = params.control.x;
  let childDx = max(params.childOriginDx.w, 1e-12);
  let parentDx = max(params.parentOriginDx.w, 1e-12);
  let childCoreMin = params.childOriginDx.xyz + vec3<f32>(f32(halo) * childDx);
  let childCoreMax = params.childOriginDx.xyz +
    (vec3<f32>(params.childGrid.xyz) - vec3<f32>(f32(halo))) * childDx;
  let boundary = select(axisValue(childCoreMin, axis), axisValue(childCoreMax, axis), side == 1u);
  // Reconstruct the covered parent cell, not the uncovered active cell. The
  // low child boundary is the covered cell's minimum face; the high boundary
  // is its maximum face.
  let parentFace = select(axisValue(parentMin, axis), axisValue(parentMax, axis), side == 1u);
  let epsilon = max(parentDx, childDx) * 1e-4;
  if (abs(parentFace - boundary) > epsilon) { return velocity; }

  var tangent0 = 0u;
  var tangent1 = 1u;
  if (axis == 0u) { tangent0 = 1u; tangent1 = 2u; }
  if (axis == 1u) { tangent0 = 0u; tangent1 = 2u; }
  if (axis == 2u) { tangent0 = 0u; tangent1 = 1u; }
  if (axisValue(parentMin, tangent0) < axisValue(childCoreMin, tangent0) - epsilon ||
      axisValue(parentMax, tangent0) > axisValue(childCoreMax, tangent0) + epsilon ||
      axisValue(parentMin, tangent1) < axisValue(childCoreMin, tangent1) - epsilon ||
      axisValue(parentMax, tangent1) > axisValue(childCoreMax, tangent1) + epsilon) {
    return velocity;
  }

  if (halo == 0u) { return velocity; }
  let coreNormalIndex = select(
    halo,
    params.childGrid[axis] - halo - 1u,
    side == 1u,
  );
  let haloNormalIndex = select(
    halo - 1u,
    params.childGrid[axis] - halo,
    side == 1u,
  );
  let tangentAStart = i32(round((axisValue(parentMin, tangent0) -
    axisValue(params.childOriginDx.xyz, tangent0)) / childDx));
  let tangentBStart = i32(round((axisValue(parentMin, tangent1) -
    axisValue(params.childOriginDx.xyz, tangent1)) / childDx));
  var fineFlux = 0.0;
  var fluidArea = 0.0;
  for (var offsetB = 0i; offsetB < 2i; offsetB += 1i) {
    for (var offsetA = 0i; offsetA < 2i; offsetA += 1i) {
      let tangentA = tangentAStart + offsetA;
      let tangentB = tangentBStart + offsetB;
      if (tangentA < 0 || tangentB < 0) { continue; }
      let coreCell = axisCell(coreNormalIndex, u32(tangentA), u32(tangentB), axis);
      let haloCell = axisCell(haloNormalIndex, u32(tangentA), u32(tangentB), axis);
      if (any(coreCell >= params.childGrid.xyz) || any(haloCell >= params.childGrid.xyz)) { continue; }
      let coreId = childIndex(coreCell);
      let haloId = childIndex(haloCell);
      if (childMask[coreId] < 0.5 || childMask[haloId] < 0.5) { continue; }
      let fraction = min(
        fluidFraction(childSdf[coreId], childDx),
        fluidFraction(childSdf[haloId], childDx),
      );
      let area = fraction * childDx * childDx;
      let faceVelocity = 0.5 * (
        component(childVelocity[coreId].xyz, axis) +
        component(childVelocity[haloId].xyz, axis)
      );
      fineFlux += faceVelocity * area;
      fluidArea += area;
    }
  }
  if (fluidArea <= 1e-12) { return velocity; }

  let outsideCell = adjacentCell(parentCell, axis, side == 1u);
  if (any(outsideCell >= params.parentGrid.xyz)) { return velocity; }
  let parentId = parentIndex(parentCell);
  let outsideId = parentIndex(outsideCell);
  if (parentMask[outsideId] < 0.5) { return velocity; }
  let parentAperture = max(min(
    fluidFraction(parentSdf[parentId], parentDx),
    fluidFraction(parentSdf[outsideId], parentDx),
  ), 0.125);
  let parentArea = parentAperture * parentDx * parentDx;
  let targetFaceVelocity = fineFlux / max(parentArea, 1e-12);
  // Velocity is cell-centred and the divergence operator uses the average of
  // the two cells at a face. Keep the uncovered active cell unchanged and put
  // the matching ghost value in the coarse cell covered by the fine block.
  // This prevents reflux corrections from injecting kinetic energy into the
  // active coarse solution while preserving the composite face flux exactly.
  let outsideVelocity = component(parentVelocityA[outsideId].xyz, axis);
  let coveredVelocity = 2.0 * targetFaceVelocity - outsideVelocity;
  return withComponent(velocity, axis, coveredVelocity);
}

@compute @workgroup_size(8, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (any(gid >= params.parentGrid.xyz)) { return; }
  let parentId = parentIndex(gid);
  if (parentMask[parentId] < 0.5) { return; }
  let parentMin = params.parentOriginDx.xyz + vec3<f32>(gid) * params.parentOriginDx.w;
  let parentMax = parentMin + vec3<f32>(params.parentOriginDx.w);
  var velocity = parentVelocityA[parentId].xyz;
  for (var axis = 0u; axis < 3u; axis += 1u) {
    velocity = correctFace(gid, parentMin, parentMax, axis, 0u, velocity);
    velocity = correctFace(gid, parentMin, parentMax, axis, 1u, velocity);
  }
  let corrected = vec4<f32>(velocity, 0.0);
  parentVelocityA[parentId] = corrected;
  parentVelocityB[parentId] = corrected;
}
