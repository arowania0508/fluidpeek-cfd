struct CompositeParams { counts: vec4<u32>, numbers: vec4<f32>, body: vec4<f32>, padding: vec4<f32> };
struct CellData { edgeOffset: u32, edgeCount: u32, flags: u32, level: u32, diagonal: f32, inverseDiagonal: f32, volume: f32, cellWidth: f32 };
struct EdgeData { neighbor: u32, metadata: u32, conductance: f32, fluxArea: f32 };

const INVALID_INDEX = 0xffffffffu;

@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var<storage, read> cells: array<CellData>;
@group(0) @binding(2) var<storage, read> edges: array<EdgeData>;
@group(0) @binding(3) var<storage, read> pressure: array<f32>;
@group(0) @binding(4) var<storage, read_write> velocity: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> faceFlux: array<f32>;
@group(0) @binding(6) var<storage, read> nonOrthogonalCorrection: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  let cell = cells[id];
  let centerPressure = pressure[id];
  var velocityIntegral = vec3<f32>(0.0);
  var area = vec3<f32>(0.0);
  let end = cell.edgeOffset + cell.edgeCount;
  for (var edgeIndex = cell.edgeOffset; edgeIndex < end; edgeIndex += 1u) {
    let edge = edges[edgeIndex];
    let axis = edge.metadata & 3u;
    let orientation = select(-1.0, 1.0, (edge.metadata & 4u) != 0u);
    let predictedFlux = faceFlux[edgeIndex];
    var correctedFlux = predictedFlux;
    if (edge.conductance > 0.0 && (edge.neighbor != INVALID_INDEX || (edge.metadata & 32u) != 0u)) {
      var neighborPressure = 0.0;
      if (edge.neighbor != INVALID_INDEX) { neighborPressure = pressure[edge.neighbor]; }
      correctedFlux -= params.numbers.x * edge.conductance *
        (neighborPressure - centerPressure);
      correctedFlux -= params.numbers.x * nonOrthogonalCorrection[edgeIndex];
    }
    faceFlux[edgeIndex] = correctedFlux;
    let contribution = orientation * (correctedFlux - predictedFlux);
    if (axis == 0u) {
      velocityIntegral.x += contribution;
      area.x += edge.fluxArea;
    } else if (axis == 1u) {
      velocityIntegral.y += contribution;
      area.y += edge.fluxArea;
    } else {
      velocityIntegral.z += contribution;
      area.z += edge.fluxArea;
    }
  }
  let projectedVelocity = vec3<f32>(
    velocityIntegral.x / max(area.x, 1e-20),
    velocityIntegral.y / max(area.y, 1e-20),
    velocityIntegral.z / max(area.z, 1e-20),
  );
  velocity[id] = vec4<f32>(velocity[id].xyz + projectedVelocity, 0.0);
}
