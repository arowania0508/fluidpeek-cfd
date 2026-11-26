struct CompositeParams {
  counts: vec4<u32>,
  numbers: vec4<f32>,
  body: vec4<f32>,
  padding: vec4<f32>,
};

struct CellData {
  edgeOffset: u32,
  edgeCount: u32,
  flags: u32,
  level: u32,
  diagonal: f32,
  inverseDiagonal: f32,
  volume: f32,
  cellWidth: f32,
};

struct EdgeData {
  neighbor: u32,
  metadata: u32,
  conductance: f32,
  fluxArea: f32,
};

const INVALID_INDEX = 0xffffffffu;
const PRESSURE_DIRICHLET = 1u;
const EDGE_INTERIOR = 0u;
const EDGE_DOMAIN_BOUNDARY = 1u;
const EDGE_SOLID_BOUNDARY = 2u;

@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var<storage, read> cells: array<CellData>;
@group(0) @binding(2) var<storage, read> edges: array<EdgeData>;
@group(0) @binding(3) var<storage, read> velocity: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(5) var<storage, read_write> faceFlux: array<f32>;
@group(0) @binding(6) var<storage, read> previousVelocity: array<vec4<f32>>;

fn component(value: vec3<f32>, axis: u32) -> f32 {
  if (axis == 0u) { return value.x; }
  if (axis == 1u) { return value.y; }
  return value.z;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.counts.x) { return; }
  let cell = cells[id];
  let pressureDirichlet = (cell.flags & PRESSURE_DIRICHLET) != 0u;
  let centerVelocity = velocity[id].xyz;
  var netFlux = 0.0;
  let end = cell.edgeOffset + cell.edgeCount;
  for (var edgeIndex = cell.edgeOffset; edgeIndex < end; edgeIndex += 1u) {
    let edge = edges[edgeIndex];
    let axis = edge.metadata & 3u;
    let positive = (edge.metadata & 4u) != 0u;
    let kind = (edge.metadata >> 3u) & 3u;
    var faceVelocity = component(centerVelocity, axis);
    if (kind == EDGE_INTERIOR && edge.neighbor != INVALID_INDEX) {
      faceVelocity = 0.5 * (faceVelocity + component(velocity[edge.neighbor].xyz, axis));
    } else if (kind == EDGE_SOLID_BOUNDARY) {
      faceVelocity = component(params.body.xyz, axis);
    } else if (kind != EDGE_DOMAIN_BOUNDARY) {
      continue;
    }
    let orientation = select(-1.0, 1.0, positive);
    var outwardFlux = orientation * edge.fluxArea * faceVelocity;
    // Advance the projected face state by the predictor/IBM velocity increment.
    // Re-interpolating the entire cell field discards its divergence-free subface part.
    if (params.counts.w != 0u && kind != EDGE_SOLID_BOUNDARY) {
      var previousFaceVelocity = component(previousVelocity[id].xyz, axis);
      if (kind == EDGE_INTERIOR && edge.neighbor != INVALID_INDEX) {
        previousFaceVelocity = 0.5 * (previousFaceVelocity + component(previousVelocity[edge.neighbor].xyz, axis));
      }
      outwardFlux += faceFlux[edgeIndex] - orientation * edge.fluxArea * previousFaceVelocity;
    }
    if (kind == EDGE_DOMAIN_BOUNDARY && params.padding.w > 0.5) {
      if (axis != u32(params.padding.x)) {
        outwardFlux = 0.0;
      } else if (orientation * params.padding.y < 0.0) {
        outwardFlux = orientation * edge.fluxArea * component(centerVelocity, axis);
      }
    }
    faceFlux[edgeIndex] = outwardFlux;
    netFlux += outwardFlux;
  }
  if (pressureDirichlet) {
    rhs[id] = 0.0;
  } else {
    rhs[id] = -netFlux / max(params.numbers.x, 1e-8);
  }
}
