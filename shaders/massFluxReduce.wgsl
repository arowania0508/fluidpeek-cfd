struct SimParams {
  grid: vec4<u32>,
  numbers: vec4<f32>,
  inflow: vec4<f32>,
  body: vec4<f32>,
  boundary: vec4<u32>,
};

const GROUP_SIZE = 256u;

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> velocity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> solidMask: array<f32>;
@group(0) @binding(3) var<storage, read> signedDistance: array<f32>;
@group(0) @binding(4) var<storage, read_write> partialSums: array<vec4<f32>>;

var<workgroup> partial: array<vec4<f32>, 256>;

fn fluidFraction(phi: f32, dx: f32) -> f32 {
  let halfDiagonal = 0.8660254 * dx;
  let t = clamp(0.5 + phi / (2.0 * halfDiagonal), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

fn component(value: vec3<f32>, axis: u32) -> f32 {
  if (axis == 0u) { return value.x; }
  if (axis == 1u) { return value.y; }
  return value.z;
}

@compute @workgroup_size(256)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let id = gid.x;
  var value = vec4<f32>(0.0);
  if (id < params.grid.w && params.boundary.z == 0u && solidMask[id] >= 0.5) {
    let nx = params.grid.x;
    let ny = params.grid.y;
    let i = id % nx;
    let j = (id / nx) % ny;
    let k = id / (nx * ny);
    let axis = params.boundary.x;
    let positive = params.boundary.y == 1u;
    let coordinate = select(select(k, j, axis == 1u), i, axis == 0u);
    let extent = select(select(params.grid.z, params.grid.y, axis == 1u), params.grid.x, axis == 0u);
    let inletCoordinate = select(extent - 1u, 0u, positive);
    let outletCoordinate = select(0u, extent - 1u, positive);
    let isInlet = coordinate == inletCoordinate;
    let isOutlet = coordinate == outletCoordinate;
    if (isInlet || isOutlet) {
      let dx = max(params.numbers.y, 1e-9);
      let area = fluidFraction(signedDistance[id], dx) * dx * dx;
      let outwardSign = select(-1.0, 1.0, coordinate == extent - 1u);
      let outwardFlux = outwardSign * component(velocity[id].xyz, axis) * area;
      let incoming = select(0.0, max(-outwardFlux, 0.0), isInlet);
      let outgoing = select(0.0, max(outwardFlux, 0.0), isOutlet);
      value = vec4<f32>(incoming, outgoing, outwardFlux, area);
    }
  }

  partial[lid] = value;
  workgroupBarrier();
  var stride = GROUP_SIZE / 2u;
  loop {
    if (lid < stride) {
      partial[lid] = partial[lid] + partial[lid + stride];
    }
    workgroupBarrier();
    if (stride == 1u) { break; }
    stride = stride / 2u;
  }
  if (lid == 0u) {
    partialSums[wid.x] = partial[0];
  }
}
