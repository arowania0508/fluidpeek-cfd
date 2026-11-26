struct Params {
  originDx: vec4<f32>,
  start: vec4<i32>,
  grid: vec4<u32>,
  dispatch: vec4<u32>,
}
struct Node {
  lower: vec3<f32>, skip: u32,
  upper: vec3<f32>, start: u32,
}
struct Triangle { xyz: array<f32, 9> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(3) var<storage, read_write> mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> sdf: array<f32>;

fn vertex(t: u32, offset: u32) -> vec3<f32> {
  return vec3<f32>(triangles[t].xyz[offset], triangles[t].xyz[offset + 1u], triangles[t].xyz[offset + 2u]);
}

fn center(cell: vec3<i32>) -> vec3<f32> {
  return params.originDx.xyz + (vec3<f32>(cell + params.start.xyz) + 0.5) * params.originDx.w;
}

// Use the same arithmetic on shared edges, independent of winding.
fn edge(a: vec2<f32>, b: vec2<f32>, p: vec2<f32>) -> f32 {
  if (a.x > b.x || (a.x == b.x && a.y > b.y)) {
    let r = b - p; let s = a - p;
    return -(r.x * s.y - r.y * s.x);
  }
  let r = a - p; let s = b - p;
  return r.x * s.y - r.y * s.x;
}

fn includesEdge(e: f32, a: vec2<f32>, b: vec2<f32>) -> bool {
  return e > 0.0 || (e == 0.0 && (a.y < b.y || (a.y == b.y && a.x > b.x)));
}

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) id: vec3<u32>) {
  let column = id.x + id.y * params.dispatch.x;
  let g = params.grid.xyz;
  if (column >= g.y * g.z) { return; }
  let base = column * g.x;
  let p = center(vec3<i32>(0, i32(column % g.y), i32(column / g.y)));
  for (var i = 0u; i < g.x; i++) { mask[base + i] = 0.0; }
  var n = 0u;
  while (n < params.grid.w) {
    let node = nodes[n];
    if (any(p.yz < node.lower.yz) || any(p.yz > node.upper.yz)) {
      n = node.skip;
      continue;
    }
    let count = node.skip - n;
    if (count == 1u) {
      var end = arrayLength(&triangles);
      if (n + 1u < params.grid.w) { end = nodes[n + 1u].start; }
      for (var t = node.start; t < end; t++) {
        let a = vertex(t, 0u);
        var b = vertex(t, 3u); var c = vertex(t, 6u);
        let area = edge(b.yz, c.yz, a.yz);
        if (area == 0.0) { continue; }
        if (area < 0.0) { let tmp = b; b = c; c = tmp; }
        let u = edge(b.yz, c.yz, p.yz);
        let v = edge(c.yz, a.yz, p.yz);
        let w = edge(a.yz, b.yz, p.yz);
        if (!includesEdge(u, b.yz, c.yz) || !includesEdge(v, c.yz, a.yz) || !includesEdge(w, a.yz, b.yz)) { continue; }
        let hit = (u * a.x + v * b.x + w * c.x) / (u + v + w);
        // Toggle at the last cell reached by this crossing, then scan once
        // down the column. This also counts hits beyond the block's far face.
        let x = floor((hit - params.originDx.x) / params.originDx.w - 0.5);
        if (x >= f32(params.start.x)) {
          let i = u32(min(x - f32(params.start.x), f32(g.x - 1u)));
          mask[base + i] = 1.0 - mask[base + i];
        }
      }
    }
    n++;
  }
  var parity = 0.0;
  for (var i = g.x; i > 0u; i--) {
    let index = base + i - 1u;
    parity = abs(parity - mask[index]);
    mask[index] = 1.0 - parity;
  }
}

fn segmentSquared(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
  let d = b - a; let pa = p - a;
  let v = pa - d * clamp(dot(pa, d) / max(dot(d, d), 1e-38), 0.0, 1.0);
  return dot(v, v);
}

fn distanceSquared(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
  let ab = b - a; let ac = c - a;
  let normal = cross(ab, ac);
  let ns = dot(normal, normal);
  if (ns > 1e-38) {
    let h = dot(p - a, normal);
    if (dot(cross(ab, p - a), normal) >= 0.0 &&
        dot(cross(c - b, p - b), normal) >= 0.0 &&
        dot(cross(-ac, p - c), normal) >= 0.0) {
      return h * h / ns;
    }
  }
  return min(segmentSquared(p, a, b), min(segmentSquared(p, b, c), segmentSquared(p, c, a)));
}

fn boxSquared(node: Node, p: vec3<f32>) -> f32 {
  let delta = max(max(node.lower - p, p - node.upper), vec3<f32>(0.0));
  return dot(delta, delta);
}

@compute @workgroup_size(64)
fn measure(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x + id.y * params.dispatch.y;
  let g = params.grid.xyz;
  if (index >= g.x * g.y * g.z) { return; }
  let p = center(vec3<i32>(i32(index % g.x), i32(index / g.x % g.y), i32(index / (g.x * g.y))));
  var best = 3.402823e38;
  var n = 0u;
  // Visit the nearer child first so distant surface patches prune early.
  var deferred: array<u32, 32>;
  var depth = 0u;
  while (n < params.grid.w) {
    let node = nodes[n];
    if (boxSquared(node, p) <= best * 1.000001) {
      if (node.skip != n + 1u) {
        let left = n + 1u;
        let right = nodes[left].skip;
        let swap = boxSquared(nodes[right], p) < boxSquared(nodes[left], p);
        deferred[depth] = select(right, left, swap);
        depth++;
        n = select(left, right, swap);
        continue;
      }
      var end = arrayLength(&triangles);
      if (n + 1u < params.grid.w) { end = nodes[n + 1u].start; }
      for (var t = node.start; t < end; t++) {
        best = min(best, distanceSquared(p, vertex(t, 0u), vertex(t, 3u), vertex(t, 6u)));
      }
    }
    if (depth == 0u) { break; }
    depth--;
    n = deferred[depth];
  }
  let d = select(sqrt(best), length(vec3<f32>(g)) * params.originDx.w, params.grid.w == 0u);
  if (d == 0.0) { mask[index] = 0.0; }
  sdf[index] = select(-d, d, mask[index] > 0.5);
}
