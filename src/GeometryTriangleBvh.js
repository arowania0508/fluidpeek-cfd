const axes = ["x", "y", "z"];
const cache = new WeakMap();

// A triangle-record array is an immutable geometry snapshot. New transforms or
// vertex edits must produce new records for the mask builder. The invalidation
// function below is for standalone users that also rebuild triangle bounds.
export function geometryTriangleBvh(triangles) {
  let tree = cache.get(triangles);
  if (!tree) { tree = new GeometryTriangleBvh(triangles); cache.set(triangles, tree); }
  return tree;
}

export function invalidateGeometryTriangleBvh(triangles) { cache.delete(triangles); }
export function cachedGeometryTriangleBvh(triangles) { return cache.get(triangles) || null; }

export function shouldUseCpuDistanceBvh(triangleCount, cellCount, rasterTests, cached) {
  // Cold construction did not amortize for the moderately dense sphere test.
  // A reusable tree lowers the threshold; one-shot work must have heavier overlap.
  return triangleCount >= 16384 && rasterTests > cellCount * (cached ? 128 : 256);
}

export function geometryCoordRange(min, max, count, padding, origin, dx) {
  return [Math.max(0, Math.floor((min - origin) / dx - 0.5 - padding)),
    Math.min(count - 1, Math.ceil((max - origin) / dx - 0.5 + padding))];
}

export class GeometryTriangleBvh {
  constructor(triangles, leafSize = 8) {
    if (!Number.isInteger(leafSize) || leafSize < 1) throw new Error("BVH leaf size must be a positive integer");
    this.triangles = triangles;
    this.order = Uint32Array.from(triangles, (_, i) => i);
    this.nodes = [];
    const centers = new Float64Array(triangles.length * 3);
    triangles.forEach((t, i) => axes.forEach((a, k) => { centers[i * 3 + k] = t.min[a] + t.max[a]; }));
    const selectMedian = (start, end, middle, axis) => {
      const compare = (i, j) => centers[i * 3 + axis] - centers[j * 3 + axis] || i - j;
      let lo = start, hi = end - 1;
      while (lo < hi) {
        const pivot = this.order[(lo + hi) >>> 1]; let i = lo, j = hi;
        while (i <= j) {
          while (compare(this.order[i], pivot) < 0) i++;
          while (compare(this.order[j], pivot) > 0) j--;
          if (i <= j) { const value = this.order[i]; this.order[i++] = this.order[j]; this.order[j--] = value; }
        }
        if (middle <= j) hi = j; else if (middle >= i) lo = i; else break;
      }
    };
    const build = (start, end) => {
      const id = this.nodes.length;
      const node = { start, end, min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity], skip: 0, leaf: end - start <= leafSize };
      this.nodes.push(node);
      for (let i = start; i < end; i++) for (let a = 0; a < 3; a++) {
        const t = triangles[this.order[i]];
        node.min[a] = Math.min(node.min[a], t.min[axes[a]]);
        node.max[a] = Math.max(node.max[a], t.max[axes[a]]);
      }
      if (!node.leaf) {
        const spans = node.max.map((v, a) => v - node.min[a]);
        const a = spans.indexOf(Math.max(...spans));
        const mid = (start + end) >>> 1;
        selectMedian(start, end, mid, a);
        build(start, mid); build(mid, end);
      }
      node.skip = this.nodes.length;
    };
    if (triangles.length) build(0, triangles.length);
    this.bounds = new Float64Array(this.nodes.length * 6);
    this.links = new Uint32Array(this.nodes.length * 4);
    this.nodes.forEach((n, i) => {
      this.bounds.set(n.min, i * 6); this.bounds.set(n.max, i * 6 + 3);
      this.links.set([n.skip, n.start, n.end, Number(n.leaf)], i * 4);
    });
    // Typed payload size, not a claim about engine-dependent JS object overhead.
    this.payloadBytes = this.order.byteLength + this.bounds.byteLength + this.links.byteLength;
  }

  query(min, max, selectedAxes = [0, 1, 2]) {
    const root = this.nodes[0];
    if (!root || selectedAxes.every(a => min[a] <= root.min[a] && max[a] >= root.max[a])) return this.triangles;
    const ids = [];
    for (let n = 0; n < this.nodes.length;) {
      const node = this.nodes[n];
      if (selectedAxes.some(a => node.min[a] > max[a] || node.max[a] < min[a])) { n = node.skip; continue; }
      if (node.leaf) for (let i = node.start; i < node.end; i++) {
        const id = this.order[i], t = this.triangles[id];
        if (selectedAxes.every(a => t.min[axes[a]] <= max[a] && t.max[axes[a]] >= min[a])) ids.push(id);
      }
      n++;
    }
    // Preserve legacy triangle traversal order, including parity tie handling.
    ids.sort((a, b) => a - b);
    return ids.map(id => this.triangles[id]);
  }

  // Boolean geometry queries need neither sorted candidates nor a result array.
  some(min, max, predicate) {
    for (let n = 0; n < this.nodes.length;) {
      const node = this.nodes[n];
      if (node.min.some((v,a) => v > max[a] || node.max[a] < min[a])) { n = node.skip; continue; }
      if (node.leaf) for (let i = node.start; i < node.end; i++) {
        const triangle = this.triangles[this.order[i]];
        if (axes.every((a,j) => triangle.min[a] <= max[j] && triangle.max[a] >= min[j]) && predicate(triangle)) return true;
      }
      n++;
    }
    return false;
  }

  gridRanges(grid, metrics, band) {
    const triangleRanges = new Int32Array(this.triangles.length * 6);
    const nodeRanges = new Int32Array(this.nodes.length * 6);
    const write = (data, id, min, max) => {
      for (let a = 0; a < 3; a++) {
        const r = geometryCoordRange(min[a], max[a], grid[axes[a]], band, metrics.origin[axes[a]], metrics.cellSize);
        data[id * 6 + a] = r[0]; data[id * 6 + 3 + a] = r[1];
      }
    };
    this.triangles.forEach((t, id) => write(triangleRanges, id, axes.map(a => t.min[a]), axes.map(a => t.max[a])));
    this.nodes.forEach((n, id) => write(nodeRanges, id, n.min, n.max));
    return { triangleRanges, nodeRanges };
  }

  nearestInCell(i, j, k, point, ranges, distanceSquared, counters) {
    let best = Infinity, tests = 0;
    const nr = ranges.nodeRanges, tr = ranges.triangleRanges, links = this.links, bounds = this.bounds;
    const x = point.x, y = point.y, z = point.z;
    for (let id = 0; id < this.nodes.length;) {
      const r = id * 6, l = id * 4;
      if (i < nr[r] || j < nr[r+1] || k < nr[r+2] || i > nr[r+3] || j > nr[r+4] || k > nr[r+5]) { id = links[l]; continue; }
      const dx = Math.max(0, bounds[r]-x, x-bounds[r+3]);
      const dy = Math.max(0, bounds[r+1]-y, y-bounds[r+4]);
      const dz = Math.max(0, bounds[r+2]-z, z-bounds[r+5]);
      if (dx*dx+dy*dy+dz*dz > best * (1 + 1e-12)) { id = links[l]; continue; }
      if (links[l+3]) for (let n = links[l+1]; n < links[l+2]; n++) {
        const t = this.order[n];
        const q = t * 6;
        if (i < tr[q] || j < tr[q+1] || k < tr[q+2] || i > tr[q+3] || j > tr[q+4] || k > tr[q+5]) continue;
        tests++;
        const triangle = this.triangles[t];
        best = Math.min(best, distanceSquared(point, triangle.a, triangle.b, triangle.c));
      }
      id++;
    }
    counters.triangleTests += tests;
    return Math.sqrt(best);
  }
}
