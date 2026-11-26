const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

export function buildCutCellSstWallData(topology, wallGeometry) {
  const data = wallGeometry.wallBuffer.slice(0), f = new Float32Array(data), u = new Uint32Array(data);
  let exteriorProbeWalls = 0;
  for (const [i, w] of wallGeometry.walls.entries()) {
    const owner = topology.cells[w.owner];
    const distance = -dot(owner.cutCell.centroid.map((v, a) => v - w.point[a]), w.normal);
    const physical = distance > owner.dx * 1e-10 && topology.cutCell.geometry.isFluidPoint(owner.cutCell.centroid);
    // Omega's internal wall-function row uses its own fluid sample location,
    // not the momentum operator's independent wall-law probe by accident.
    f[i * 20 + 11] = physical ? distance : w.sampleDistance;
    u[i * 20] = physical ? w.owner : w.sample;
    f[i * 20 + 16] = w.sampleDistance;
    if (!physical) exteriorProbeWalls++;
  }
  return { data, exteriorProbeWalls };
}

export function buildCutCellSstGradientWeights(t, wallGeometry, wallModel) {
  const weights = new Float32Array(3 * (t.edgeCount + wallGeometry.walls.length));
  for (const c of t.cells) {
    const id = c.globalIndex, rows = [], matrix = Array.from({ length: 3 }, () => [0, 0, 0]);
    const add = (index, delta, area) => {
      const norm2 = dot(delta, delta), w = area / (c.dx * c.dx * norm2);
      rows.push({ index, delta, w });
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) matrix[a][b] += w * delta[a] * delta[b];
    };
    for (let e = t.edgeOffsets[id]; e < t.edgeOffsets[id + 1]; e++) {
      const n = t.edges[e].neighbor;
      if (n !== 0xffffffff && t.edges[e].fluxArea > 0) add(e, t.cells[n].cutCell.centroid.map((v, a) => (v - c.cutCell.centroid[a]) / c.dx), t.edges[e].fluxArea);
    }
    for (let j = wallGeometry.offsets[id]; j < wallGeometry.offsets[id + 1]; j++) {
      const wall = wallGeometry.walls[j];
      add(t.edgeCount + j, wallModel === 'no-slip' ? wall.point.map((v, a) => (v - c.cutCell.centroid[a]) / c.dx) : wall.normal, wall.area);
    }
    // Neighbor and physical-wall rows share one scaled least-squares system.
    // This solver is experimental-only; the pressure gradient is untouched.
    const augmented = matrix.map((row, a) => [...row, ...[0, 1, 2].map(b => Number(a === b))]);
    for (let a = 0; a < 3; a++) {
      let pivot = a;
      for (let b = a + 1; b < 3; b++) if (Math.abs(augmented[b][a]) > Math.abs(augmented[pivot][a])) pivot = b;
      [augmented[a], augmented[pivot]] = [augmented[pivot], augmented[a]];
      if (!(Math.abs(augmented[a][a]) > 1e-12)) throw new Error('Rank-deficient physical SST gradient stencil');
      const divisor = augmented[a][a]; augmented[a] = augmented[a].map(v => v / divisor);
      for (let b = 0; b < 3; b++) if (b !== a) {
        const factor = augmented[b][a]; augmented[b] = augmented[b].map((v, j) => v - factor * augmented[a][j]);
      }
    }
    for (const row of rows) for (let a = 0; a < 3; a++) weights[row.index * 3 + a] = dot(augmented[a].slice(3), row.delta) * row.w / c.dx;
  }
  return weights;
}

// Euclidean distance to a convex polyhedron, not distance to its nearest
// infinite plane. Dykstra projection also handles points beyond edges/corners.
export function convexWallDistance(point, geometry) {
  const planes = geometry.planes;
  if (!planes?.length || !point.every(Number.isFinite)) throw new Error('Convex SST wall-distance geometry required');
  let q = [...point];
  const corrections = planes.map(() => [0, 0, 0]);
  const scale = Math.max(1e-12, ...point.map(Math.abs), ...planes.map(p => Math.abs(p.distance)));
  let converged = false;
  for (let sweep = 0; sweep < 1024; sweep++) {
    const old = [...q];
    for (let i = 0; i < planes.length; i++) {
      const p = planes[i], y = q.map((v, a) => v + corrections[i][a]);
      const excess = Math.max(0, dot(p.normal, y) - p.distance);
      q = y.map((v, a) => v - excess * p.normal[a]);
      corrections[i] = y.map((v, a) => v - q[a]);
    }
    if (Math.hypot(...q.map((v, a) => v - old[a])) < scale * 1e-12 &&
        planes.every(p => dot(p.normal, q) - p.distance < scale * 1e-10)) { converged = true; break; }
  }
  if (!converged) throw new Error('SST physical wall-distance projection did not converge');
  return Math.hypot(...q.map((v, a) => v - point[a]));
}

export function buildCutCellSstDistances(topology) {
  const geometry = topology.cutCell?.geometry;
  if (!geometry?.isFluidPoint) throw new Error('SST requires explicit Cut-cell geometry');
  const data = new Float32Array(topology.cellCount * 4);
  let volumeQuadratureCells = 0, minimumDistance = Infinity;
  const origin = ['x', 'y', 'z'].map(a => topology.sources[0].coreOrigin[a]);
  for (const c of topology.cells) {
    let distance = convexWallDistance(c.cutCell.centroid, geometry);
    if (!geometry.isFluidPoint(c.cutCell.centroid) || !(distance > c.dx * 1e-10)) {
      // The centroid of a nonconvex exterior-fluid portion may lie in solid.
      // Integrate positive distances over actual fluid samples, never abs(SDF)
      // or a half-cell floor. This approximation is explicitly reported.
      let sum = 0, count = 0;
      for (const n of [4, 8, 16]) {
        sum = 0; count = 0;
        for (let k = 0; k < n; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
          const p = [i, j, k].map((v, a) => origin[a] + ([c.i, c.j, c.k][a] + (v + .5) / n) * c.dx);
          if (geometry.isFluidPoint(p)) { sum += convexWallDistance(p, geometry); count++; }
        }
        if (count) break;
      }
      if (!count) throw new Error('SST wall distance needs a resolved fluid-volume quadrature; no distance floor is applied');
      distance = sum / count; volumeQuadratureCells++;
    }
    if (!(distance > 0 && Number.isFinite(distance) && Math.fround(distance) > 0)) throw new Error('Invalid physical SST distance');
    data[c.globalIndex * 4] = distance;
    minimumDistance = Math.min(minimumDistance, data[c.globalIndex * 4]);
  }
  return { data, diagnostics: { volumeQuadratureCells, minimumDistance,
    convention: 'Euclidean centroid distance; exterior-fluid quadrature when volume centroid is inside solid' } };
}

// Reuse the independently verified local source equations verbatim. Fail closed
// if that shader's library boundaries change.
export function cutCellSstShader(transport, sources, wallSource = '') {
  sources = sources.replace(/\r\n/g, '\n');
  const begin = sources.indexOf('struct Input '), end = sources.indexOf('@group', begin);
  const functions = sources.indexOf('fn closure('), last = sources.indexOf('@compute', functions);
  if ([begin, end, functions, last].some(i => i < 0) || transport.split('// SST_CLOSURE_LIBRARY').length !== 2) {
    throw new Error('Cut-cell SST shared source template changed');
  }
  transport = transport.replace('// SST_CLOSURE_LIBRARY', sources.slice(begin, end) + sources.slice(functions, last));
  if (transport.includes('// SST_WALL_LAW_LIBRARY')) {
    wallSource = wallSource.replace(/\r\n/g, '\n');
    const first = wallSource.indexOf('fn uPlus('), final = wallSource.indexOf('@compute', first);
    if (first < 0 || final < 0) throw new Error('Cut-cell SST shared wall-law template changed');
    transport = transport.replace('// SST_WALL_LAW_LIBRARY', wallSource.slice(first, final));
  }
  return transport;
}
