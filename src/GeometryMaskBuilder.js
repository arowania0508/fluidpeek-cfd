import * as THREE from "three";
import { geometryTriangleBvh, cachedGeometryTriangleBvh, shouldUseCpuDistanceBvh } from "./GeometryTriangleBvh.js";
import {classifyOrientedInterior} from './GeometryInsideClassifier.js';

const EPSILON = 1e-6;
const triangleBoundsCache = new WeakMap();
const exactTriangleCache = new WeakMap();

export function flattenIndex(i, j, k, grid) {
  return i + grid.x * (j + grid.y * k);
}

export function cellCenter(
  i,
  j,
  k,
  grid,
  target = new THREE.Vector3(),
  metrics = createGridMetrics(grid),
) {
  return target.set(
    metrics.origin.x + (i + 0.5) * metrics.cellSize,
    metrics.origin.y + (j + 0.5) * metrics.cellSize,
    metrics.origin.z + (k + 0.5) * metrics.cellSize,
  );
}

export function createSphereMask(grid, options = {}) {
  const sdf = createSphereSignedDistance(grid, options);
  return maskFromSignedDistance(sdf);
}

export function createSphereSignedDistance(grid, options = {}) {
  const metrics = createGridMetrics(grid, options);
  const radius = Number.isFinite(options.radius)
    ? options.radius
    : Math.min(grid.x, grid.y, grid.z) * metrics.cellSize * 0.18;
  const center = options.center || new THREE.Vector3(
    metrics.origin.x + grid.x * metrics.cellSize * 0.5,
    metrics.origin.y + grid.y * metrics.cellSize * 0.5,
    metrics.origin.z + grid.z * metrics.cellSize * 0.5,
  );
  const sdf = new Float32Array(grid.x * grid.y * grid.z);
  const p = new THREE.Vector3();

  for (let k = 0; k < grid.z; k += 1) {
    for (let j = 0; j < grid.y; j += 1) {
      for (let i = 0; i < grid.x; i += 1) {
        cellCenter(i, j, k, grid, p, metrics);
        sdf[flattenIndex(i, j, k, grid)] = p.distanceTo(center) - radius;
      }
    }
  }

  return sdf;
}

export function maskFromSignedDistance(sdf) {
  const mask = new Float32Array(sdf.length);
  for (let i = 0; i < sdf.length; i += 1) {
    mask[i] = sdf[i] > 0 ? 1 : 0;
  }
  return mask;
}

export function buildEmbeddedBoundaryMetrics(sdf, grid, {
  cellSize = 1,
  minimumFluidFraction = 0.125,
  retainFields = true,
} = {}) {
  if (!(sdf instanceof Float32Array) || sdf.length !== grid.x * grid.y * grid.z) {
    throw new Error("Embedded-boundary metrics require one signed-distance value per cell.");
  }
  const dx = Math.max(Number(cellSize) || 1, EPSILON);
  const minimum = Math.max(0.005, Math.min(0.2, Number(minimumFluidFraction) || 0.125));
  const count = sdf.length;
  const volumeFraction = retainFields ? new Float32Array(count) : null;
  const faceAperture = retainFields ? new Float32Array(count * 4) : null;
  const wallNormal = retainFields ? new Float32Array(count * 4) : null;
  let cutCells = 0;
  let stabilizedCells = 0;

  for (let k = 0; k < grid.z; k += 1) {
    for (let j = 0; j < grid.y; j += 1) {
      for (let i = 0; i < grid.x; i += 1) {
        const id = flattenIndex(i, j, k, grid);
        const fraction = sdfVolumeFraction(sdf[id], dx);
        const stabilizedFraction = fraction > 0 && fraction < minimum ? minimum : fraction;
        if (volumeFraction) volumeFraction[id] = stabilizedFraction;
        if (fraction > 0 && fraction < 1) {
          cutCells += 1;
          if (fraction < minimum) stabilizedCells += 1;
        }

        if (!retainFields) continue;
        const right = flattenIndex(Math.min(i + 1, grid.x - 1), j, k, grid);
        const top = flattenIndex(i, Math.min(j + 1, grid.y - 1), k, grid);
        const front = flattenIndex(i, j, Math.min(k + 1, grid.z - 1), grid);
        const offset = id * 4;
        faceAperture[offset] = sdfFaceAperture(sdf[id], sdf[right], dx);
        faceAperture[offset + 1] = sdfFaceAperture(sdf[id], sdf[top], dx);
        faceAperture[offset + 2] = sdfFaceAperture(sdf[id], sdf[front], dx);
        faceAperture[offset + 3] = stabilizedFraction;

        if (Math.abs(sdf[id]) <= 2.5 * dx) {
          const left = flattenIndex(Math.max(i - 1, 0), j, k, grid);
          const bottom = flattenIndex(i, Math.max(j - 1, 0), k, grid);
          const back = flattenIndex(i, j, Math.max(k - 1, 0), grid);
          const gx = sdf[right] - sdf[left];
          const gy = sdf[top] - sdf[bottom];
          const gz = sdf[front] - sdf[back];
          const length = Math.hypot(gx, gy, gz);
          if (length > EPSILON) {
            wallNormal[offset] = gx / length;
            wallNormal[offset + 1] = gy / length;
            wallNormal[offset + 2] = gz / length;
          }
          wallNormal[offset + 3] = Math.abs(sdf[id]);
        }
      }
    }
  }

  return {
    volumeFraction,
    faceAperture,
    wallNormal,
    stats: {
      method: "sdf-linear-interface-reconstruction",
      cutCells,
      stabilizedCells,
      minimumFluidFraction: minimum,
      fieldsRetained: !!retainFields,
      bytes: retainFields
        ? volumeFraction.byteLength + faceAperture.byteLength + wallNormal.byteLength
        : 0,
    },
  };
}

export function normalizeObjectToGrid(object, grid, fillRatio = 0.46) {
  object.updateWorldMatrix(true, true);
  const box = new THREE.Box3().setFromObject(object);
  if (box.isEmpty()) {
    return { scale: 1, size: new THREE.Vector3(), center: new THREE.Vector3() };
  }

  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, EPSILON);
  const targetDim = Math.min(grid.x, grid.y, grid.z) * fillRatio;
  const scale = targetDim / maxDim;

  object.scale.multiplyScalar(scale);
  object.position.addScaledVector(center, -scale);
  object.updateWorldMatrix(true, true);

  const normalizedBox = new THREE.Box3().setFromObject(object);
  return {
    scale,
    size: normalizedBox.getSize(new THREE.Vector3()),
    center: normalizedBox.getCenter(new THREE.Vector3()),
  };
}

export async function buildMaskFromObject(object, grid, {
  maxTriangles = 42000,
  surfaceThicknessCells = 0.7,
  fillInterior = true,
  sdfBandCells = 2.25,
  origin = null,
  cellSize = 1,
  retainEmbeddedBoundaryFields = false,
  minimumFluidFraction = 0.125,
  triangleRecords = null,
  spatialAcceleration = true,
  experimentalDistanceBackend = null,
  signal = null,
  onProgress = null,
} = {}) {
  throwIfAborted(signal);
  const metrics = createGridMetrics(grid, { origin, cellSize });
  object.updateWorldMatrix(true, true);
  const triangles = Array.isArray(triangleRecords)
    ? triangleRecords
    : collectExactGeometryTriangles(object);
  const interiorMask = new Float32Array(grid.x * grid.y * grid.z).fill(1);
  reportProgress(onProgress, "triangles", 0.02, {
    triangles: triangles.length,
    cells: interiorMask.length,
  });

  if (triangles.length === 0) {
    return {
      mask: interiorMask,
      sdf: new Float32Array(interiorMask.length).fill(Math.max(grid.x, grid.y, grid.z)),
      stats: {
        triangles: 0,
        solidCells: 0,
        mode: "empty",
        sdf: "empty",
      },
    };
  }

  const geometryBounds = triangleBoundsForRecords(triangles);
  const gridBounds = boundsForGrid(grid, metrics);
  const exclusionPaddingCells = Math.max(
    1.5,
    Number(surfaceThicknessCells) || 0,
    Number(sdfBandCells) || 0,
  ) + 1;
  const exclusionPadding = exclusionPaddingCells * metrics.cellSize;
  if (
    geometryBounds &&
    !boundsOverlapWithPadding(gridBounds, geometryBounds, exclusionPadding)
  ) {
    return createDisjointFluidResult(interiorMask, grid, metrics, geometryBounds, gridBounds, {
      retainEmbeddedBoundaryFields,
      minimumFluidFraction,
      sdfBandCells,
      triangles: triangles.length,
      onProgress,
    });
  }

  // Sign rays only need triangles whose transverse projection reaches the block.
  // Narrow-band distance and shell passes need triangles near the full block.
  // These conservative filters preserve the existing cell tests while avoiding
  // repeated work on unrelated parts of a large model.
  const filterStarted = performance.now();
  let tree = null;
  const candidates = (padding, selectedAxes) => {
    if (!spatialAcceleration || triangles.length < 2048) return triangles;
    padding = Math.max(0, Number(padding) || 0);
    // coordRange uses floor/ceil around cell centers, so this must be larger
    // than the physical block AABB. The original predicate remains authoritative.
    const min = ["x", "y", "z"].map(a => metrics.origin[a] - (padding + 0.5) * metrics.cellSize);
    const max = ["x", "y", "z"].map(a => metrics.origin[a] + (grid[a] + padding + 0.5) * metrics.cellSize);
    if (geometryBounds && selectedAxes.every(i => {
      const a = ["x", "y", "z"][i]; return min[i] <= geometryBounds.min[a] && max[i] >= geometryBounds.max[a];
    })) return triangles;
    tree ||= geometryTriangleBvh(triangles);
    return tree.query(min, max, selectedAxes);
  };
  let distanceTriangles = candidates(sdfBandCells, [0, 1, 2]).filter((triangle) => (
    triangleIntersectsGridAxes(triangle, grid, metrics, sdfBandCells, ["x", "y", "z"])
  ));
  if (distanceTriangles.length === triangles.length) distanceTriangles = triangles;
  const shellTriangles = candidates(surfaceThicknessCells, [0, 1, 2]).filter((triangle) => (
    triangleIntersectsGridAxes(triangle, grid, metrics, surfaceThicknessCells, ["x", "y", "z"])
  ));
  const filterMilliseconds = performance.now() - filterStarted;

  let interiorClassification=null;
  if (fillInterior) interiorClassification=await classifyOrientedInterior(interiorMask,grid,metrics,axis=>{
    const selected=[(axis+1)%3,(axis+2)%3];
    return candidates(0,selected).filter(triangle=>triangleIntersectsGridAxes(triangle,grid,metrics,0,selected.map(i=>['x','y','z'][i])));
  },{signal,yieldToBrowser,throwIfAborted,triangles});

  const distanceResult = await buildUnsignedDistanceField(
    distanceTriangles,
    grid,
    sdfBandCells,
    metrics,
    {
      signal,
      spatialAcceleration,
      distanceBackend: experimentalDistanceBackend,
      onProgress: (fraction, phase) => reportProgress(
        onProgress,
        phase,
        0.25 + 0.63 * fraction,
        { triangles: triangles.length, cells: interiorMask.length },
      ),
    },
  );
  const unsignedDistance = distanceResult.distances;
  throwIfAborted(signal);
  let signMode = "three-axis-oriented-crossing";

  if (!fillInterior) {
    await markSurfaceShell(interiorMask, shellTriangles, grid, surfaceThicknessCells, metrics, {
      signal,
      onProgress: (fraction) => reportProgress(
        onProgress,
        "surface-shell",
        0.88 + 0.05 * fraction,
        { triangles: triangles.length, cells: interiorMask.length },
      ),
    });
    signMode = "surface-shell-fallback";
  }

  const sdf = new Float32Array(interiorMask.length);
  const finiteFallbackDistance = Math.max(
    metrics.cellSize,
    Math.hypot(grid.x, grid.y, grid.z) * metrics.cellSize,
  );
  let minDistance = Infinity;
  let maxDistance = 0;
  let boundaryCells = 0;
  let finiteFallbackCells = 0;
  for (let i = 0; i < sdf.length; i += 1) {
    const rawDistance = unsignedDistance[i];
    const distance = Number.isFinite(rawDistance) && rawDistance >= 0
      ? rawDistance
      : finiteFallbackDistance;
    if (distance !== rawDistance) finiteFallbackCells += 1;
    sdf[i] = interiorMask[i] < 0.5 ? -distance : distance;
    minDistance = Math.min(minDistance, sdf[i]);
    maxDistance = Math.max(maxDistance, sdf[i]);
    if (distance <= 1.5 * metrics.cellSize) boundaryCells += 1;
    if ((i & 262143) === 0) {
      throwIfAborted(signal);
      reportProgress(onProgress, "finalize", 0.93 + 0.04 * i / Math.max(1, sdf.length), {
        triangles: triangles.length,
        cells: interiorMask.length,
      });
      await yieldToBrowser();
    }
  }

  throwIfAborted(signal);
  const mask = maskFromSignedDistance(sdf);
  const embeddedBoundary = buildEmbeddedBoundaryMetrics(sdf, grid, {
    cellSize: metrics.cellSize,
    retainFields: retainEmbeddedBoundaryFields,
    minimumFluidFraction,
  });

  const solidCells = countSolidCells(mask);
  reportProgress(onProgress, "complete", 1, {
    triangles: triangles.length,
    cells: interiorMask.length,
  });

  return {
    mask,
    sdf,
    embeddedBoundary,
    stats: {
      triangles: triangles.length,
      candidateTriangles: {
        interior: fillInterior ? triangles.length : 0,
        distance: distanceTriangles.length,
        shell: shellTriangles.length,
      },
      acceleration: { filter: tree ? "cpu-bvh" : "cpu-linear", filterMilliseconds,
        bvhPayloadBytes: tree?.payloadBytes || 0, ...distanceResult.stats },
      solidCells,
      interiorClassification,
      boundaryCells,
      mode: fillInterior ? "sdf-interior" : "sdf-surface-fallback",
      sdf: "exact-narrow-band+linear-fast-sweeping",
      signMode,
      sdfBandCells: Math.max(1, Number(sdfBandCells) || 1),
      finiteFallbackCells,
      cellSize: metrics.cellSize,
      distanceUnit: metrics.cellSize === 1 && !origin ? "grid-cell" : "m",
      minDistance,
      maxDistance,
      embeddedBoundary: embeddedBoundary.stats,
    },
  };
}

function sdfVolumeFraction(phi, dx) {
  const halfDiagonal = 0.8660254037844386 * dx;
  if (phi <= -halfDiagonal) return 0;
  if (phi >= halfDiagonal) return 1;
  const t = Math.max(0, Math.min(1, 0.5 + phi / (2 * halfDiagonal)));
  return t * t * (3 - 2 * t);
}

function sdfFaceAperture(centerPhi, neighborPhi, dx) {
  const facePhi = 0.5 * (centerPhi + neighborPhi);
  const halfDiagonal = 0.7071067811865476 * dx;
  if (facePhi <= -halfDiagonal) return 0;
  if (facePhi >= halfDiagonal) return 1;
  const t = Math.max(0, Math.min(1, 0.5 + facePhi / (2 * halfDiagonal)));
  return t * t * (3 - 2 * t);
}

function createGridMetrics(grid, { origin = null, cellSize = 1 } = {}) {
  const spacing = Math.max(Number(cellSize) || 1, EPSILON);
  return {
    cellSize: spacing,
    origin: new THREE.Vector3(
      Number.isFinite(origin?.x) ? origin.x : -grid.x * spacing * 0.5,
      Number.isFinite(origin?.y) ? origin.y : -grid.y * spacing * 0.5,
      Number.isFinite(origin?.z) ? origin.z : -grid.z * spacing * 0.5,
    ),
  };
}

async function buildUnsignedDistanceField(
  triangles,
  grid,
  bandCells,
  metrics,
  { signal = null, onProgress = null, spatialAcceleration = true, distanceBackend = null } = {},
) {
  const band = Math.max(1, Number(bandCells) || 1);
  let distances;
  const p = new THREE.Vector3();
  const started = performance.now(), counters = { triangleTests: 0 };
  let backend = "cpu-triangle-raster", backendStats = null;
  if (distanceBackend && triangles.length) {
    const result = await distanceBackend.seed(triangles, grid, band, metrics, { signal });
    distances = result.distances; backendStats = result.stats; backend = "gpu-bvh-experimental";
    if (!(distances instanceof Float32Array) || distances.length !== grid.x * grid.y * grid.z) {
      throw new Error("Invalid geometry distance backend output");
    }
  } else {
    distances = new Float32Array(grid.x * grid.y * grid.z).fill(Infinity);
  }
  // Measurements favor rasterization on sparse/small blocks. Use BVH nearest
  // search only when overlap density can amortize tree/range construction.
  let estimatedRasterTests = 0;
  if (!distanceBackend && spatialAcceleration && triangles.length >= 16384) {
    for (const t of triangles) {
      let cells = 1;
      for (const a of ["x", "y", "z"]) {
        const [lo, hi] = coordRange(t.min[a], t.max[a], grid[a], band, metrics.origin[a], metrics.cellSize);
        cells *= Math.max(0, hi - lo + 1);
      }
      estimatedRasterTests += cells;
    }
  }
  const useBvh = spatialAcceleration === "bvh" || shouldUseCpuDistanceBvh(triangles.length, distances.length, estimatedRasterTests, !!cachedGeometryTriangleBvh(triangles));
  const tree = !distanceBackend && spatialAcceleration && triangles.length >= 256 && useBvh ? geometryTriangleBvh(triangles) : null;
  if (tree) {
    backend = "cpu-bvh";
    const ranges = tree.gridRanges(grid, metrics, band);
    for (let k = 0; k < grid.z; k++) {
      for (let j = 0; j < grid.y; j++) for (let i = 0; i < grid.x; i++) {
        cellCenter(i, j, k, grid, p, metrics);
        distances[flattenIndex(i, j, k, grid)] = tree.nearestInCell(i, j, k, p, ranges, pointTriangleDistanceSq, counters);
      }
      if ((k & 7) === 0) {
        throwIfAborted(signal); onProgress?.(0.52 * (k + 1) / grid.z, "surface-distance"); await yieldToBrowser();
      }
    }
  }

  for (let t = 0; !tree && !distanceBackend && t < triangles.length; t += 1) {
    throwIfAborted(signal);
    const triangle = triangles[t];
    const [i0, i1] = coordRange(
      triangle.min.x,
      triangle.max.x,
      grid.x,
      band,
      metrics.origin.x,
      metrics.cellSize,
    );
    const [j0, j1] = coordRange(
      triangle.min.y,
      triangle.max.y,
      grid.y,
      band,
      metrics.origin.y,
      metrics.cellSize,
    );
    const [k0, k1] = coordRange(
      triangle.min.z,
      triangle.max.z,
      grid.z,
      band,
      metrics.origin.z,
      metrics.cellSize,
    );

    for (let k = k0; k <= k1; k += 1) {
      for (let j = j0; j <= j1; j += 1) {
        for (let i = i0; i <= i1; i += 1) {
          const id = flattenIndex(i, j, k, grid);
          cellCenter(i, j, k, grid, p, metrics);
          counters.triangleTests++;
          const distance = Math.sqrt(
            pointTriangleDistanceSq(p, triangle.a, triangle.b, triangle.c),
          );
          if (distance < distances[id]) distances[id] = distance;
        }
      }
    }

    if ((t & 127) === 0) {
      onProgress?.(
        0.52 * t / Math.max(1, triangles.length),
        "surface-distance",
      );
      await yieldToBrowser();
    }
  }

  const seedMilliseconds = performance.now() - started;
  onProgress?.(0.52, "distance-propagation");
  await propagateUnsignedDistance(distances, grid, metrics.cellSize, {
    signal,
    onProgress: (fraction) => onProgress?.(
      0.52 + 0.48 * fraction,
      "distance-propagation",
    ),
  });
  return { distances, stats: { distanceBackend: backend, seedMilliseconds, triangleTests: distanceBackend ? null : counters.triangleTests,
    distanceBvhPayloadBytes: tree?.payloadBytes || 0, estimatedRasterTests, gpu: backendStats } };
}

async function propagateUnsignedDistance(
  distances,
  grid,
  cellSize,
  { signal = null, onProgress = null } = {},
) {
  const fixed = new Uint8Array(distances.length);
  let seedCount = 0;
  for (let id = 0; id < distances.length; id += 1) {
    if (Number.isFinite(distances[id])) {
      fixed[id] = 1;
      seedCount += 1;
    }
  }
  if (seedCount === 0) {
    onProgress?.(1);
    return;
  }

  const plane = grid.x * grid.y;
  const directions = [
    [1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1],
    [1, 1, -1], [-1, 1, -1], [1, -1, -1], [-1, -1, -1],
  ];
  let completedPlanes = 0;
  const totalPlanes = directions.length * grid.z;

  for (const [di, dj, dk] of directions) {
    for (let kStep = 0; kStep < grid.z; kStep += 1) {
      const k = dk > 0 ? kStep : grid.z - 1 - kStep;
      for (let jStep = 0; jStep < grid.y; jStep += 1) {
        const j = dj > 0 ? jStep : grid.y - 1 - jStep;
        const row = grid.x * (j + grid.y * k);
        for (let iStep = 0; iStep < grid.x; iStep += 1) {
          const i = di > 0 ? iStep : grid.x - 1 - iStep;
          const id = row + i;
          if (fixed[id]) continue;

          const xDistance = Math.min(
            i > 0 ? distances[id - 1] : Infinity,
            i + 1 < grid.x ? distances[id + 1] : Infinity,
          );
          const yDistance = Math.min(
            j > 0 ? distances[id - grid.x] : Infinity,
            j + 1 < grid.y ? distances[id + grid.x] : Infinity,
          );
          const zDistance = Math.min(
            k > 0 ? distances[id - plane] : Infinity,
            k + 1 < grid.z ? distances[id + plane] : Infinity,
          );
          const candidate = solveEikonalDistance(
            xDistance,
            yDistance,
            zDistance,
            cellSize,
          );
          if (candidate + EPSILON < distances[id]) distances[id] = candidate;
        }
      }

      completedPlanes += 1;
      if ((completedPlanes & 7) === 0 || completedPlanes === totalPlanes) {
        throwIfAborted(signal);
        onProgress?.(completedPlanes / Math.max(1, totalPlanes));
        await yieldToBrowser();
      }
    }
  }
}

function solveEikonalDistance(xDistance, yDistance, zDistance, cellSize) {
  let a = xDistance;
  let b = yDistance;
  let c = zDistance;
  if (a > b) [a, b] = [b, a];
  if (b > c) [b, c] = [c, b];
  if (a > b) [a, b] = [b, a];
  if (!Number.isFinite(a)) return Infinity;

  const h = Math.max(Number(cellSize) || 0, EPSILON);
  let distance = a + h;
  if (Number.isFinite(b) && distance > b) {
    const discriminant = Math.max(0, 2 * h * h - (a - b) * (a - b));
    distance = 0.5 * (a + b + Math.sqrt(discriminant));
  }
  if (Number.isFinite(c) && distance > c) {
    const discriminant = Math.max(
      0,
      3 * h * h -
        (a - b) * (a - b) -
        (a - c) * (a - c) -
        (b - c) * (b - c),
    );
    distance = (a + b + c + Math.sqrt(discriminant)) / 3;
  }
  return distance;
}

export function collectExactGeometryTriangles(object) {
  object.updateWorldMatrix?.(true,true);
  const signature=[];
  object.traverse(node=>{
    if(!node.isMesh||!node.geometry?.attributes?.position)return;
    const p=node.geometry.getAttribute('position'),index=node.geometry.index;
    signature.push(node.geometry,p,p.array,p.version,p.count,index,index?.array,index?.version,index?.count,...(node.matrixWorld?.elements||[]));
  });
  const previous=exactTriangleCache.get(object);
  if(previous&&previous.signature.length===signature.length&&signature.every((v,i)=>Object.is(v,previous.signature[i])))return previous.records;
  // A triangle quota leaves holes in the surface and is not a valid solid mask.
  const records=collectGeometryTriangles(object,Number.MAX_SAFE_INTEGER);
  exactTriangleCache.set(object,{signature,records});return records;
}

export function collectGeometryTriangles(object, maxTriangles = 42000) {
  const meshes = [];
  object.traverse((node) => {
    if (node.isMesh && node.geometry?.attributes?.position) {
      const position = node.geometry.getAttribute("position");
      const index = node.geometry.index;
      const triangleCount = index
        ? Math.floor(index.count / 3)
        : Math.floor(position.count / 3);
      if (triangleCount > 0) meshes.push({ node, position, index, triangleCount });
    }
  });

  const triangleLimit = Math.max(1, Math.floor(Number(maxTriangles) || 42000));
  const quotas = allocateTriangleQuotas(meshes, triangleLimit);
  const triangles = [];
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const c = new THREE.Vector3();

  for (let meshIndex = 0; meshIndex < meshes.length; meshIndex += 1) {
    const { node, position, index, triangleCount } = meshes[meshIndex];
    const matrix = node.matrixWorld;
    const quota = quotas[meshIndex];
    for (let sample = 0; sample < quota; sample += 1) {
      const t = quota >= triangleCount
        ? sample
        : quota === 1
          ? Math.floor(triangleCount * 0.5)
          : Math.round(sample * (triangleCount - 1) / (quota - 1));
      const i0 = index ? index.getX(t * 3) : t * 3;
      const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;
      a.fromBufferAttribute(position, i0).applyMatrix4(matrix);
      b.fromBufferAttribute(position, i1).applyMatrix4(matrix);
      c.fromBufferAttribute(position, i2).applyMatrix4(matrix);

      triangles.push(makeTriangleRecord(a, b, c));
    }
  }

  return triangles;
}

function allocateTriangleQuotas(meshes, limit) {
  const counts = meshes.map((mesh) => mesh.triangleCount);
  const total = counts.reduce((sum, count) => sum + count, 0);
  if (total <= limit) return counts;

  const quotas = new Array(meshes.length).fill(0);
  const activeCount = counts.filter((count) => count > 0).length;
  const minimumPerComponent = activeCount <= limit
    ? Math.max(1, Math.min(32, Math.floor(limit / Math.max(1, activeCount * 4))))
    : 0;
  for (let index = 0; index < counts.length; index += 1) {
    quotas[index] = Math.min(counts[index], minimumPerComponent);
  }

  let remaining = Math.max(0, limit - quotas.reduce((sum, quota) => sum + quota, 0));
  const residualTotal = counts.reduce(
    (sum, count, index) => sum + Math.max(0, count - quotas[index]),
    0,
  );
  const fractions = [];
  if (remaining > 0 && residualTotal > 0) {
    for (let index = 0; index < counts.length; index += 1) {
      const residual = Math.max(0, counts[index] - quotas[index]);
      const exactShare = remaining * residual / residualTotal;
      const addition = Math.min(residual, Math.floor(exactShare));
      quotas[index] += addition;
      fractions.push({ index, fraction: exactShare - addition, residual });
    }
    remaining = Math.max(0, limit - quotas.reduce((sum, quota) => sum + quota, 0));
  }

  fractions.sort((left, right) => (
    right.fraction - left.fraction || right.residual - left.residual || left.index - right.index
  ));
  while (remaining > 0) {
    let progressed = false;
    for (const candidate of fractions) {
      if (quotas[candidate.index] >= counts[candidate.index]) continue;
      quotas[candidate.index] += 1;
      remaining -= 1;
      progressed = true;
      if (remaining === 0) break;
    }
    if (!progressed) break;
  }
  return quotas;
}

function makeTriangleRecord(a, b, c) {
  const ta = a.clone();
  const tb = b.clone();
  const tc = c.clone();
  return {
    a: ta,
    b: tb,
    c: tc,
    min: new THREE.Vector3(
      Math.min(ta.x, tb.x, tc.x),
      Math.min(ta.y, tb.y, tc.y),
      Math.min(ta.z, tb.z, tc.z),
    ),
    max: new THREE.Vector3(
      Math.max(ta.x, tb.x, tc.x),
      Math.max(ta.y, tb.y, tc.y),
      Math.max(ta.z, tb.z, tc.z),
    ),
  };
}

async function markSurfaceShell(
  mask,
  triangles,
  grid,
  thicknessCells,
  metrics,
  { signal = null, onProgress = null } = {},
) {
  const thicknessInCells = Math.max(0.45, thicknessCells);
  const thickness = thicknessInCells * metrics.cellSize;
  const thicknessSq = thickness * thickness;
  const p = new THREE.Vector3();

  for (let t = 0; t < triangles.length; t += 1) {
    throwIfAborted(signal);
    const triangle = triangles[t];
    const [i0, i1] = coordRange(
      triangle.min.x,
      triangle.max.x,
      grid.x,
      thicknessInCells,
      metrics.origin.x,
      metrics.cellSize,
    );
    const [j0, j1] = coordRange(
      triangle.min.y,
      triangle.max.y,
      grid.y,
      thicknessInCells,
      metrics.origin.y,
      metrics.cellSize,
    );
    const [k0, k1] = coordRange(
      triangle.min.z,
      triangle.max.z,
      grid.z,
      thicknessInCells,
      metrics.origin.z,
      metrics.cellSize,
    );

    for (let k = k0; k <= k1; k += 1) {
      for (let j = j0; j <= j1; j += 1) {
        for (let i = i0; i <= i1; i += 1) {
          cellCenter(i, j, k, grid, p, metrics);
          if (pointTriangleDistanceSq(p, triangle.a, triangle.b, triangle.c) <= thicknessSq) {
            mask[flattenIndex(i, j, k, grid)] = 0;
          }
        }
      }
    }

    if ((t & 255) === 0) {
      onProgress?.(t / Math.max(1, triangles.length));
      await yieldToBrowser();
    }
  }
  onProgress?.(1);
}

function coordRange(minCoord, maxCoord, count, padCells, origin, cellSize) {
  const minIndex = Math.max(
    0,
    Math.floor((minCoord - origin) / cellSize - 0.5 - padCells),
  );
  const maxIndex = Math.min(
    count - 1,
    Math.ceil((maxCoord - origin) / cellSize - 0.5 + padCells),
  );
  return [minIndex, maxIndex];
}

function triangleIntersectsGridAxes(triangle, grid, metrics, padCells, axes) {
  for (const axis of axes) {
    const [minimum, maximum] = coordRange(
      triangle.min[axis],
      triangle.max[axis],
      grid[axis],
      Math.max(0, Number(padCells) || 0),
      metrics.origin[axis],
      metrics.cellSize,
    );
    if (minimum > maximum) return false;
  }
  return true;
}

function triangleBoundsForRecords(triangles) {
  const cached = triangleBoundsCache.get(triangles);
  if (cached) return cached;
  if (!triangles.length) return null;
  const bounds = {
    min: { x: Infinity, y: Infinity, z: Infinity },
    max: { x: -Infinity, y: -Infinity, z: -Infinity },
  };
  for (const triangle of triangles) {
    for (const axis of ["x", "y", "z"]) {
      bounds.min[axis] = Math.min(bounds.min[axis], triangle.min[axis]);
      bounds.max[axis] = Math.max(bounds.max[axis], triangle.max[axis]);
    }
  }
  triangleBoundsCache.set(triangles, bounds);
  return bounds;
}

function boundsForGrid(grid, metrics) {
  return {
    min: {
      x: metrics.origin.x,
      y: metrics.origin.y,
      z: metrics.origin.z,
    },
    max: {
      x: metrics.origin.x + grid.x * metrics.cellSize,
      y: metrics.origin.y + grid.y * metrics.cellSize,
      z: metrics.origin.z + grid.z * metrics.cellSize,
    },
  };
}

function boundsOverlapWithPadding(left, right, padding) {
  const pad = Math.max(0, Number(padding) || 0);
  return left.min.x <= right.max.x + pad && left.max.x >= right.min.x - pad &&
    left.min.y <= right.max.y + pad && left.max.y >= right.min.y - pad &&
    left.min.z <= right.max.z + pad && left.max.z >= right.min.z - pad;
}

function boundsDistance(left, right) {
  const separation = (axis) => Math.max(
    0,
    left.min[axis] - right.max[axis],
    right.min[axis] - left.max[axis],
  );
  return Math.hypot(separation("x"), separation("y"), separation("z"));
}

function createDisjointFluidResult(
  mask,
  grid,
  metrics,
  geometryBounds,
  gridBounds,
  {
    retainEmbeddedBoundaryFields,
    minimumFluidFraction,
    sdfBandCells,
    triangles,
    onProgress,
  },
) {
  const minimum = Math.max(0.005, Math.min(0.2, Number(minimumFluidFraction) || 0.125));
  const fallbackDistance = Math.max(
    metrics.cellSize,
    boundsDistance(gridBounds, geometryBounds),
    (Math.max(1, Number(sdfBandCells) || 1) + 1) * metrics.cellSize,
  );
  const sdf = new Float32Array(mask.length).fill(fallbackDistance);
  const volumeFraction = retainEmbeddedBoundaryFields
    ? new Float32Array(mask.length).fill(1)
    : null;
  const faceAperture = retainEmbeddedBoundaryFields
    ? new Float32Array(mask.length * 4).fill(1)
    : null;
  const wallNormal = retainEmbeddedBoundaryFields
    ? new Float32Array(mask.length * 4)
    : null;
  const embeddedBoundary = {
    volumeFraction,
    faceAperture,
    wallNormal,
    stats: {
      method: "sdf-linear-interface-reconstruction",
      cutCells: 0,
      stabilizedCells: 0,
      minimumFluidFraction: minimum,
      fieldsRetained: !!retainEmbeddedBoundaryFields,
      bytes: retainEmbeddedBoundaryFields
        ? volumeFraction.byteLength + faceAperture.byteLength + wallNormal.byteLength
        : 0,
    },
  };
  reportProgress(onProgress, "complete", 1, { triangles, cells: mask.length });
  return {
    mask,
    sdf,
    embeddedBoundary,
    stats: {
      triangles,
      candidateTriangles: { interior: 0, distance: 0, shell: 0 },
      solidCells: 0,
      boundaryCells: 0,
      mode: "disjoint-full-fluid",
      sdf: "disjoint-full-fluid",
      signMode: "disjoint-aabb",
      sdfBandCells: Math.max(1, Number(sdfBandCells) || 1),
      finiteFallbackCells: mask.length,
      cellSize: metrics.cellSize,
      distanceUnit: metrics.cellSize === 1 && metrics.origin.x === -grid.x * 0.5
        ? "grid-cell"
        : "m",
      minDistance: fallbackDistance,
      maxDistance: fallbackDistance,
      embeddedBoundary: embeddedBoundary.stats,
    },
  };
}

function pointTriangleDistanceSq(p, a, b, c) {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const abz = b.z - a.z;
  const acx = c.x - a.x;
  const acy = c.y - a.y;
  const acz = c.z - a.z;
  const apx = p.x - a.x;
  const apy = p.y - a.y;
  const apz = p.z - a.z;
  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) return p.distanceToSquared(a);

  const bpx = p.x - b.x;
  const bpy = p.y - b.y;
  const bpz = p.z - b.z;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) return p.distanceToSquared(b);

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    const dx = apx - abx * v;
    const dy = apy - aby * v;
    const dz = apz - abz * v;
    return dx * dx + dy * dy + dz * dz;
  }

  const cpx = p.x - c.x;
  const cpy = p.y - c.y;
  const cpz = p.z - c.z;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) return p.distanceToSquared(c);

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    const dx = apx - acx * w;
    const dy = apy - acy * w;
    const dz = apz - acz * w;
    return dx * dx + dy * dy + dz * dz;
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const bcx = c.x - b.x;
    const bcy = c.y - b.y;
    const bcz = c.z - b.z;
    const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    const dx = bpx - bcx * w;
    const dy = bpy - bcy * w;
    const dz = bpz - bcz * w;
    return dx * dx + dy * dy + dz * dz;
  }

  const nx = aby * acz - abz * acy;
  const ny = abz * acx - abx * acz;
  const nz = abx * acy - aby * acx;
  const normalLengthSq = nx * nx + ny * ny + nz * nz;
  const scaleSq=(abx*abx+aby*aby+abz*abz)*(acx*acx+acy*acy+acz*acz);
  if (normalLengthSq <= Number.EPSILON * Number.EPSILON * scaleSq) {
    return Math.min(
      p.distanceToSquared(a),
      p.distanceToSquared(b),
      p.distanceToSquared(c),
    );
  }
  const signedPlaneDistance = apx * nx + apy * ny + apz * nz;
  return signedPlaneDistance * signedPlaneDistance / normalLengthSq;
}

function countSolidCells(mask) {
  let count = 0;
  for (let i = 0; i < mask.length; i += 1) {
    if (mask[i] < 0.5) count += 1;
  }
  return count;
}

function reportProgress(callback, phase, fraction, details = {}) {
  if (typeof callback !== "function") return;
  callback({
    phase,
    fraction: Math.max(0, Math.min(1, Number(fraction) || 0)),
    ...details,
  });
}

function throwIfAborted(signal) {
  if (!signal?.aborted) return;
  const error = new Error("SDF construction was cancelled.");
  error.name = "AbortError";
  throw error;
}

function yieldToBrowser() {
  if (typeof globalThis.scheduler?.yield === "function") {
    return globalThis.scheduler.yield();
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}
