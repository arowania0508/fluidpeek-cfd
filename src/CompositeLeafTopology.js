import { buildCompositePressureGeometry } from "./CompositePressureGeometry.js?v=20261022-momentum1";

const AXES = Object.freeze(["x", "y", "z"]);
const INVALID_INDEX = 0xffffffff;
const CELL_STRIDE_WORDS = 8;
const EDGE_STRIDE_WORDS = 4;

export const COMPOSITE_CELL_FLAGS = Object.freeze({
  PRESSURE_DIRICHLET: 1,
  PRESSURE_GRADIENT_REQUIRED: 2,
});

export const COMPOSITE_EDGE_KINDS = Object.freeze({
  INTERIOR: 0,
  DOMAIN_BOUNDARY: 1,
  SOLID_BOUNDARY: 2,
});

function finite(value, fallback = 0) {
  return Number.isFinite(Number(value)) ? Number(value) : fallback;
}

function cellKey(i, j, k) {
  return `${i},${j},${k}`;
}

function cellIndex(i, j, k, grid) {
  return i + grid.x * (j + grid.y * k);
}

function smoothFluidFraction(phi, dx) {
  const halfDiagonal = 0.8660254037844386 * dx;
  const t = Math.max(0, Math.min(1, 0.5 + finite(phi, dx * 4) / (2 * halfDiagonal)));
  return t * t * (3 - 2 * t);
}

function normalizeFlow(flow) {
  const value = String(flow || "+x").trim().toLowerCase();
  const axisName = value.endsWith("y") ? "y" : value.endsWith("z") ? "z" : "x";
  return {
    axis: AXES.indexOf(axisName),
    positive: !value.startsWith("-"),
  };
}

function coreDescriptor({ id, level, patch = null, solver, priority = 0 }) {
  if (!solver?.grid || !solver?.domain) {
    throw new Error(`Composite pressure source ${id} is missing its grid or domain.`);
  }
  const halo = patch ? Math.max(0, Math.floor(finite(patch.haloCells, 0))) : 0;
  const storageGrid = { ...solver.grid };
  const inferredCore = {
    x: storageGrid.x - halo * 2,
    y: storageGrid.y - halo * 2,
    z: storageGrid.z - halo * 2,
  };
  const coreGrid = patch?.grid
    ? { ...patch.grid }
    : inferredCore;
  if (AXES.some((axis) => !(coreGrid[axis] > 0))) {
    throw new Error(`Composite pressure source ${id} has an invalid core grid.`);
  }
  const dx = Math.max(finite(patch?.dx ?? solver.domain.cellSize ?? solver.options?.dx, 0), 1e-12);
  const storageOrigin = solver.domain.origin;
  const coreOrigin = patch?.domain?.origin || {
    x: finite(storageOrigin.x) + halo * dx,
    y: finite(storageOrigin.y) + halo * dx,
    z: finite(storageOrigin.z) + halo * dx,
  };
  const expectedStorage = {
    x: coreGrid.x + halo * 2,
    y: coreGrid.y + halo * 2,
    z: coreGrid.z + halo * 2,
  };
  if (AXES.some((axis) => expectedStorage[axis] !== storageGrid[axis])) {
    throw new Error(
      `Composite pressure source ${id} core/halo dimensions do not match its GPU storage grid.`,
    );
  }
  const count = storageGrid.x * storageGrid.y * storageGrid.z;
  const mask = solver.currentMask;
  const sdf = solver.currentSdf;
  if (!(mask instanceof Float32Array) || mask.length !== count) {
    throw new Error(`Composite pressure source ${id} has no CPU mirror of its solid mask.`);
  }
  if (!(sdf instanceof Float32Array) || sdf.length !== count) {
    throw new Error(`Composite pressure source ${id} has no CPU mirror of its signed-distance field.`);
  }
  return {
    id,
    level,
    patch,
    solver,
    priority,
    halo,
    dx,
    coreGrid,
    storageGrid,
    coreOrigin: { ...coreOrigin },
    mask,
    sdf,
  };
}

export function createCompositeSourceDescriptors(plan, runtimeCache, baseSolver) {
  const sources = [coreDescriptor({
    id: "adaptive-base",
    level: 0,
    solver: baseSolver,
    priority: 0,
  })];
  for (const patch of plan?.patches || []) {
    const solver = runtimeCache?.solvers?.get?.(patch.id)?.solver;
    if (!solver) throw new Error(`Composite pressure solver is missing block ${patch.id}.`);
    const focusPriority = patch.surfaceBlock ? 30 : patch.wakeBlock ? 20 : patch.transitionBlock ? 10 : 0;
    sources.push(coreDescriptor({
      id: patch.id,
      level: Math.max(1, Math.floor(finite(patch.level, 1))),
      patch,
      solver,
      priority: focusPriority,
    }));
  }
  return sources;
}

function chooseOwner(current, candidate) {
  if (!current) return candidate;
  if (candidate.priority !== current.priority) {
    return candidate.priority > current.priority ? candidate : current;
  }
  return candidate.source.id.localeCompare(current.source.id) < 0 ? candidate : current;
}

function createLevelMaps(sources, baseOrigin, baseDx, maximumLevel) {
  const levels = Array.from({ length: maximumLevel + 1 }, () => new Map());
  let duplicateCells = 0;
  for (const source of sources) {
    const expectedDx = baseDx / (2 ** source.level);
    if (Math.abs(source.dx - expectedDx) > Math.max(expectedDx, source.dx) * 2e-5) {
      throw new Error(
        `Composite pressure requires 2:1 spacing; ${source.id} has dx=${source.dx}, expected ${expectedDx}.`,
      );
    }
    const start = {};
    for (const axis of AXES) {
      start[axis] = Math.round((source.coreOrigin[axis] - baseOrigin[axis]) / source.dx);
      const alignmentError = Math.abs(
        baseOrigin[axis] + start[axis] * source.dx - source.coreOrigin[axis],
      );
      if (alignmentError > source.dx * 2e-5) {
        throw new Error(`Composite pressure block ${source.id} is not aligned on the level lattice.`);
      }
    }
    source.latticeStart = { ...start };
    for (let k = 0; k < source.coreGrid.z; k += 1) {
      for (let j = 0; j < source.coreGrid.y; j += 1) {
        for (let i = 0; i < source.coreGrid.x; i += 1) {
          const gi = start.x + i;
          const gj = start.y + j;
          const gk = start.z + k;
          const localIndex = cellIndex(
            i + source.halo,
            j + source.halo,
            k + source.halo,
            source.storageGrid,
          );
          const candidate = {
            source,
            priority: source.priority,
            level: source.level,
            i: gi,
            j: gj,
            k: gk,
            localIndex,
            mask: source.mask[localIndex],
            sdf: source.sdf[localIndex],
            dx: source.dx,
            globalIndex: INVALID_INDEX,
          };
          const key = cellKey(gi, gj, gk);
          const current = levels[source.level].get(key);
          if (current) duplicateCells += 1;
          levels[source.level].set(key, chooseOwner(current, candidate));
        }
      }
    }
  }
  return { levels, duplicateCells };
}

function removeCoveredParents(levels) {
  const covered = Array.from({ length: levels.length }, () => new Set());
  for (let level = levels.length - 1; level > 0; level -= 1) {
    for (const cell of levels[level].values()) {
      covered[level - 1].add(cellKey(
        Math.floor(cell.i / 2),
        Math.floor(cell.j / 2),
        Math.floor(cell.k / 2),
      ));
    }
  }
  return levels.map((cells, level) => {
    const leaf = new Map();
    for (const [key, cell] of cells) {
      if (!covered[level].has(key)) leaf.set(key, cell);
    }
    return leaf;
  });
}

function findFaceNeighbors(cell, axis, positive, leaves) {
  const coordinate = [cell.i, cell.j, cell.k];
  coordinate[axis] += positive ? 1 : -1;
  const same = leaves[cell.level]?.get(cellKey(...coordinate));
  if (same) return [same];

  const finer = leaves[cell.level + 1];
  if (finer) {
    const faceCoordinate = positive
      ? 2 * ([cell.i, cell.j, cell.k][axis] + 1)
      : 2 * [cell.i, cell.j, cell.k][axis] - 1;
    const transverse = AXES.map((_, index) => index).filter((index) => index !== axis);
    const found = [];
    for (let a = 0; a < 2; a += 1) {
      for (let b = 0; b < 2; b += 1) {
        const fineCoordinate = [cell.i * 2, cell.j * 2, cell.k * 2];
        fineCoordinate[axis] = faceCoordinate;
        fineCoordinate[transverse[0]] += a;
        fineCoordinate[transverse[1]] += b;
        const neighbor = finer.get(cellKey(...fineCoordinate));
        if (neighbor) found.push(neighbor);
      }
    }
    if (found.length) return found;
  }

  const coarser = leaves[cell.level - 1];
  if (coarser) {
    const axisCoordinate = [cell.i, cell.j, cell.k][axis];
    const aligned = positive ? (axisCoordinate + 1) % 2 === 0 : axisCoordinate % 2 === 0;
    if (aligned) {
      const coarseCoordinate = [
        Math.floor(cell.i / 2),
        Math.floor(cell.j / 2),
        Math.floor(cell.k / 2),
      ];
      coarseCoordinate[axis] = positive
        ? Math.floor((axisCoordinate + 1) / 2)
        : Math.floor(axisCoordinate / 2) - 1;
      const neighbor = coarser.get(cellKey(...coarseCoordinate));
      if (neighbor) return [neighbor];
    }
  }
  return [];
}

function faceAtDomainBoundary(cell, axis, positive, baseGrid) {
  const scale = 2 ** cell.level;
  const coordinate = [cell.i, cell.j, cell.k][axis];
  return positive
    ? coordinate + 1 === baseGrid[AXES[axis]] * scale
    : coordinate === 0;
}

function packEdgeMeta(axis, positive, kind) {
  return (axis & 3) | (positive ? 4 : 0) | ((kind & 3) << 3);
}

function isOutletCell(cell, baseGrid, flow) {
  return faceAtDomainBoundary(cell, flow.axis, flow.positive, baseGrid);
}

function buildEdges(cells, leaves, baseGrid, flow, facePressureBoundary, retainSolidNeighborGeometry = false) {
  const edges = [];
  const edgeOffsets = new Uint32Array(cells.length + 1);
  const diagonal = new Float64Array(cells.length);
  let coarseFineEdges = 0;
  let topologyHoles = 0;
  const topologyHoleSamples = [];
  for (const cell of cells) {
    edgeOffsets[cell.globalIndex] = edges.length;
    const centerFraction = cell.fluidFraction;
    for (let axis = 0; axis < 3; axis += 1) {
      for (const positive of [false, true]) {
        const neighbors = findFaceNeighbors(cell, axis, positive, leaves);
        if (neighbors.length) {
          for (const neighbor of neighbors) {
            const overlapWidth = Math.min(cell.dx, neighbor.dx);
            const aperture = Math.max(
              1e-5,
              Math.min(centerFraction, smoothFluidFraction(neighbor.sdf, neighbor.dx)),
            );
            const fluxArea = aperture * overlapWidth * overlapWidth;
            if (neighbor.mask >= 0.5 && neighbor.globalIndex !== INVALID_INDEX) {
              const distance = 0.5 * (cell.dx + neighbor.dx);
              const conductance = fluxArea / Math.max(distance, 1e-12);
              edges.push({
                neighbor: neighbor.globalIndex,
                meta: packEdgeMeta(axis, positive, COMPOSITE_EDGE_KINDS.INTERIOR),
                conductance,
                fluxArea,
              });
              diagonal[cell.globalIndex] += conductance;
              if (neighbor.level !== cell.level) coarseFineEdges += 1;
            } else {
              edges.push({
                neighbor: INVALID_INDEX,
                meta: packEdgeMeta(axis, positive, COMPOSITE_EDGE_KINDS.SOLID_BOUNDARY),
                ...(retainSolidNeighborGeometry ? { neighborGeometry: { i: neighbor.i, j: neighbor.j, k: neighbor.k, dx: neighbor.dx } } : {}),
                conductance: 0,
                fluxArea,
              });
            }
          }
          continue;
        }
        if (faceAtDomainBoundary(cell, axis, positive, baseGrid)) {
          const pressureFace = facePressureBoundary && axis === flow.axis && positive === flow.positive;
          const fluxArea = centerFraction * cell.dx * cell.dx;
          const conductance = pressureFace ? fluxArea / (0.5 * cell.dx) : 0;
          edges.push({
            neighbor: INVALID_INDEX,
            meta: packEdgeMeta(axis, positive, COMPOSITE_EDGE_KINDS.DOMAIN_BOUNDARY) | (pressureFace ? 32 : 0),
            conductance,
            fluxArea,
          });
          diagonal[cell.globalIndex] += conductance;
        } else {
          topologyHoles += 1;
          if (topologyHoleSamples.length < 12) {
            topologyHoleSamples.push({
              level: cell.level,
              i: cell.i,
              j: cell.j,
              k: cell.k,
              axis: AXES[axis],
              side: positive ? "positive" : "negative",
              sourceId: cell.source.id,
            });
          }
        }
      }
    }
    edgeOffsets[cell.globalIndex + 1] = edges.length;
  }
  return { edges, edgeOffsets, diagonal, coarseFineEdges, topologyHoles, topologyHoleSamples };
}

function validateSymmetricInteriorEdges(cells, edges, edgeOffsets) {
  const reverse = new Map();
  for (const cell of cells) {
    const begin = edgeOffsets[cell.globalIndex];
    const end = edgeOffsets[cell.globalIndex + 1];
    for (let edgeIndex = begin; edgeIndex < end; edgeIndex += 1) {
      const edge = edges[edgeIndex];
      if (edge.neighbor === INVALID_INDEX) continue;
      reverse.set(`${cell.globalIndex}:${edge.neighbor}`, edge.conductance);
    }
  }
  let asymmetricEdges = 0;
  for (const [pair, conductance] of reverse) {
    const [left, right] = pair.split(":");
    const opposite = reverse.get(`${right}:${left}`);
    if (!(opposite > 0) || Math.abs(opposite - conductance) > Math.max(opposite, conductance) * 1e-5) {
      asymmetricEdges += 1;
    }
  }
  return asymmetricEdges;
}

function encodeCells(cells, edgeOffsets, diagonal, pressureGeometry) {
  const buffer = new ArrayBuffer(cells.length * CELL_STRIDE_WORDS * 4);
  const uints = new Uint32Array(buffer);
  const floats = new Float32Array(buffer);
  for (const cell of cells) {
    const offset = cell.globalIndex * CELL_STRIDE_WORDS;
    const fixed = cell.pressureDirichlet;
    const cellDiagonal = fixed ? 1 : Math.max(diagonal[cell.globalIndex], 1e-20);
    uints[offset] = edgeOffsets[cell.globalIndex];
    uints[offset + 1] = edgeOffsets[cell.globalIndex + 1] - edgeOffsets[cell.globalIndex];
    uints[offset + 2] = (fixed ? COMPOSITE_CELL_FLAGS.PRESSURE_DIRICHLET : 0) |
      (pressureGeometry.required[cell.globalIndex] ? COMPOSITE_CELL_FLAGS.PRESSURE_GRADIENT_REQUIRED : 0);
    uints[offset + 3] = cell.level;
    floats[offset + 4] = cellDiagonal;
    floats[offset + 5] = fixed ? 1 : 1 / cellDiagonal;
    floats[offset + 6] = Math.max(cell.fluidFraction, 0.05) * cell.dx ** 3;
    floats[offset + 7] = cell.dx;
  }
  return buffer;
}

function encodeEdges(edges) {
  const buffer = new ArrayBuffer(edges.length * EDGE_STRIDE_WORDS * 4);
  const uints = new Uint32Array(buffer);
  const floats = new Float32Array(buffer);
  edges.forEach((edge, index) => {
    const offset = index * EDGE_STRIDE_WORDS;
    uints[offset] = edge.neighbor;
    uints[offset + 1] = edge.meta;
    floats[offset + 2] = edge.conductance;
    floats[offset + 3] = edge.fluxArea;
  });
  return buffer;
}

export function buildCompositeLeafTopology({
  plan,
  runtimeCache,
  baseSolver,
  flow = baseSolver?.options?.flow,
  facePressureBoundary = false,
  retainSolidNeighborGeometry = false,
} = {}) {
  if (!plan?.adaptive || !baseSolver) {
    throw new Error("Composite pressure topology requires an adaptive plan and a base solver.");
  }
  const sources = createCompositeSourceDescriptors(plan, runtimeCache, baseSolver);
  const base = sources[0];
  const maximumLevel = sources.reduce((maximum, source) => Math.max(maximum, source.level), 0);
  const { levels, duplicateCells } = createLevelMaps(
    sources,
    base.coreOrigin,
    base.dx,
    maximumLevel,
  );
  const leaves = removeCoveredParents(levels);
  const mappings = new Map(sources.map((source) => [
    source.id,
    new Uint32Array(source.storageGrid.x * source.storageGrid.y * source.storageGrid.z).fill(INVALID_INDEX),
  ]));
  const scatterMappings = new Map(sources.map((source) => [
    source.id,
    new Uint32Array(source.storageGrid.x * source.storageGrid.y * source.storageGrid.z).fill(INVALID_INDEX),
  ]));
  const cells = [];
  const flowConfig = normalizeFlow(flow);
  for (let level = 0; level < leaves.length; level += 1) {
    const ordered = [...leaves[level].values()].sort((left, right) => (
      left.k - right.k || left.j - right.j || left.i - right.i ||
      left.source.id.localeCompare(right.source.id)
    ));
    for (const cell of ordered) {
      if (cell.mask < 0.5) continue;
      cell.globalIndex = cells.length;
      cell.fluidFraction = smoothFluidFraction(cell.sdf, cell.dx);
      cell.pressureDirichlet = !facePressureBoundary && isOutletCell(cell, base.coreGrid, flowConfig);
      cells.push(cell);
      mappings.get(cell.source.id)[cell.localIndex] = cell.globalIndex;
    }
  }
  if (!cells.length) throw new Error("Composite pressure topology contains no fluid leaf cells.");
  // Gathering must have one deterministic owner per leaf. Scattering must
  // update every overlapping block copy so no stale sibling field can enter
  // the next transport step or overwrite its parent during restriction.
  let scatterMappingEntries = 0;
  let scatterCoreMappingEntries = 0;
  let sameLevelHaloMappingEntries = 0;
  for (const source of sources) {
    const mapping = scatterMappings.get(source.id);
    const start = source.latticeStart;
    const halo = source.halo;
    for (let localK = 0; localK < source.storageGrid.z; localK += 1) {
      for (let localJ = 0; localJ < source.storageGrid.y; localJ += 1) {
        for (let localI = 0; localI < source.storageGrid.x; localI += 1) {
          const leaf = leaves[source.level]?.get(cellKey(
            start.x + localI - halo,
            start.y + localJ - halo,
            start.z + localK - halo,
          ));
          if (!leaf || leaf.globalIndex === INVALID_INDEX) continue;
          const localIndex = cellIndex(localI, localJ, localK, source.storageGrid);
          if (source.mask[localIndex] < 0.5) continue;
          mapping[localIndex] = leaf.globalIndex;
          scatterMappingEntries += 1;
          const inCore =
            localI >= halo && localI < halo + source.coreGrid.x &&
            localJ >= halo && localJ < halo + source.coreGrid.y &&
            localK >= halo && localK < halo + source.coreGrid.z;
          if (inCore) scatterCoreMappingEntries += 1;
          else sameLevelHaloMappingEntries += 1;
        }
      }
    }
  }
  if (!facePressureBoundary && !cells.some((cell) => cell.pressureDirichlet)) {
    cells[cells.length - 1].pressureDirichlet = true;
  }
  const edgeResult = buildEdges(cells, leaves, base.coreGrid, flowConfig, facePressureBoundary, retainSolidNeighborGeometry);
  if (facePressureBoundary && !edgeResult.edges.some(edge => (edge.meta & 32) !== 0)) {
    throw new Error('Face-pressure projection requires an open outlet face.');
  }
  const asymmetricEdges = validateSymmetricInteriorEdges(
    cells,
    edgeResult.edges,
    edgeResult.edgeOffsets,
  );
  if (edgeResult.topologyHoles > 0 || asymmetricEdges > 0) {
    throw new Error(
      `Composite pressure topology is invalid: ${edgeResult.topologyHoles} open internal faces, ` +
      `${asymmetricEdges} asymmetric directed connections. ` +
      `Samples: ${JSON.stringify(edgeResult.topologyHoleSamples)}`,
    );
  }
  const mapped = new Uint8Array(cells.length);
  for (const mapping of mappings.values()) {
    for (const globalIndex of mapping) {
      if (globalIndex !== INVALID_INDEX) mapped[globalIndex] += 1;
    }
  }
  const unmappedCells = mapped.reduce((total, count) => total + (count === 0 ? 1 : 0), 0);
  const multiplyMappedCells = mapped.reduce((total, count) => total + (count > 1 ? 1 : 0), 0);
  if (unmappedCells || multiplyMappedCells) {
    throw new Error(
      `Composite pressure ownership is invalid: ${unmappedCells} unmapped and ` +
      `${multiplyMappedCells} multiply mapped leaf cells.`,
    );
  }
  const scattered = new Uint16Array(cells.length);
  for (const mapping of scatterMappings.values()) {
    for (const globalIndex of mapping) {
      if (globalIndex !== INVALID_INDEX) scattered[globalIndex] += 1;
    }
  }
  const unscatteredCells = scattered.reduce((total, count) => total + (count === 0 ? 1 : 0), 0);
  if (unscatteredCells) {
    throw new Error(`Composite pressure scatter ownership is invalid: ${unscatteredCells} leaf cells are not synchronized.`);
  }
  const levelCellCounts = Array.from({ length: maximumLevel + 1 }, (_, level) => ({
    level,
    cells: cells.filter((cell) => cell.level === level).length,
    dx: base.dx / (2 ** level),
  }));
  const pressureGeometry = buildCompositePressureGeometry(cells, edgeResult.edges, edgeResult.edgeOffsets);
  return {
    version: 1,
    method: "octree-leaf-fvm-csr-2to1",
    cellCount: cells.length,
    edgeCount: edgeResult.edges.length,
    cells,
    edges: edgeResult.edges,
    edgeOffsets: edgeResult.edgeOffsets,
    cellBuffer: encodeCells(cells, edgeResult.edgeOffsets, edgeResult.diagonal, pressureGeometry),
    edgeBuffer: encodeEdges(edgeResult.edges),
    pressureGeometry,
    mappings,
    scatterMappings,
    sources,
    maximumLevel,
    levelCellCounts,
    diagnostics: {
      duplicateCells,
      scatterMappingEntries,
      scatterCoreMappingEntries,
      sameLevelHaloMappingEntries,
      synchronizedDuplicateCopies: Math.max(0, scatterCoreMappingEntries - cells.length),
      coarseFineDirectedEdges: edgeResult.coarseFineEdges,
      deficientPressureGradientStencils: pressureGeometry.deficientStencils,
      physicalBoundaryFaces: edgeResult.edges.filter((edge) => (
        ((edge.meta >> 3) & 3) === COMPOSITE_EDGE_KINDS.DOMAIN_BOUNDARY
      )).length,
      solidBoundaryFaces: edgeResult.edges.filter((edge) => (
        ((edge.meta >> 3) & 3) === COMPOSITE_EDGE_KINDS.SOLID_BOUNDARY
      )).length,
      pressureDirichletCells: cells.filter((cell) => cell.pressureDirichlet).length,
      pressureDirichletFaces: edgeResult.edges.filter(edge => (edge.meta & 32) !== 0).length,
      pressureBoundaryLocation: facePressureBoundary ? 'outlet-face' : 'outlet-cell',
      topologyHoles: edgeResult.topologyHoles,
      asymmetricEdges,
      gpuTopologyBytes:
        cells.length * CELL_STRIDE_WORDS * 4 + edgeResult.edges.length * EDGE_STRIDE_WORDS * 4 +
        pressureGeometry.positions.byteLength + pressureGeometry.gradientWeights.byteLength,
    },
  };
}

export { INVALID_INDEX as COMPOSITE_INVALID_INDEX };
