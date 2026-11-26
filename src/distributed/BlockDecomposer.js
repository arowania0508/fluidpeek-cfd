const AXES = Object.freeze(["x", "y", "z"]);

export function createBlockDecomposition(grid, {
  targetCoreCells = 96000,
  haloCells = 3,
  maxBlocks = 64,
  focusBounds = null,
  focusWeight = 2.5,
} = {}) {
  const dimensions = normalizeGrid(grid);
  const halo = clampInteger(haloCells, 1, 8);
  const target = clampInteger(targetCoreCells, 4096, cellCount(dimensions));
  const blockLimit = clampInteger(maxBlocks, 1, 512);
  const weightedCellCount = estimateWeightedCells(dimensions, focusBounds, focusWeight);
  const requestedBlocks = Math.max(1, Math.min(
    blockLimit,
    Math.ceil(weightedCellCount / target),
  ));
  const splits = chooseSplits(dimensions, requestedBlocks);
  const ranges = {
    x: splitRange(dimensions.x, splits.x),
    y: splitRange(dimensions.y, splits.y),
    z: splitRange(dimensions.z, splits.z),
  };
  const blocks = [];

  for (let bz = 0; bz < ranges.z.length; bz += 1) {
    for (let by = 0; by < ranges.y.length; by += 1) {
      for (let bx = 0; bx < ranges.x.length; bx += 1) {
        const core = boxFromRanges(ranges.x[bx], ranges.y[by], ranges.z[bz]);
        const storage = expandBox(core, halo, dimensions);
        const focusFraction = boxIntersectionFraction(core, focusBounds);
        const coreCells = boxCellCount(core);
        blocks.push({
          id: `block-${blocks.length.toString(36).padStart(3, "0")}`,
          index: { x: bx, y: by, z: bz },
          level: 0,
          core,
          storage,
          haloCells: halo,
          coreOffset: {
            x: core.min.x - storage.min.x,
            y: core.min.y - storage.min.y,
            z: core.min.z - storage.min.z,
          },
          coreCellCount: coreCells,
          storageCellCount: boxCellCount(storage),
          focusFraction,
          estimatedWork: Math.ceil(coreCells * (1 + focusFraction * Math.max(0, focusWeight - 1))),
          neighbors: [],
        });
      }
    }
  }

  connectNeighbors(blocks);
  return {
    version: 1,
    method: "block-structured-cartesian",
    grid: dimensions,
    haloCells: halo,
    splits,
    blockCount: blocks.length,
    blocks,
    totalCoreCells: blocks.reduce((sum, block) => sum + block.coreCellCount, 0),
    totalStorageCells: blocks.reduce((sum, block) => sum + block.storageCellCount, 0),
    estimatedWork: blocks.reduce((sum, block) => sum + block.estimatedWork, 0),
  };
}

export function assignBlocksToWorkers(decomposition, workers = []) {
  const available = workers
    .filter((worker) => worker && worker.id)
    .map((worker) => ({
      id: String(worker.id),
      capacity: Math.max(0.05, finiteOr(worker.capacity, 1)),
      assignedWork: 0,
      blocks: [],
    }));
  if (available.length === 0) return [];

  const blocks = [...(decomposition?.blocks || [])]
    .sort((a, b) => b.estimatedWork - a.estimatedWork);
  for (const block of blocks) {
    available.sort((a, b) => (
      (a.assignedWork / a.capacity) - (b.assignedWork / b.capacity)
    ));
    const worker = available[0];
    worker.blocks.push(block.id);
    worker.assignedWork += block.estimatedWork;
  }
  return available.map((worker) => ({
    workerId: worker.id,
    capacity: worker.capacity,
    blockIds: worker.blocks,
    assignedWork: worker.assignedWork,
    normalizedLoad: worker.assignedWork / worker.capacity,
  }));
}

export function extractPatchField(source, grid, block, components = 1) {
  const dimensions = normalizeGrid(grid);
  const box = normalizeBox(block?.storage, dimensions);
  const componentCount = clampInteger(components, 1, 16);
  const expectedLength = cellCount(dimensions) * componentCount;
  if (!source || source.length < expectedLength) {
    throw new Error(`Source field needs ${expectedLength} values.`);
  }
  const output = new Float32Array(boxCellCount(box) * componentCount);
  const size = boxSize(box);
  let destinationCell = 0;
  for (let k = box.min.z; k < box.max.z; k += 1) {
    for (let j = box.min.y; j < box.max.y; j += 1) {
      const sourceCell = box.min.x + dimensions.x * (j + dimensions.y * k);
      const rowCells = size.x;
      const sourceStart = sourceCell * componentCount;
      const sourceEnd = sourceStart + rowCells * componentCount;
      output.set(source.subarray(sourceStart, sourceEnd), destinationCell * componentCount);
      destinationCell += rowCells;
    }
  }
  return output;
}

export function decompositionSummary(decomposition) {
  if (!decomposition) return null;
  return {
    version: decomposition.version,
    method: decomposition.method,
    grid: decomposition.grid,
    haloCells: decomposition.haloCells,
    splits: decomposition.splits,
    blockCount: decomposition.blockCount,
    totalCoreCells: decomposition.totalCoreCells,
    totalStorageCells: decomposition.totalStorageCells,
    overlapRatio: decomposition.totalCoreCells > 0
      ? decomposition.totalStorageCells / decomposition.totalCoreCells
      : 1,
    estimatedWork: decomposition.estimatedWork,
  };
}

function connectNeighbors(blocks) {
  for (let a = 0; a < blocks.length; a += 1) {
    for (let b = a + 1; b < blocks.length; b += 1) {
      const relation = faceRelation(blocks[a].core, blocks[b].core);
      if (!relation) continue;
      blocks[a].neighbors.push({
        blockId: blocks[b].id,
        axis: relation.axis,
        side: relation.sideA,
        overlap: relation.overlap,
      });
      blocks[b].neighbors.push({
        blockId: blocks[a].id,
        axis: relation.axis,
        side: relation.sideB,
        overlap: relation.overlap,
      });
    }
  }
}

function faceRelation(a, b) {
  for (const axis of AXES) {
    let sideA = null;
    let sideB = null;
    if (a.max[axis] === b.min[axis]) {
      sideA = "max";
      sideB = "min";
    } else if (b.max[axis] === a.min[axis]) {
      sideA = "min";
      sideB = "max";
    } else {
      continue;
    }
    const crossAxes = AXES.filter((candidate) => candidate !== axis);
    const overlap = {};
    let valid = true;
    for (const crossAxis of crossAxes) {
      const min = Math.max(a.min[crossAxis], b.min[crossAxis]);
      const max = Math.min(a.max[crossAxis], b.max[crossAxis]);
      if (max <= min) valid = false;
      overlap[crossAxis] = { min, max };
    }
    if (valid) return { axis, sideA, sideB, overlap };
  }
  return null;
}

function chooseSplits(grid, requestedBlocks) {
  const splits = { x: 1, y: 1, z: 1 };
  while (splits.x * splits.y * splits.z < requestedBlocks) {
    const currentProduct = splits.x * splits.y * splits.z;
    const candidates = AXES.filter((axis) => (
      currentProduct / splits[axis] * (splits[axis] + 1) <= requestedBlocks
    ));
    if (candidates.length === 0) break;
    const axis = [...candidates].sort((a, b) => (
      grid[b] / splits[b] - grid[a] / splits[a]
    ))[0];
    splits[axis] += 1;
  }
  return splits;
}

function splitRange(length, parts) {
  const ranges = [];
  for (let part = 0; part < parts; part += 1) {
    ranges.push({
      min: Math.floor(length * part / parts),
      max: Math.floor(length * (part + 1) / parts),
    });
  }
  return ranges;
}

function boxFromRanges(x, y, z) {
  return {
    min: { x: x.min, y: y.min, z: z.min },
    max: { x: x.max, y: y.max, z: z.max },
  };
}

function expandBox(box, halo, grid) {
  return {
    min: {
      x: Math.max(0, box.min.x - halo),
      y: Math.max(0, box.min.y - halo),
      z: Math.max(0, box.min.z - halo),
    },
    max: {
      x: Math.min(grid.x, box.max.x + halo),
      y: Math.min(grid.y, box.max.y + halo),
      z: Math.min(grid.z, box.max.z + halo),
    },
  };
}

function estimateWeightedCells(grid, focusBounds, focusWeight) {
  const total = cellCount(grid);
  if (!focusBounds) return total;
  const focus = normalizeBox(focusBounds, grid);
  const focused = boxCellCount(focus);
  return total + focused * Math.max(0, finiteOr(focusWeight, 1) - 1);
}

function boxIntersectionFraction(box, bounds) {
  if (!bounds) return 0;
  const min = {};
  const max = {};
  for (const axis of AXES) {
    min[axis] = Math.max(box.min[axis], Math.floor(finiteOr(bounds.min?.[axis], box.min[axis])));
    max[axis] = Math.min(box.max[axis], Math.ceil(finiteOr(bounds.max?.[axis], box.max[axis])));
    if (max[axis] <= min[axis]) return 0;
  }
  return boxCellCount({ min, max }) / Math.max(1, boxCellCount(box));
}

function normalizeGrid(grid) {
  const result = {};
  for (const axis of AXES) {
    const value = Math.floor(Number(grid?.[axis]));
    if (!Number.isFinite(value) || value < 2) {
      throw new Error(`Grid ${axis} must be at least 2.`);
    }
    result[axis] = value;
  }
  return result;
}

function normalizeBox(box, grid) {
  if (!box?.min || !box?.max) throw new Error("A block box is required.");
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    result.min[axis] = Math.max(0, Math.min(grid[axis], Math.floor(Number(box.min[axis]))));
    result.max[axis] = Math.max(result.min[axis], Math.min(grid[axis], Math.ceil(Number(box.max[axis]))));
  }
  return result;
}

function boxSize(box) {
  return {
    x: box.max.x - box.min.x,
    y: box.max.y - box.min.y,
    z: box.max.z - box.min.z,
  };
}

function boxCellCount(box) {
  const size = boxSize(box);
  return size.x * size.y * size.z;
}

function cellCount(grid) {
  return grid.x * grid.y * grid.z;
}

function finiteOr(value, fallback) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function clampInteger(value, min, max) {
  return Math.max(min, Math.min(max, Math.floor(Number(value) || min)));
}
