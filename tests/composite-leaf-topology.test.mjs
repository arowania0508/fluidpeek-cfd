import assert from "node:assert/strict";
import {
  buildCompositeLeafTopology,
  COMPOSITE_CELL_FLAGS,
  COMPOSITE_EDGE_KINDS,
  COMPOSITE_INVALID_INDEX,
} from "../src/CompositeLeafTopology.js";

function makeSolver(grid, origin, dx, flow = "+x") {
  const count = grid.x * grid.y * grid.z;
  return {
    grid: { ...grid },
    domain: {
      origin: { ...origin },
      size: { x: grid.x * dx, y: grid.y * dx, z: grid.z * dx },
      cellSize: dx,
    },
    options: { dx, flow },
    currentMask: new Float32Array(count).fill(1),
    currentSdf: new Float32Array(count).fill(dx * 8),
  };
}

const base = makeSolver(
  { x: 4, y: 2, z: 2 },
  { x: 0, y: 0, z: 0 },
  1,
  "+x",
);
const child = makeSolver(
  { x: 8, y: 8, z: 8 },
  { x: 0, y: -1, z: -1 },
  0.5,
  "+x",
);
const patch = {
  id: "surface-L1",
  parentId: "adaptive-base",
  level: 1,
  dx: 0.5,
  haloCells: 2,
  grid: { x: 4, y: 4, z: 4 },
  domain: {
    origin: { x: 1, y: 0, z: 0 },
    size: { x: 2, y: 2, z: 2 },
    cellSize: 0.5,
  },
  surfaceBlock: true,
};

const topology = buildCompositeLeafTopology({
  plan: { adaptive: true, patches: [patch] },
  runtimeCache: { solvers: new Map([[patch.id, { solver: child }]]) },
  baseSolver: base,
  flow: "+x",
});

// Eight coarse cells are replaced by 64 fine cells.
assert.equal(topology.cellCount, 16 - 8 + 64);
assert.equal(topology.maximumLevel, 1);
assert.deepEqual(topology.levelCellCounts.map((entry) => entry.cells), [8, 64]);
assert.equal(topology.diagnostics.topologyHoles, 0);
assert.equal(topology.diagnostics.asymmetricEdges, 0);
assert.ok(topology.diagnostics.coarseFineDirectedEdges > 0);
assert.ok(topology.diagnostics.pressureDirichletCells > 0);

const baseMapping = topology.mappings.get("adaptive-base");
const childMapping = topology.mappings.get(patch.id);
assert.equal(baseMapping.length, 16);
assert.equal(childMapping.length, 512);
assert.equal(
  [...baseMapping].filter((index) => index !== COMPOSITE_INVALID_INDEX).length,
  8,
);
assert.equal(
  [...childMapping].filter((index) => index !== COMPOSITE_INVALID_INDEX).length,
  64,
);

const cellWords = new Uint32Array(topology.cellBuffer);
const edgeWords = new Uint32Array(topology.edgeBuffer);
let fixedCells = 0;
let coarseFineInteriorEdges = 0;
for (let cell = 0; cell < topology.cellCount; cell += 1) {
  const baseOffset = cell * 8;
  const edgeOffset = cellWords[baseOffset];
  const edgeCount = cellWords[baseOffset + 1];
  const flags = cellWords[baseOffset + 2];
  if ((flags & COMPOSITE_CELL_FLAGS.PRESSURE_DIRICHLET) !== 0) fixedCells += 1;
  for (let edge = edgeOffset; edge < edgeOffset + edgeCount; edge += 1) {
    const edgeOffsetWords = edge * 4;
    const neighbor = edgeWords[edgeOffsetWords];
    const kind = (edgeWords[edgeOffsetWords + 1] >> 3) & 3;
    if (kind !== COMPOSITE_EDGE_KINDS.INTERIOR || neighbor === COMPOSITE_INVALID_INDEX) continue;
    const neighborLevel = cellWords[neighbor * 8 + 3];
    const level = cellWords[baseOffset + 3];
    assert.ok(Math.abs(level - neighborLevel) <= 1);
    if (level !== neighborLevel) coarseFineInteriorEdges += 1;
  }
}
assert.equal(fixedCells, topology.diagnostics.pressureDirichletCells);
assert.equal(coarseFineInteriorEdges, topology.diagnostics.coarseFineDirectedEdges);

const overlappingChild = makeSolver(
  { x: 8, y: 8, z: 8 },
  { x: 0, y: -1, z: -1 },
  0.5,
  "+x",
);
const overlappingPatch = {
  ...patch,
  id: "surface-L1-overlap",
};
const overlappingTopology = buildCompositeLeafTopology({
  plan: { adaptive: true, patches: [patch, overlappingPatch] },
  runtimeCache: {
    solvers: new Map([
      [patch.id, { solver: child }],
      [overlappingPatch.id, { solver: overlappingChild }],
    ]),
  },
  baseSolver: base,
  flow: "+x",
});
const ownerEntries = [...overlappingTopology.mappings.values()].reduce(
  (sum, mapping) => sum + [...mapping].filter((index) => index !== COMPOSITE_INVALID_INDEX).length,
  0,
);
const scatterEntries = [...overlappingTopology.scatterMappings.values()].reduce(
  (sum, mapping) => sum + [...mapping].filter((index) => index !== COMPOSITE_INVALID_INDEX).length,
  0,
);
assert.equal(ownerEntries, overlappingTopology.cellCount);
assert.equal(
  scatterEntries,
  overlappingTopology.cellCount + 64 +
    overlappingTopology.diagnostics.sameLevelHaloMappingEntries,
);
assert.equal(overlappingTopology.diagnostics.duplicateCells, 64);
assert.equal(overlappingTopology.diagnostics.synchronizedDuplicateCopies, 64);

const adjacentBase = makeSolver(
  { x: 4, y: 2, z: 2 },
  { x: 0, y: 0, z: 0 },
  1,
  "+x",
);
const adjacentLeft = makeSolver(
  { x: 8, y: 8, z: 8 },
  { x: -1, y: -1, z: -1 },
  0.5,
  "+x",
);
const adjacentRight = makeSolver(
  { x: 8, y: 8, z: 8 },
  { x: 1, y: -1, z: -1 },
  0.5,
  "+x",
);
const adjacentPatches = [
  {
    ...patch,
    id: "surface-L1-left",
    domain: { ...patch.domain, origin: { x: 0, y: 0, z: 0 } },
  },
  {
    ...patch,
    id: "surface-L1-right",
    domain: { ...patch.domain, origin: { x: 2, y: 0, z: 0 } },
  },
];
const adjacentTopology = buildCompositeLeafTopology({
  plan: { adaptive: true, patches: adjacentPatches },
  runtimeCache: {
    solvers: new Map([
      [adjacentPatches[0].id, { solver: adjacentLeft }],
      [adjacentPatches[1].id, { solver: adjacentRight }],
    ]),
  },
  baseSolver: adjacentBase,
  flow: "+x",
});
assert.ok(adjacentTopology.diagnostics.sameLevelHaloMappingEntries > 0);
assert.equal(adjacentTopology.diagnostics.topologyHoles, 0);
assert.equal(adjacentTopology.diagnostics.asymmetricEdges, 0);

console.log("Composite leaf ownership, 2:1 CSR connectivity, and outlet gauge verified.");
