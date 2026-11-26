import assert from "node:assert/strict";
import test from "node:test";
import { evaluateSurfaceRegion } from "../src/AdaptiveMeshCriteria.js";
import { createBudgetedAdaptiveMesh } from "../src/AdaptiveMeshPlanner.js";

const domain = {
  center: { x: 1.5, y: 0, z: 0 },
  size: { x: 8, y: 4, z: 4 },
};
const objectBounds = {
  min: { x: -0.5, y: -0.2, z: -0.3 },
  max: { x: 0.5, y: 0.2, z: 0.3 },
};
const objectSize = { x: 1, y: 0.4, z: 0.6 };

const shapeCases = [
  {
    name: "cube",
    complexity: { className: "low", score: 0.2, thinness: 0.4, featureSizeRatio: 0.2 },
  },
  {
    name: "sphere",
    complexity: { className: "medium", score: 0.55, thinness: 0.4, meanCurvature: 0.45, maxCurvature: 0.55 },
  },
  {
    name: "airfoil",
    complexity: {
      className: "high",
      score: 0.9,
      thinness: 0.05,
      featureSizeRatio: 0.008,
      sharpEdgeRatio: 0.16,
      meanCurvature: 0.35,
      maxCurvature: 0.95,
    },
  },
  {
    name: "thin-gap",
    complexity: {
      className: "high",
      score: 0.95,
      thinness: 0.02,
      featureSizeRatio: 0.004,
      openEdgeRatio: 0.1,
      surfaceRegionsNormalized: [
        region("gap-critical", [0.4, 0.45, 0.1], [0.6, 0.55, 0.9], {
          maxCurvature: 0.4,
          thinFeatureRisk: 1,
          gapRisk: 1,
          priority: 4,
        }),
        region("flat-panel", [0, 0, 0], [0.35, 1, 1], {
          meanCurvature: 0.01,
          areaWeight: 1,
          priority: 0.1,
        }),
      ],
    },
  },
];

const compactSurfaceComplexity = {
  className: "medium",
  score: 0.5,
  thinness: 0.4,
  surfaceRegionsNormalized: [region(
    "compact-surface",
    [0.45, 0.35, 0.35],
    [0.55, 0.65, 0.65],
    { normalAxis: "x", normalSign: 1, areaWeight: 1, weight: 1, priority: 1 },
  )],
};

test("cube, sphere, airfoil, and thin-gap plans obey storage budget and topology", () => {
  for (const shape of shapeCases) {
    const plan = createBudgetedAdaptiveMesh({
      domain,
      objectBounds,
      objectSize,
      targetCells: 250000,
      maxCells: 250000,
      flow: { x: 1, y: 0.3, z: 0.15 },
      complexity: shape.complexity,
      hMin: 0.012,
      maxLevels: 7,
    });
    assert.ok(plan.adaptive, `${shape.name} should create an adaptive plan`);
    assert.ok(plan.allocatedCells <= 250000, `${shape.name} exceeded N_max`);
    assert.ok(plan.finestDx >= 0.012 - 1e-12, `${shape.name} went below h_min`);
    assert.equal(plan.topology.balance.valid, true, `${shape.name}: ${plan.topology.balance.issues.join("; ")}`);
    assert.ok(plan.statistics.levelCellCounts.length >= 2);
    assert.equal(plan.statistics.totalAllocatedCells, plan.allocatedCells);
    assert.ok(plan.statistics.surfaceCells > 0);
    assert.ok(plan.statistics.wakeCells >= 0);
    assert.ok(plan.statistics.totalActiveCells <= plan.statistics.gpuAllocatedCells);
    assert.ok(plan.statistics.balancingOverhead > 0);
    assert.equal(plan.statistics.nearBodyCells, 0);
    const deepestSurfaceLevel = plan.quality.deepestSurfaceLevel;
    assert.ok(plan.patches
      .filter((patch) => patch.level === deepestSurfaceLevel)
      .every((patch) => patch.surfaceBlock), `${shape.name}: minimum spacing escaped the surface`);
    const wakePatches = plan.patches.filter((patch) => patch.wakeBlock);
    assert.ok(wakePatches.length <= 1, `${shape.name}: wake must use one uniform leaf block`);
    if (wakePatches.length) {
      const wake = wakePatches[0];
      assert.equal(wake.uniformWakeBlock, true);
      assert.ok(deepestSurfaceLevel - wake.level >= 2);
      assert.ok(deepestSurfaceLevel - wake.level <= 3);
    }
  }
});

test("keeps far-field corners coarse and confines transition refinement to the body", () => {
  const plan = createBudgetedAdaptiveMesh({
    domain,
    objectBounds,
    objectSize,
    targetCells: 250000,
    maxCells: 250000,
    flow: "+x",
    hMin: 0.012,
    maxLevels: 7,
    complexity: shapeCases[1].complexity,
  });
  const upstreamFarCorner = { x: -2.45, y: -1.85, z: -1.85 };
  assert.equal(plan.patches.some((patch) => pointInsideDomain(upstreamFarCorner, patch.domain)), false);
  const transition = plan.patches.find((patch) => patch.transitionBlock);
  assert.ok(transition);
  for (const axis of ["x", "y", "z"]) {
    const objectSpan = objectBounds.max[axis] - objectBounds.min[axis];
    assert.ok(
      transition.domain.size[axis] <= objectSpan + plan.base.dx * 4.1,
      `${axis} transition envelope expanded into unrelated far-field space`,
    );
  }
});

test("surface and wake refinement controls do not rebuild unwanted regions", () => {
  const surfaceOnly = createBudgetedAdaptiveMesh({
    domain,
    objectBounds,
    objectSize,
    targetCells: 180000,
    maxCells: 180000,
    flow: "+x",
    wakeRefinement: false,
    surfaceRefinement: true,
    refinementTransition: 1,
    complexity: shapeCases[0].complexity,
  });
  assert.ok(surfaceOnly.patches.some((patch) => patch.surfaceBlock));
  assert.equal(surfaceOnly.patches.some((patch) => patch.wakeBlock), false);
  assert.equal(surfaceOnly.statistics.wakeCells, 0);
  assert.equal(surfaceOnly.quality.refinementTransition, 1);
});

test("uses important curved and thin regions before flat surface detail when budget is tight", () => {
  const plan = createBudgetedAdaptiveMesh({
    domain,
    objectBounds,
    objectSize,
    targetCells: 80000,
    maxCells: 80000,
    flow: "+x",
    hMin: 0.004,
    maxLevels: 7,
    complexity: shapeCases.at(-1).complexity,
  });
  const criticalDepth = maximumRegionLevel(plan, "gap-critical");
  const flatDepth = maximumRegionLevel(plan, "flat-panel");
  assert.ok(criticalDepth >= flatDepth);
  assert.ok(plan.allocatedCells <= 80000);
  assert.ok(plan.quality.fullSurfaceAtTarget || plan.quality.warnings.length > 0);
});

test("coplanar faces ignore mesh-wide sharpness while true edges remain finest candidates", () => {
  const globallySharpShape = {
    maxCurvature: 1,
    meanCurvature: 0.8,
    sharpEdgeRatio: 0.9,
    thinness: 0.02,
    featureSizeRatio: 0.002,
  };
  const face = evaluateSurfaceRegion({
    surfaceKind: "planar-face",
    meanCurvature: 0,
    maxCurvature: 0,
    normalVariation: 0,
    featureWeight: 0,
    areaWeight: 1,
  }, globallySharpShape, { curvatureThreshold: 0.2 });
  const edge = evaluateSurfaceRegion({
    surfaceKind: "sharp-edge",
    forceFinest: true,
    featureWeight: 1,
    areaWeight: 0.1,
  }, globallySharpShape, { curvatureThreshold: 0.2 });

  assert.equal(face.critical, false);
  assert.equal(face.coarseningAllowance, 1);
  assert.equal(face.curvature, 0);
  assert.equal(face.sharpness, 0);
  assert.equal(edge.critical, true);
  assert.equal(edge.forceFinest, true);
  assert.equal(edge.coarseningAllowance, 0);
});

test("keeps coplanar surface refinement face-shaped and reserves the deepest level for edges", () => {
  const planarFaces = [
    region("face-x-min", [0, 0, 0], [0.02, 1, 1], { surfaceKind: "planar-face", normalAxis: "x", normalSign: -1, areaWeight: 1, priority: 1 }),
    region("face-x-max", [0.98, 0, 0], [1, 1, 1], { surfaceKind: "planar-face", normalAxis: "x", normalSign: 1, areaWeight: 1, priority: 1 }),
    region("face-y-min", [0, 0, 0], [1, 0.02, 1], { surfaceKind: "planar-face", normalAxis: "y", normalSign: -1, areaWeight: 1, priority: 1 }),
    region("face-y-max", [0, 0.98, 0], [1, 1, 1], { surfaceKind: "planar-face", normalAxis: "y", normalSign: 1, areaWeight: 1, priority: 1 }),
    region("face-z-min", [0, 0, 0], [1, 1, 0.02], { surfaceKind: "planar-face", normalAxis: "z", normalSign: -1, areaWeight: 1, priority: 1 }),
    region("face-z-max", [0, 0, 0.98], [1, 1, 1], { surfaceKind: "planar-face", normalAxis: "z", normalSign: 1, areaWeight: 1, priority: 1 }),
  ];
  const sharpEdges = [
    region("edge-x-min-min", [0, 0, 0], [1, 0.02, 0.02], {
      surfaceKind: "sharp-edge",
      featureAxis: "x",
      forceFinest: true,
      featureWeight: 1,
      priority: 5,
    }),
    region("edge-y-max-max", [0.98, 0, 0.98], [1, 1, 1], {
      surfaceKind: "sharp-edge",
      featureAxis: "y",
      forceFinest: true,
      featureWeight: 1,
      priority: 5,
    }),
  ];
  const roundedSurface = region("rounded-fillet", [0.4, 0.4, 0.4], [0.6, 0.6, 0.6], {
    surfaceKind: "curved-surface",
    meanCurvature: 1,
    maxCurvature: 1,
    normalVariation: 1,
    priority: 4,
  });
  const plan = createBudgetedAdaptiveMesh({
    domain,
    objectBounds,
    objectSize,
    targetCells: 900000,
    maxCells: 900000,
    flow: "+x",
    wakeRefinement: false,
    hMin: 0.012,
    maxLevels: 7,
    complexity: {
      className: "high",
      score: 0.9,
      maxCurvature: 1,
      sharpEdgeRatio: 0.9,
      thinness: 0.02,
      featureSizeRatio: 0.002,
      surfaceRegionsNormalized: [...planarFaces, roundedSurface, ...sharpEdges],
    },
  });

  const surfacePatches = plan.patches.filter((patch) => patch.surfaceBlock);
  const deepestLevel = Math.max(...surfacePatches.map((patch) => patch.level));
  const deepestPatches = surfacePatches.filter((patch) => patch.level === deepestLevel);
  assert.ok(deepestPatches.some((patch) => patch.surfaceKind === "sharp-edge"));
  assert.ok(deepestPatches.every((patch) => (
    patch.surfaceKind === "sharp-edge" || patch.surfaceKind === "corner"
  )));
  assert.ok(surfacePatches
    .filter((patch) => patch.surfaceKind === "planar-face")
    .every((patch) => patch.level <= deepestLevel - 1));

  const finestFaceBand = surfacePatches
    .filter((patch) => patch.regionId === "face-x-min")
    .sort((left, right) => right.level - left.level)[0];
  assert.ok(finestFaceBand);
  assert.ok(finestFaceBand.domain.size.y > finestFaceBand.dx * 4);
  assert.ok(finestFaceBand.domain.size.z > finestFaceBand.dx * 4);
  assert.ok(plan.allocatedCells <= 900000);
  assert.equal(plan.topology.balance.valid, true);
});

test("prevents unstable triple overlap where three sharp-edge branches meet", () => {
  const axes = ["x", "y", "z"];
  const faces = [];
  for (const axis of axes) {
    for (const side of [0, 1]) {
      const minimum = { x: 0, y: 0, z: 0 };
      const maximum = { x: 1, y: 1, z: 1 };
      minimum[axis] = side ? 0.982 : 0;
      maximum[axis] = side ? 1 : 0.018;
      faces.push(region(`face-${axis}-${side}`, [minimum.x, minimum.y, minimum.z], [maximum.x, maximum.y, maximum.z], {
        surfaceKind: "planar-face",
        normalAxis: axis,
        normalSign: side ? 1 : -1,
        areaWeight: 1,
        priority: 0.7,
      }));
    }
  }
  const edges = [];
  for (const featureAxis of axes) {
    const fixedAxes = axes.filter((axis) => axis !== featureAxis);
    for (const first of [0, 1]) {
      for (const second of [0, 1]) {
        const minimum = { x: 0, y: 0, z: 0 };
        const maximum = { x: 1, y: 1, z: 1 };
        for (const [axis, side] of [[fixedAxes[0], first], [fixedAxes[1], second]]) {
          minimum[axis] = side ? 0.986 : 0;
          maximum[axis] = side ? 1 : 0.014;
        }
        edges.push(region(
          `edge-${featureAxis}-${first}-${second}`,
          [minimum.x, minimum.y, minimum.z],
          [maximum.x, maximum.y, maximum.z],
          {
            surfaceKind: "sharp-edge",
            featureAxis,
            forceFinest: true,
            featureWeight: 1,
            priority: 4,
          },
        ));
      }
    }
  }
  const plan = createBudgetedAdaptiveMesh({
    domain: { center: { x: 0, y: 0, z: 0 }, size: { x: 1.5, y: 0.75, z: 0.75 } },
    objectBounds: {
      min: { x: -0.075, y: -0.075, z: -0.075 },
      max: { x: 0.075, y: 0.075, z: 0.075 },
    },
    objectSize: { x: 0.15, y: 0.15, z: 0.15 },
    targetCells: 250000,
    maxCells: 250000,
    flow: "+x",
    wakeRefinement: false,
    maxLevels: 6,
    complexity: {
      className: "high",
      score: 0.9,
      maxCurvature: 1,
      sharpEdgeRatio: 1,
      surfaceRegionsNormalized: [...faces, ...edges],
      featureRegionsNormalized: edges,
    },
  });

  const edgePatches = plan.patches.filter((patch) => patch.surfaceKind === "sharp-edge");
  assert.ok(edgePatches.length > 0);
  assert.ok(new Set(edgePatches.map((patch) => patch.regionId)).size >= 4);
  for (let first = 0; first < edgePatches.length; first += 1) {
    for (let second = first + 1; second < edgePatches.length; second += 1) {
      for (let third = second + 1; third < edgePatches.length; third += 1) {
        const trio = [edgePatches[first], edgePatches[second], edgePatches[third]];
        if (!trio.every((patch) => patch.level === trio[0].level)) continue;
        assert.ok(
          triplePatchIntersectionVolume(trio) <= trio[0].dx ** 3 * 0.25 + 1e-15,
          `three sharp-edge blocks overlap at level ${trio[0].level}`,
        );
      }
    }
  }
  assert.equal(plan.topology.balance.valid, true);
  assert.ok(plan.allocatedCells <= 250000);
});

test("larger budget can retain full surface at requested spacing", () => {
  const plan = createBudgetedAdaptiveMesh({
    domain,
    objectBounds,
    objectSize,
    targetCells: 900000,
    maxCells: 900000,
    flow: "+x",
    hMin: 0.05,
    maxLevels: 7,
    complexity: shapeCases[1].complexity,
  });
  assert.ok(plan.allocatedCells <= 900000);
  assert.ok(plan.finestDx >= 0.05 - 1e-12);
  assert.equal(plan.quality.fullSurfaceAtTarget, true);
});

test("wake follows X, Y, Z, reverse, and diagonal directions", () => {
  const directions = [
    { x: 1, y: 0, z: 0 },
    { x: 0, y: -1, z: 0 },
    { x: 0, y: 0, z: 1 },
    { x: -1, y: 0, z: 0 },
    { x: 1, y: 1, z: 0.5 },
  ];
  for (const direction of directions) {
    const plan = createBudgetedAdaptiveMesh({
      domain: { center: { x: 0, y: 0, z: 0 }, size: { x: 10, y: 10, z: 10 } },
      objectBounds,
      objectSize,
      targetCells: 300000,
      maxCells: 300000,
      flow: direction,
      hMin: 0.02,
      maxLevels: 7,
      wakeLengthC: 3,
      complexity: compactSurfaceComplexity,
    });
    const expectedLength = Math.hypot(direction.x, direction.y, direction.z);
    const expected = {
      x: direction.x / expectedLength,
      y: direction.y / expectedLength,
      z: direction.z / expectedLength,
    };
    const wakes = plan.patches.filter((patch) => patch.wakeBlock);
    assert.equal(wakes.length, 1);
    for (const wake of wakes) {
      assert.equal(wake.uniformWakeBlock, true);
      assert.ok(plan.quality.deepestSurfaceLevel - wake.level >= 2);
      assert.ok(plan.quality.deepestSurfaceLevel - wake.level <= 3);
      assert.ok(vectorDistance(wake.wakeDirection, expected) < 1e-12);
    }
    assert.equal(plan.topology.balance.valid, true);
  }
});

test("object near domain boundary remains clipped inside the analysis domain", () => {
  const nearBoundary = {
    min: { x: 3.2, y: -0.25, z: -0.25 },
    max: { x: 3.9, y: 0.25, z: 0.25 },
  };
  const plan = createBudgetedAdaptiveMesh({
    domain: { center: { x: 0, y: 0, z: 0 }, size: { x: 8, y: 4, z: 4 } },
    objectBounds: nearBoundary,
    objectSize: { x: 0.7, y: 0.5, z: 0.5 },
    targetCells: 250000,
    maxCells: 250000,
    flow: "-x",
    hMin: 0.01,
    complexity: shapeCases[0].complexity,
  });
  const baseBounds = domainBounds(plan.base.domain);
  for (const patch of plan.patches) {
    const patchBounds = domainBounds(patch.domain);
    for (const axis of ["x", "y", "z"]) {
      assert.ok(patchBounds.min[axis] >= baseBounds.min[axis] - 1e-10);
      assert.ok(patchBounds.max[axis] <= baseBounds.max[axis] + 1e-10);
    }
  }
});

test("uniform fallback preserves minimum spacing and reports allocation statistics", () => {
  const plan = createBudgetedAdaptiveMesh({
    domain,
    objectBounds,
    objectSize,
    targetCells: 8192,
    maxCells: 8192,
    flow: "+x",
    hMin: 0.2,
    maxLevels: 7,
    complexity: shapeCases[0].complexity,
  });
  assert.equal(plan.adaptive, false);
  assert.ok(plan.finestDx >= 0.2 - 1e-12);
  assert.equal(plan.statistics.totalAllocatedCells, plan.allocatedCells);
  assert.ok(plan.statistics.warnings.length > 0);
  assert.ok(plan.allocatedCells <= 8192);
});

function region(id, minimum, maximum, extra = {}) {
  const min = { x: minimum[0], y: minimum[1], z: minimum[2] };
  const max = { x: maximum[0], y: maximum[1], z: maximum[2] };
  return {
    id,
    min,
    max,
    focus: {
      x: (min.x + max.x) * 0.5,
      y: (min.y + max.y) * 0.5,
      z: (min.z + max.z) * 0.5,
    },
    weight: 0.5,
    ...extra,
  };
}

function maximumRegionLevel(plan, regionId) {
  return plan.patches
    .filter((patch) => patch.regionId === regionId)
    .reduce((maximum, patch) => Math.max(maximum, patch.level), 0);
}

function vectorDistance(left, right) {
  return Math.hypot(left.x - right.x, left.y - right.y, left.z - right.z);
}

function domainBounds(domainValue) {
  return {
    min: { ...domainValue.origin },
    max: {
      x: domainValue.origin.x + domainValue.size.x,
      y: domainValue.origin.y + domainValue.size.y,
      z: domainValue.origin.z + domainValue.size.z,
    },
  };
}

function pointInsideDomain(point, domainValue) {
  const bounds = domainBounds(domainValue);
  return ["x", "y", "z"].every((axis) => (
    point[axis] >= bounds.min[axis] && point[axis] <= bounds.max[axis]
  ));
}

function triplePatchIntersectionVolume(patches) {
  return ["x", "y", "z"].reduce((volume, axis) => {
    const minimum = Math.max(...patches.map((patch) => patch.domain.origin[axis]));
    const maximum = Math.min(...patches.map((patch) => (
      patch.domain.origin[axis] + patch.domain.size[axis]
    )));
    return volume * Math.max(0, maximum - minimum);
  }, 1);
}
