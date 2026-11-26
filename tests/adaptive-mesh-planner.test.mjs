import assert from "node:assert/strict";
import {
  adaptiveMeshSummary,
  createBudgetedAdaptiveMesh,
  createFlowDrivenRefinementPatch,
} from "../src/AdaptiveMeshPlanner.js";

const domain = {
  center: { x: 0.7, y: 0, z: 0 },
  size: { x: 3.4, y: 1.4, z: 1.2 },
};
const objectBounds = {
  min: { x: -0.35, y: -0.08, z: -0.42 },
  max: { x: 0.35, y: 0.08, z: 0.42 },
};
const objectSize = { x: 0.7, y: 0.16, z: 0.84 };
const objectSpan = Math.max(objectSize.x, objectSize.y, objectSize.z);
const streamwiseSpan = objectSize.x;
const compactSurfaceComplexity = {
  className: "medium",
  score: 0.5,
  thinness: 0.4,
  surfaceRegionsNormalized: [{
    id: "compact-surface",
    min: { x: 0.45, y: 0.35, z: 0.35 },
    max: { x: 0.55, y: 0.65, z: 0.65 },
    focus: { x: 0.5, y: 0.5, z: 0.5 },
    normalAxis: "x",
    normalSign: 1,
    weight: 1,
    areaWeight: 1,
    priority: 1,
  }],
};

for (const budgetCells of [50000, 250000, 600000, 1500000]) {
  const plan = createBudgetedAdaptiveMesh({
    domain,
    objectBounds,
    objectSize,
    targetCells: budgetCells,
    maxCells: budgetCells,
    flow: "+x",
    complexity: {
      className: "high",
      score: 0.82,
      thinness: 0.07,
      featureSizeRatio: 0.012,
    },
    haloCells: 2,
    maxLevels: budgetCells >= 100000 ? 6 : 5,
  });

  assert.ok(plan.allocatedCells <= budgetCells);
  if (budgetCells === 250000) {
    // A strict 2:1 collar and the sharp-edge overlap guard can leave a
    // remainder smaller than the next admissible geometry block.
    assert.ok(plan.allocatedCells >= plan.staticBudgetCells * 0.85);
  } else if (budgetCells >= 180000) {
    // N_max is a ceiling. Once all admissible surface branches reach the
    // requested level, do not spend the remainder on far-field or unstable
    // triple-overlap cells merely to inflate utilization.
    assert.ok(plan.allocatedCells >= plan.staticBudgetCells * 0.55);
  }
  assert.ok(plan.base.cellCount > 0);
  assert.ok(plan.finestDx > 0);
  assert.equal(plan.automaticMeshing.enabled, true);
  assert.equal(plan.topology.balance.valid, true);
  assert.equal(plan.topology.ordering, "morton-z");
  assert.ok(plan.topology.blockCount > 0);
  if (plan.adaptive) {
    assert.ok(plan.patches.length >= 1);
    assert.ok(plan.patches.length >= 4);
    assert.ok(plan.quality.patchCount >= plan.quality.levelCount - 1);
    assert.ok(plan.quality.levelCount >= 3);
    assert.ok(plan.quality.levelCount <= 7);
    assert.ok(plan.finestDx < plan.base.dx);
    assert.ok(plan.quality.characteristicCells > plan.base.quality.characteristicCells);
    assert.ok(plan.quality.surfaceBlockCount >= 2);
    assert.ok(plan.quality.surfaceRegionsCovered >= 1);
    assert.ok(plan.patches
      .filter((patch) => patch.level === plan.quality.deepestSurfaceLevel)
      .every((patch) => patch.surfaceBlock), "minimum spacing must be restricted to surface blocks");
    const siblingSurfaceBlocks = plan.patches.filter((patch) => patch.level === 2 && patch.surfaceBlock);
    assert.ok(siblingSurfaceBlocks.length >= 2, "AMR should create multiple same-level surface blocks");
    assert.ok(new Set(siblingSurfaceBlocks.map((patch) => patch.parentId)).size >= 1);
    for (const patch of siblingSurfaceBlocks) {
      assert.ok(domainIntersectsBounds(patch.domain, objectBounds));
      assert.ok(touchesObjectSurface(patch.domain, objectBounds, patch.dx * 2.1));
      assert.ok(
        ["x", "y", "z"].some((axis) => patch.domain.size[axis] <= objectSize[axis] * 0.55 + patch.dx * 4.1),
        "surface refinement must remain a thin geometry-following band",
      );
    }
    for (const patch of plan.patches) {
      assert.ok(patch.parentId);
      assert.equal(patch.storageGrid.x, patch.grid.x + patch.haloCells * 2);
      assert.equal(patch.storageGrid.y, patch.grid.y + patch.haloCells * 2);
      assert.equal(patch.storageGrid.z, patch.grid.z + patch.haloCells * 2);
      if (patch.wholeObjectCoverage) {
        assert.ok(patch.domain.origin.x <= objectBounds.min.x);
        assert.ok(patch.domain.origin.y <= objectBounds.min.y);
        assert.ok(patch.domain.origin.z <= objectBounds.min.z);
        assert.ok(patch.domain.origin.x + patch.domain.size.x >= objectBounds.max.x);
        assert.ok(patch.domain.origin.y + patch.domain.size.y >= objectBounds.max.y);
        assert.ok(patch.domain.origin.z + patch.domain.size.z >= objectBounds.max.z);
      }
    }
    const wakePatches = plan.patches.filter((patch) => patch.wakeBlock);
    assert.ok(wakePatches.length <= 1, "the optional wake must use one uniform leaf resolution");
    if (wakePatches.length) {
      const wakePatch = wakePatches[0];
      assert.equal(wakePatch.uniformWakeBlock, true);
      assert.equal(wakePatch.wakeAxis, "x");
      assert.equal(wakePatch.wakeSign, 1);
      assert.match(wakePatch.focus, /uniform-spare-budget-wake/);
      assert.ok(wakePatch.wakeLength >= streamwiseSpan * 0.25);
      assert.ok(plan.quality.deepestSurfaceLevel - wakePatch.level >= 2);
      assert.ok(plan.quality.deepestSurfaceLevel - wakePatch.level <= 3);
    }
    if (budgetCells === 250000) {
      assert.equal(plan.quality.levelCount, 6);
      assert.equal(plan.quality.deepestSurfaceLevel, 5);
      assert.ok(plan.quality.wakeConnectorLevel <= Math.max(0, plan.quality.deepestSurfaceLevel - 2));
      assert.ok(plan.quality.budgetUtilization >= 0.85);
    }
    const flowPatch = createFlowDrivenRefinementPatch(plan, {
      valid: true,
      method: "test-pressure-gradient-vorticity-q",
      sampledCells: 1000,
      selectedCells: 100,
      selectedFraction: 0.1,
      thresholds: { pressureGradient: 1, vorticity: 1, q: 1 },
      maxima: { pressureGradient: 4, vorticity: 3, q: 2 },
      weightedCenter: { x: 0.55, y: 0, z: 0 },
      bounds: {
        min: { x: 0.25, y: -0.18, z: -0.2 },
        max: { x: 0.85, y: 0.18, z: 0.2 },
      },
    });
    if (plan.flowReserveCells > 0) {
      assert.ok(flowPatch, "A valid flow hotspot should use the reserved budget.");
      assert.equal(flowPatch.surfaceCoverage, false);
      assert.ok(plan.allocatedCells + flowPatch.storageCellCount <= budgetCells);
    } else {
      assert.equal(flowPatch, null, "surface-only policy must not add a pilot-flow refinement patch");
    }
  }

  const summary = adaptiveMeshSummary(plan);
  assert.equal(summary.allocatedCells, plan.allocatedCells);
  assert.equal(summary.patches.length, plan.patches.length);
  if (plan.adaptive) {
    const summarizedWake = summary.patches.find((patch) => patch.wakeBlock);
    const plannedWake = plan.patches.find((patch) => patch.wakeBlock);
    assert.equal(summarizedWake?.wakeLength, plannedWake?.wakeLength);
    assert.equal(summary.quality.finestWakeCells, plan.quality.finestWakeCells);
    assert.equal(summary.topology.balance.valid, true);
    assert.equal(summary.topology.blockCount, plan.topology.blockCount);
  }
}

const lowBudget = createBudgetedAdaptiveMesh({
  domain,
  objectBounds,
  objectSize,
  targetCells: 8192,
  maxCells: 8192,
  flow: "-z",
});
assert.ok(lowBudget.allocatedCells <= 8192);

const reverseWake = createBudgetedAdaptiveMesh({
  domain: {
    center: { x: 0, y: 0, z: -1.26 },
    size: { x: 4.06, y: 3.52, z: 6.72 },
  },
  objectBounds,
  objectSize,
  targetCells: 400000,
  maxCells: 400000,
  flow: "-z",
  hMin: 0.02,
  complexity: compactSurfaceComplexity,
});
assert.ok(reverseWake.adaptive);
const reverseWakePatch = reverseWake.patches.find((patch) => patch.wakeBlock);
assert.ok(reverseWakePatch);
assert.equal(reverseWakePatch.wakeAxis, "z");
assert.equal(reverseWakePatch.wakeSign, -1);
assert.ok(reverseWakePatch.domain.origin.z < objectBounds.min.z);

for (const flow of ["+x", "-x", "+y", "-y", "+z", "-z"]) {
  const axis = flow.at(-1);
  const sign = flow.startsWith("-") ? -1 : 1;
  const plan = createBudgetedAdaptiveMesh({
    domain: {
      center: { x: 0, y: 0, z: 0 },
      size: { x: 10, y: 10, z: 10 },
    },
    objectBounds,
    objectSize,
    targetCells: 400000,
    maxCells: 400000,
    flow,
    hMin: 0.02,
    complexity: compactSurfaceComplexity,
  });
  assert.ok(plan.adaptive, `${flow} should create an adaptive plan`);
  const wake = plan.patches.find((patch) => patch.wakeBlock);
  assert.ok(wake, `${flow} should use spare cells for one uniform wake`);
  assert.equal(wake.wakeAxis, axis);
  assert.equal(wake.wakeSign, sign);
  if (sign > 0) {
    assert.ok(
      wake.domain.origin[axis] + wake.domain.size[axis] >= objectBounds.max[axis] + objectSpan * 0.5 - 1e-9,
      `${flow} wake should extend downstream`,
    );
  } else {
    assert.ok(
      wake.domain.origin[axis] <= objectBounds.min[axis] - objectSpan * 0.5 + 1e-9,
      `${flow} wake should extend downstream`,
    );
  }
}

const localizedFeatures = createBudgetedAdaptiveMesh({
  domain,
  objectBounds,
  objectSize,
  targetCells: 600000,
  maxCells: 600000,
  flow: "+x",
  complexity: {
    className: "high",
    score: 0.9,
    thinness: 0.07,
    meanCurvature: 0.6,
    maxCurvature: 0.9,
    sharpEdgeRatio: 0.2,
    featureBoundsNormalized: {
      min: { x: 0, y: 0, z: 0.2 },
      max: { x: 0.18, y: 1, z: 0.8 },
    },
  },
});
assert.ok(localizedFeatures.patches.length >= 4);
const localizedFeaturePatch = localizedFeatures.patches.find((patch) => patch.surfaceBlock && patch.level >= 2 && patch.regionPriority > 1);
assert.ok(localizedFeaturePatch);
assert.ok(localizedFeaturePatch.featureBounds);
assert.ok(localizedFeatures.allocatedCells <= localizedFeatures.staticBudgetCells);

const representative = adaptiveMeshSummary(createBudgetedAdaptiveMesh({
  domain,
  objectBounds,
  objectSize,
  targetCells: 250000,
  maxCells: 250000,
  flow: "+x",
  complexity: { className: "high", score: 0.82 },
}));
console.log(JSON.stringify({
  allocatedCells: representative.allocatedCells,
  effectiveLeafCells: representative.effectiveLeafCells,
  levelCount: representative.quality.levelCount,
  surfaceRegionsCovered: representative.quality.surfaceRegionsCovered,
  wakeConnectorLevel: representative.quality.wakeConnectorLevel,
  budgetUtilization: representative.quality.budgetUtilization,
}));

function domainIntersectsBounds(domain, bounds) {
  return ["x", "y", "z"].every((axis) => (
    domain.origin[axis] < bounds.max[axis] && domain.origin[axis] + domain.size[axis] > bounds.min[axis]
  ));
}

function touchesObjectSurface(domain, bounds, tolerance) {
  return ["x", "y", "z"].some((axis) => {
    const minimum = domain.origin[axis];
    const maximum = minimum + domain.size[axis];
    return (
      minimum <= bounds.min[axis] + tolerance && maximum >= bounds.min[axis] - tolerance
    ) || (
      minimum <= bounds.max[axis] + tolerance && maximum >= bounds.max[axis] - tolerance
    );
  });
}
