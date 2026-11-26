import assert from "node:assert/strict";
import test from "node:test";
import {
  createAdaptiveMeshControls,
  createNearBodyShellRegions,
  createProjectedWakeStations,
  evaluateSurfaceRegion,
  normalizeFlowDirection,
  resolveMaximumRefinementLevel,
} from "../src/AdaptiveMeshCriteria.js";

const objectBounds = {
  min: { x: -0.5, y: -0.2, z: -0.3 },
  max: { x: 0.5, y: 0.2, z: 0.3 },
};
const domain = {
  center: { x: 1.5, y: 1.5, z: 0.75 },
  size: { x: 8, y: 8, z: 6 },
};

test("normalizes arbitrary flow vectors and legacy axis labels", () => {
  assert.deepEqual(normalizeFlowDirection("-z").vector, { x: 0, y: 0, z: -1 });
  const diagonal = normalizeFlowDirection({ x: 2, y: 2, z: 1 });
  assert.ok(Math.abs(Math.hypot(diagonal.vector.x, diagonal.vector.y, diagonal.vector.z) - 1) < 1e-12);
  assert.equal(diagonal.axis, "x");
  assert.equal(diagonal.axisAligned, false);
});

test("never resolves a dyadic level below an explicit minimum spacing", () => {
  const controls = createAdaptiveMeshControls({
    domain,
    objectBounds,
    hMin: 0.021,
    maxLevels: 8,
  });
  const resolved = resolveMaximumRefinementLevel(0.16, controls, 0.005);
  assert.ok(resolved.achievedHMin >= controls.hMin - 1e-12);
  assert.ok(resolved.achievedHMin * 0.5 < controls.hMin);
});

test("defaults to automatic surface refinement and a 0.5C spare wake", () => {
  const controls = createAdaptiveMeshControls({ domain, objectBounds });
  assert.equal(controls.surfaceRefinement, true);
  assert.equal(controls.wakeRefinement, true);
  assert.equal(controls.wakeLengthC, 0.5);

  const stations = createProjectedWakeStations({
    objectBounds,
    wakeStartBounds: objectBounds,
    domain,
    flowDirection: { x: 1, y: 0, z: 0 },
    characteristicLength: 1,
    stationCount: 2,
  });
  assert.equal(stations.length, 2);
  assert.ok(Math.abs(stations.at(-1).endC - 0.5) < 1e-9);
});

test("creates a widening projected wake for diagonal flow", () => {
  const direction = normalizeFlowDirection([1, 1, 0.5]).vector;
  const stations = createProjectedWakeStations({
    objectBounds,
    wakeStartBounds: {
      min: { x: -0.8, y: -0.5, z: -0.6 },
      max: { x: 0.8, y: 0.5, z: 0.6 },
    },
    domain,
    flowDirection: direction,
    characteristicLength: 1,
    wakeLengthC: 3,
    stationCount: 3,
  });
  assert.equal(stations.length, 3);
  assert.ok(stations[0].startC > 0);
  assert.ok(Math.abs(stations.at(-1).endC - 3) < 1e-9);
  for (let index = 1; index < stations.length; index += 1) {
    const delta = {
      x: stations[index].centerline.x - stations[index - 1].centerline.x,
      y: stations[index].centerline.y - stations[index - 1].centerline.y,
      z: stations[index].centerline.z - stations[index - 1].centerline.z,
    };
    const downstream = delta.x * direction.x + delta.y * direction.y + delta.z * direction.z;
    assert.ok(downstream > 0);
    assert.ok(stations[index].wideningEnd > stations[index - 1].wideningEnd);
  }
});

test("surface policy protects curvature, thin features, and narrow gaps", () => {
  const controls = createAdaptiveMeshControls({ domain, objectBounds, curvatureThreshold: 0.2 });
  const flat = evaluateSurfaceRegion({ areaWeight: 1, meanCurvature: 0.01 }, {
    thinness: 1,
    featureSizeRatio: 1,
  }, controls);
  const leadingEdge = evaluateSurfaceRegion({
    areaWeight: 0.2,
    meanCurvature: 0.6,
    maxCurvature: 0.9,
    thinFeatureRisk: 0.8,
    gapRisk: 0.7,
  }, { thinness: 0.1, featureSizeRatio: 0.01 }, controls);
  assert.equal(flat.critical, false);
  assert.ok(flat.coarseningAllowance >= 1);
  assert.equal(leadingEdge.critical, true);
  assert.equal(leadingEdge.coarseningAllowance, 0);
  assert.ok(leadingEdge.importance > flat.importance);
});

test("near-body shell is deterministic and non-empty", () => {
  const first = createNearBodyShellRegions({
    objectBounds,
    domain,
    characteristicLength: 1,
    rangeC: 0.5,
  });
  const second = createNearBodyShellRegions({
    objectBounds,
    domain,
    characteristicLength: 1,
    rangeC: 0.5,
  });
  assert.deepEqual(first, second);
  assert.equal(first.length, 6);
  assert.ok(first.every((region) => region.distance > 0));
});
