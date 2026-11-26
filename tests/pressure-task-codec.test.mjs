import assert from "node:assert/strict";
import test from "node:test";

import {
  decodePressureResult,
  decodePressureTask,
  encodePressureResult,
  encodePressureTask,
} from "../src/distributed/PressureTaskCodec.js";

test("pressure task codec preserves metadata and fields", () => {
  const metadata = {
    blockId: "block-001",
    globalGrid: { x: 8, y: 6, z: 4 },
    storage: { min: { x: 1, y: 1, z: 0 }, max: { x: 5, y: 4, z: 3 } },
    core: { min: { x: 2, y: 2, z: 1 }, max: { x: 4, y: 3, z: 2 } },
    dx: 0.01,
    dt: 0.002,
    iterations: 12,
  };
  const length = 4 * 3 * 3;
  const values = Float32Array.from({ length }, (_, index) => index * 0.25);
  const decoded = decodePressureTask(encodePressureTask({
    metadata,
    pressure: values,
    divergence: values.map((value) => -value),
    mask: new Float32Array(length).fill(1),
    sdf: new Float32Array(length).fill(0.5),
  }));
  assert.equal(decoded.metadata.blockId, metadata.blockId);
  assert.deepEqual(decoded.metadata.storage, metadata.storage);
  assert.deepEqual(Array.from(decoded.pressure), Array.from(values));
  assert.equal(decoded.mask.length, length);
});

test("pressure result codec preserves a core result", () => {
  const pressure = Float32Array.from([1.25, -0.5, 0, 9]);
  const decoded = decodePressureResult(encodePressureResult({
    metadata: { blockId: "block-abc", residualL2: 1e-5, iterations: 16 },
    pressure,
  }));
  assert.equal(decoded.metadata.blockId, "block-abc");
  assert.deepEqual(Array.from(decoded.pressure), Array.from(pressure));
});
