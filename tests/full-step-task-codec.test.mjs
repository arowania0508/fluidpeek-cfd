import assert from "node:assert/strict";
import {
  decodeFullStepResult,
  decodeFullStepTask,
  encodeFullStepResult,
  encodeFullStepTask,
  FULL_STEP_PROTOCOL,
} from "../src/distributed/FullStepTaskCodec.js";

const metadata = {
  blockId: "block-000",
  globalGrid: { x: 8, y: 4, z: 4 },
  storage: { min: { x: 0, y: 0, z: 0 }, max: { x: 6, y: 4, z: 4 } },
  core: { min: { x: 0, y: 0, z: 0 }, max: { x: 4, y: 4, z: 4 } },
  dt: 0.01,
  dx: 0.1,
};
const storageCells = 6 * 4 * 4;
const coreCells = 4 * 4 * 4;
const velocity = Float32Array.from({ length: storageCells * 4 }, (_, index) => index * 0.001);
const pressure = Float32Array.from({ length: storageCells }, (_, index) => index * -0.01);
const mask = new Float32Array(storageCells).fill(1);
const sdf = new Float32Array(storageCells).fill(2);
const turbulence = Float32Array.from({ length: storageCells * 4 }, (_, index) => 0.1 + index * 0.0001);

const decodedTask = decodeFullStepTask(encodeFullStepTask({ metadata, velocity, pressure, turbulence, mask, sdf }));
assert.equal(decodedTask.metadata.protocol, FULL_STEP_PROTOCOL);
assert.equal(decodedTask.metadata.blockId, metadata.blockId);
assert.deepEqual(Array.from(decodedTask.velocity), Array.from(velocity));
assert.deepEqual(Array.from(decodedTask.pressure), Array.from(pressure));
assert.deepEqual(Array.from(decodedTask.turbulence), Array.from(turbulence));

const coreVelocity = velocity.slice(0, coreCells * 4);
const corePressure = pressure.slice(0, coreCells);
const coreTurbulence = turbulence.slice(0, coreCells * 4);
const decodedResult = decodeFullStepResult(encodeFullStepResult({
  metadata: { blockId: metadata.blockId, divergenceL2: 1e-4 },
  velocity: coreVelocity,
  pressure: corePressure,
  turbulence: coreTurbulence,
}));
assert.equal(decodedResult.metadata.protocol, FULL_STEP_PROTOCOL);
assert.equal(decodedResult.velocity.length, coreCells * 4);
assert.equal(decodedResult.pressure.length, coreCells);
assert.equal(decodedResult.turbulence.length, coreCells * 4);

console.log("full-step task codec: ok");
