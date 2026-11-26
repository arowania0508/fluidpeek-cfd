import assert from "node:assert/strict";
import { relativeVelocityFieldChange } from "../src/ConvergenceMetrics.js";

const reference = new Float32Array([
  1, 0, 0, 0,
  0, 2, 0, 0,
]);
const unchanged = reference.slice();
const changed = new Float32Array([
  1.1, 0, 0, 0,
  0, 1.8, 0, 0,
]);

assert.equal(relativeVelocityFieldChange(null, reference), null);
assert.equal(relativeVelocityFieldChange(reference, unchanged), 0);
const change = relativeVelocityFieldChange(reference, changed);
assert.ok(change > 0.1 && change < 0.2);

console.log("Dimensionless convergence field-change metric verified.");
