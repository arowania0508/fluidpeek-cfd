import test from 'node:test';
import assert from 'node:assert/strict';
import { resolveCompositePressureIterations } from '../src/CompositeGpuPressureSolver.js';

test('global PCG keeps the default but honors larger explicit iteration budgets', () => {
  assert.equal(resolveCompositePressureIterations(), 256);
  assert.equal(resolveCompositePressureIterations({ compositePressureIterations: 512 }), 512);
  assert.equal(resolveCompositePressureIterations({ compositePressureIterations: 96.8 }), 96);
  assert.equal(resolveCompositePressureIterations({ compositePressureIterations: 5000 }), 1024);
  assert.equal(resolveCompositePressureIterations({ compositePressureIterations: 1 }), 48);
  assert.equal(resolveCompositePressureIterations({ compositePressureIterations: NaN }), 256);
});
