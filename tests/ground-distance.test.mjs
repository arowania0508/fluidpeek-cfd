import test from 'node:test';
import assert from 'node:assert/strict';
import {groundDistanceOffsetCells} from '../src/config.js';

const axes = ['x', 'y', 'z'];
const root = {origin:{x:-3,y:7,z:2},size:{x:4,y:6,z:8},cellSize:.2};
for (const axis of axes) for (const sign of ['-', '+']) {
  const direction = sign + axis;
  const flow = '+' + axes.find(a => a !== axis);
  test(`AMR Ground physical distance ${direction}`, () => {
    for (const dx of [.2,.1,.05]) for (const gap of [0, .4]) {
      const grid = {x:12,y:12,z:12}, halo = 2;
      const plane = root.origin[axis] + (sign === '+' ? root.size[axis] : 0);
      const origin = {...root.origin};
      origin[axis] = sign === '-' ? plane + gap - halo*dx : plane - gap - (grid[axis]-halo)*dx;
      const domain = {origin,cellSize:dx};
      const offset = groundDistanceOffsetCells(grid,domain,{
        groundDomain:root,groundEnabled:true,groundDirection:direction,flow,
      });
      for (const layer of [0,1,2,3]) {
        const index = sign === '-' ? halo + layer : grid[axis]-1-halo-layer;
        const latticeDistance = sign === '-' ? index+.5 : grid[axis]-index-.5;
        const distance = (offset+latticeDistance)*dx;
        assert.ok(Math.abs(distance - (gap+(layer+.5)*dx)) < 1e-12);
      }
    }
  });
}
test('standalone root, disabled Ground and incompatible Ground retain zero offset', () => {
  const grid = {x:20,y:30,z:40};
  for(const axis of axes) for(const sign of ['-','+']) {
    assert.equal(groundDistanceOffsetCells(grid,root,{
      groundEnabled:true,groundDirection:sign+axis,flow:'+'+axes.find(a=>a!==axis),
    }),0);
  }
  assert.equal(groundDistanceOffsetCells(grid,root,{groundEnabled:false}),0);
  assert.equal(groundDistanceOffsetCells(grid,root,{groundEnabled:true,groundDirection:'-z',flow:'+z'}),0);
});
