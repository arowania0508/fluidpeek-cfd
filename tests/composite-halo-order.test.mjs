import test from 'node:test';
import assert from 'node:assert/strict';
import { advanceCompositeAmrGpuResident } from '../src/CompositeAmrStepper.js';

for(const initialized of [false,true]) {
  test(`parent-level copies are synchronized before finer prolongation (initialized=${initialized})`,async()=>{
    const events=[];
    const solver=id=>({id,options:{massConservationEnabled:false},
      device:{queue:{async onSubmittedWorkDone(){}}},
      copyFieldsFromSolverGpu(parent){events.push(`halo:${parent.id}->${id}`);},
      restrictFieldsFromSolverGpu(){},refluxFieldsFromSolverGpu(){},
      async advancePredictorAsync(){events.push(`predict:${id}`);},
      async completeExternalProjectionAsync(){}});
    const base=solver('base'),a=solver('a'),b=solver('b'),c=solver('c');
    const projector={solveCount:initialized?1:0,setOptions(){},
      async synchronizeLocalCopies(){events.push('synchronize');return {applied:true,sameLevelHaloCopies:10};},
      async project(){this.solveCount++;return {};},async readPcgState(){return {};}};
    const runtime={solvers:new Map([['a',{solver:a}],['b',{solver:b}],['c',{solver:c}]]),compositePressureProjector:projector};
    const result=await advanceCompositeAmrGpuResident({
      plan:{adaptive:true,patches:[{id:'a',level:1},{id:'b',level:2,parentId:'a'},{id:'c',level:3,parentId:'b'}]},
      runtimeCache:runtime,baseSolver:base,steps:1,advanceBaseResident:async()=>{throw new Error('Unexpected legacy solve');}});
    const beforePredictor=events.slice(0,events.indexOf('predict:base'));
    assert.deepEqual(beforePredictor,initialized?[
      'halo:base->a','synchronize','halo:a->b','synchronize','halo:b->c','synchronize',
    ]:['halo:base->a','halo:a->b','halo:b->c']);
    assert.equal(result.sameLevelHaloSynchronizationPasses,initialized?3:0);
    assert.equal(result.fullFieldReadbacks,0);
    assert.equal(result.primaryPressureProjectionPasses,1);
  });
}
