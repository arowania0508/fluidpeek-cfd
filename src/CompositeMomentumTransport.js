import { flowToVector } from './config.js';
import { staticCutCellShader } from './StaticCutCellShaders.js';

export function resolveTransportSubsteps(courant, target = 0.45, maximum = 64) {
  if (!(Number.isFinite(courant) && courant >= 0)) throw new Error('Non-finite composite transport Courant number.');
  if (!(target > 0 && target <= 0.5)) throw new Error('SSPRK2 transport CFL target must be in (0, 0.5].');
  if(!Number.isSafeInteger(maximum)||maximum<1)throw new Error('Invalid composite transport substep budget.');
  const count = Math.max(1, Math.ceil(courant / target));
  if (count > maximum) throw new Error(`Composite transport requires ${count} substeps; limit is ${maximum}. Reduce dt.`);
  return count;
}

function storage(device, label, size) {
  if (size > device.limits.maxStorageBufferBindingSize || size > device.limits.maxBufferSize) {
    throw new Error(`${label} exceeds the GPU storage-buffer limit.`);
  }
  return device.createBuffer({ label, size: Math.max(4, size), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
}

// Uses the existing leaf graph and authoritative projected face field. It
// owns only transport scratch/history and never builds or solves a Poisson.
export class CompositeMomentumTransport {
  constructor(projector, {stageBuffer=null} = {}) {
    this.projector = projector; this.device = projector.device; this.topology = projector.topology;
    this.buffers = {}; this.pipelines = {}; this.groups = {}; this.history = null;
    this.sharedStage=stageBuffer;
  }

  async initialize() {
    if (this.buffers.params) return this;
    const device = this.device, p = this.projector.buffers, t = this.topology;
    const response = await fetch(new URL('../shaders/compositeMomentumMuscl.wgsl?v=20261022-momentum1', import.meta.url));
    if (!response.ok) throw new Error('Failed to load composite MUSCL transport shader.');
    const source = await response.text();
    const module = device.createShaderModule({ code: t.cutCell ? staticCutCellShader('muscl', source) : source });
    for (const entryPoint of ['gradient', 'euler', 'heun']) {
      this.pipelines[entryPoint] = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } });
    }
    const fluxResponse = await fetch(new URL('../shaders/compositeTransportFlux.wgsl?v=20261022-momentum1', import.meta.url));
    if (!fluxResponse.ok) throw new Error('Failed to load composite transport flux shader.');
    this.pipelines.prepare = await device.createComputePipelineAsync({ layout: 'auto', compute: {
      module: device.createShaderModule({ code: await fluxResponse.text() }), entryPoint: 'main' } });
    const b = this.buffers;
    await globalThis.FluidPeekGpuResources.allocationScope(device,device=>{
    b.params = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    if(this.sharedStage&&this.sharedStage.size<t.cellCount*16)throw new Error('Shared transport stage buffer is too small');
    b.stage = this.sharedStage || storage(device, 'composite SSPRK2 stage velocity', t.cellCount * 16);
    b.gradients = storage(device, 'composite MUSCL limited velocity gradients', t.cellCount * 48);
    b.flux = storage(device, 'composite midpoint advecting flux', t.edgeCount * 4);
    b.previousFlux = storage(device, 'composite previous advecting face state', t.edgeCount * 4);
    b.control = storage(device, 'composite transport CFL state', 16);
    b.readback = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    });
    const bind = (pipeline, entries) => device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })) });
    this.groups.prepare = bind(this.pipelines.prepare, [[0,b.params],[1,p.cells],[2,p.faceFlux],[3,b.previousFlux],[4,b.flux],[5,b.control]]);
    const gradient = input => bind(this.pipelines.gradient, [[0,b.params],[1,p.cells],[2,p.edges],[3,p.pressurePositions],
      [4,input],[5,b.gradients],[8,p.pressureGradientWeights]]);
    const advance = (pipeline, input, output) => bind(pipeline, [[0,b.params],[1,p.cells],[2,p.edges],[3,p.pressurePositions],
      [4,input],[5,b.gradients],[6,b.flux],[7,output]]);
    this.groups.gradientOld = gradient(p.velocity); this.groups.gradientStage = gradient(b.stage);
    this.groups.euler = advance(this.pipelines.euler, p.velocity, b.stage);
    this.groups.heun = advance(this.pipelines.heun, b.stage, p.velocity);
    return this;
  }

  async measureCourant(dt,factor=0){
    const p=this.projector,d=this.device,b=this.buffers,t=this.topology;
    const params=new ArrayBuffer(64),floats=new Float32Array(params);
    new Uint32Array(params).set([t.cellCount,t.edgeCount,0,0]);floats.set([dt,factor,0,0],4);
    floats.set(flowToVector(p.baseSolver.options.flow,p.baseSolver.options.inletSpeed),8);
    floats.set(p.baseSolver.options.bodyVelocity||[0,0,0],12);d.queue.writeBuffer(b.params,0,params);
    const encoder=d.createCommandEncoder({label:'composite read-only CFL preparation'});
    encoder.clearBuffer(b.control);this.dispatch(encoder,'prepare','prepare');
    encoder.copyBufferToBuffer(b.control,0,b.readback,0,16);d.queue.submit([encoder.finish()]);
    await b.readback.mapAsync(GPUMapMode.READ);
    let copied;try{copied=b.readback.getMappedRange().slice(0);}finally{b.readback.unmap();}
    const state=new Uint32Array(copied),courant=new Float32Array(copied)[0];
    if(state[1]||!(courant>=0&&Number.isFinite(courant)))throw new Error('Non-finite conservative advecting face flux.');
    return {params,courant};
  }
  async measureCurrentFaceRate(){return (await this.measureCourant(1,0)).courant;}

  async advance({onTimeStepLimit}={}) {
    const p = this.projector, device = this.device, t = this.topology, b = this.buffers;
    if (!p.faceFluxHistoryValid || !p.solveCount) throw new Error('Conservative transport requires an initialized projected face field.');
    let dt = Number(p.baseSolver.options.dt);
    if (!(dt > 0 && Number.isFinite(dt))) throw new Error('Invalid composite transport dt.');
    const step = p.baseSolver.stepCount;
    const generations = t.sources.map(s => Number(s.solver.fieldGeneration) || 0);
    const validHistory = Boolean(this.history && this.history.step + 1 === step &&
      generations.every((value, i) => value === this.history.generations[i]));
    const innerTarget=Number(p.options.compositeTransportCfl)||.45,maximumSubsteps=Number(p.options.compositeTransportMaxSubsteps)||64;
    resolveTransportSubsteps(0,innerTarget,maximumSubsteps);
    const outerTarget=Math.min(1,Number(p.baseSolver.options.cflTarget)||1,innerTarget*maximumSubsteps);
    let measured,cflChecks=0;
    for(let attempt=0;attempt<8;attempt++){
      measured=await this.measureCourant(dt,validHistory ? .5*dt/this.history.dt : 0);cflChecks++;
      if(measured.courant<=outerTarget*(1+1e-6))break;
      if(!onTimeStepLimit)throw new Error('Outer face CFL exceeds target; reduce common dt before transport.');
      dt*=.99999*outerTarget/measured.courant;onTimeStepLimit(dt);measured=null;
    }
    if(!measured)throw new Error('Cannot satisfy extrapolated face CFL before transport.');
    const {params,courant}=measured,floats=new Float32Array(params);
    const substeps = resolveTransportSubsteps(courant,innerTarget,maximumSubsteps);
    floats[4] = dt / substeps; device.queue.writeBuffer(b.params, 0, params);
    const encoder = device.createCommandEncoder({ label: 'composite MUSCL SSPRK2 momentum transport' });
    for (let i = 0; i < substeps; i++) {
      this.dispatch(encoder, 'gradient', 'gradientOld'); this.dispatch(encoder, 'euler', 'euler');
      this.dispatch(encoder, 'gradient', 'gradientStage'); this.dispatch(encoder, 'heun', 'heun');
    }
    encoder.copyBufferToBuffer(p.buffers.faceFlux, 0, b.previousFlux, 0, t.edgeCount * 4);
    device.queue.submit([encoder.finish()]);
    this.history = { step, dt, generations };
    return { method: 'composite-muscl-ssprk2', dt, outerCflTarget:outerTarget, innerCfl:courant/substeps, substeps, maximumCourant: courant, midpointFaceExtrapolation: validHistory,
      scalarReadbackBytes:16*cflChecks, cpuFieldReadbacks: 0, persistentGpuBytes: this.gpuBytes() };
  }

  dispatch(encoder, name, group) {
    const pass = encoder.beginComputePass({ label: 'composite transport ' + name });
    pass.setPipeline(this.pipelines[name]); pass.setBindGroup(0, this.groups[group]);
    pass.dispatchWorkgroups(Math.ceil(this.topology.cellCount / 256)); pass.end();
  }

  gpuBytes() { return Object.values(this.buffers).reduce((sum, b) => sum + (b===this.sharedStage?0:b.size), 0); }
  dispose() { for (const buffer of Object.values(this.buffers)) if(buffer!==this.sharedStage)buffer.destroy(); this.buffers = {}; this.history = null; }
}
