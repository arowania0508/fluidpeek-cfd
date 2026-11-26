import {buildStaticCutCellWallGeometry} from './StaticCutCellWallGeometry.js';
import {cutCellForceCoefficients} from './StaticCutCellWallPhysics.js';
import {flowToVector} from './config.js';

function storage(device,label,size){
  size=Math.max(16,size);
  if(size>device.limits.maxStorageBufferBindingSize||size>device.limits.maxBufferSize)throw new Error(label+' exceeds GPU limits');
  return device.createBuffer({label,size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
}
function bind(device,pipeline,entries){
  return device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:entries.map(([binding,buffer])=>({binding,resource:{buffer}}))});
}

// Experimental physical-wall traction operator, not the block IBM or a turbulence model.
export class StaticCutCellWallBoundary {
  constructor(projector,options={}){
    if(!projector?.initialized||!projector.topology.cutCell)throw new Error('Cut-wall boundary requires an initialized experimental projector');
    this.projector=projector;this.topology=projector.topology;this.device=projector.device;
    this.options={viscosity:projector.baseSolver.options.viscosity,density:projector.baseSolver.options.density??1,
      wallModel:projector.baseSolver.options.wallModel??'no-slip',speed:projector.baseSolver.options.inletSpeed??1,
      pressureReference:0,momentOrigin:[0,0,0],...options};
    if(options.wallVelocity===undefined&&projector.baseSolver.options.bodyVelocity?.some(v=>Math.abs(v)>1e-12))throw new Error('Moving-wall velocity must be explicit; static Cut-cell normal motion is unsupported');
    this.geometry=buildStaticCutCellWallGeometry(this.topology,this.options);
    this.buffers={};this.pipelines={};this.groups={};this.levels=[];
    this.validate();
  }
  validate(){
    const o=this.options;
    if(![o.viscosity,o.density,o.speed].every(v=>v>0&&Number.isFinite(v)&&Math.fround(v)>0&&Number.isFinite(Math.fround(v)))||
      !['no-slip','equilibrium'].includes(o.wallModel)||!Number.isFinite(Math.fround(o.pressureReference))||o.momentOrigin.length!==3||!o.momentOrigin.every(Number.isFinite))throw new Error('Invalid experimental cut-wall model options');
    if(this.topology.cutCell.geometry.revision!==this.topology.cutCell.revision)throw new Error('Cut-wall geometry changed; rebuild boundary and projector');
  }
  async initialize(){
    const d=this.device,b=this.buffers,p=this.projector.buffers,t=this.topology,g=this.geometry;
    if(b.params)return this;
    const load=async file=>{const response=await fetch(new URL('../shaders/'+file,import.meta.url));if(!response.ok)throw new Error('Cannot load '+file);return d.createShaderModule({code:await response.text()});};
    const module=await load('staticCutCellWall.wgsl');
    for(const entryPoint of ['evaluate','control','euler','heun','reduce'])this.pipelines[entryPoint]=await d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint}});
    this.pipelines.sum=await d.createComputePipelineAsync({layout:'auto',compute:{module:await load('staticCutCellForceReduce.wgsl'),entryPoint:'main'}});
    await globalThis.FluidPeekGpuResources.allocationScope(d,d=>{
    b.params=d.createBuffer({size:64,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    b.offsets=storage(d,'cut-wall offsets',g.offsets.byteLength);b.walls=storage(d,'cut-wall geometry',g.wallBuffer.byteLength);
    b.stencil=storage(d,'cut-wall fluid-side gradient stencils',g.stencilBuffer.byteLength);
    b.result=storage(d,'cut-wall traction and control',Math.max(80,16+g.walls.length*64));
    b.oldVelocity=storage(d,'cut-wall SSPRK2 old velocity',t.cellCount*16);
    b.checkpointVelocity=storage(d,'cut-wall rejected-step rollback',t.cellCount*16);
    b.bulkForce=storage(d,'cut-cell bulk viscous force',t.cellCount*16);
    b.controlRead=d.createBuffer({size:16,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    b.forceRead=d.createBuffer({size:48,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    d.queue.writeBuffer(b.offsets,0,g.offsets);d.queue.writeBuffer(b.walls,0,g.wallBuffer);d.queue.writeBuffer(b.stencil,0,g.stencilBuffer);
    this.groups.evaluate=bind(d,this.pipelines.evaluate,[[0,b.params],[1,p.cells],[2,b.offsets],[3,b.walls],[4,b.stencil],[5,p.velocity],[6,p.pressure],[7,p.pressureGradient],[8,b.result]]);
    this.groups.control=bind(d,this.pipelines.control,[[0,b.params],[1,p.cells],[2,b.offsets],[8,b.result],[11,b.bulkForce]]);
    this.groups.euler=bind(d,this.pipelines.euler,[[0,b.params],[1,p.cells],[2,b.offsets],[5,p.velocity],[8,b.result],[11,b.bulkForce]]);
    this.groups.heun=bind(d,this.pipelines.heun,[[0,b.params],[1,p.cells],[2,b.offsets],[5,p.velocity],[8,b.result],[9,b.oldVelocity],[11,b.bulkForce]]);
    let count=Math.max(1,Math.ceil(g.walls.length/256)),input=storage(d,'cut-wall first force partials',count*48);b.firstPartials=input;
    this.groups.reduce=bind(d,this.pipelines.reduce,[[0,b.params],[8,b.result],[10,input]]);
    while(count>1){
      const output=storage(d,'cut-wall force reduction',Math.ceil(count/256)*48),params=d.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
      d.queue.writeBuffer(params,0,new Uint32Array([count,0,0,0]));
      this.levels.push({params,output,count:Math.ceil(count/256),group:bind(d,this.pipelines.sum,[[0,params],[1,input],[2,output]])});
      input=output;count=Math.ceil(count/256);
    }
    this.finalPartial=input;
    });
    this.writeParams(0);return this;
  }
  writeParams(dt){
    this.validate();const o=this.options,data=new ArrayBuffer(64),f=new Float32Array(data);
    new Uint32Array(data).set([this.topology.cellCount,this.geometry.walls.length,Number(o.wallModel==='equilibrium'),0]);
    f.set([dt,o.viscosity,o.density,o.pressureReference],4);f[8]=o.speed;
    f.set(o.momentOrigin.map((v,a)=>v-this.topology.cutCell.positionOrigin[a]),12);
    this.device.queue.writeBuffer(this.buffers.params,0,data);
    this.currentDt=dt;
  }
  dispatch(encoder,name,count=Math.ceil(this.topology.cellCount/256),group=this.groups[name]){
    const pass=encoder.beginComputePass({label:'experimental cut-wall '+name});pass.setPipeline(this.pipelines[name]);pass.setBindGroup(0,group);pass.dispatchWorkgroups(Math.max(1,count));pass.end();
  }
  encodeEvaluate(encoder,{resetControl=true}={}){this.validate();this.bulkViscosity?.encodeEvaluate(encoder);if(resetControl)encoder.clearBuffer(this.buffers.result,0,16);this.dispatch(encoder,'evaluate');this.dispatch(encoder,'control');}
  async evaluate(){this.writeParams(0);const e=this.device.createCommandEncoder();this.encodeEvaluate(e);this.device.queue.submit([e.finish()]);}
  async readForces(reference){
    this.validate();const d=this.device,b=this.buffers,e=d.createCommandEncoder();
    // Never report an SSPRK predictor-stage traction as the current fluid force.
    this.writeParams(this.currentDt||0);this.encodeEvaluate(e);
    this.dispatch(e,'reduce',Math.ceil(this.geometry.walls.length/256));
    for(const level of this.levels)this.dispatch(e,'sum',level.count,level.group);
    e.copyBufferToBuffer(this.finalPartial,0,b.forceRead,0,48);e.copyBufferToBuffer(b.result,0,b.controlRead,0,16);d.queue.submit([e.finish()]);
    await b.forceRead.mapAsync(GPUMapMode.READ);const f=new Float32Array(b.forceRead.getMappedRange().slice(0));b.forceRead.unmap();
    await b.controlRead.mapAsync(GPUMapMode.READ);const control=new Uint32Array(b.controlRead.getMappedRange().slice(0));b.controlRead.unmap();
    if(control[1]||!f.every(Number.isFinite))throw new Error('Non-finite cut-wall traction');
    const direction=this.options.flowDirection||flowToVector(this.projector.baseSolver.options.flow,1);
    const lift=this.options.liftDirection||(Math.abs(direction[1])/Math.hypot(...direction)>.95?[0,0,1]:[0,1,0]);
    const coefficients=cutCellForceCoefficients([...f.slice(0,3)],[...f.slice(4,7)],{density:this.options.density,speed:this.options.speed,flowDirection:direction,liftDirection:lift,...reference});
    if(this.options.wallModel==='no-slip'&&f[11]>2)coefficients.warnings.push('No-slip wall-normal resolution is not certified: maximum sample y+ exceeds 2.');
    if(!(f[3]>0))coefficients.warnings.push('No physical wall area is represented.');
    if(this.projector.lastSolve?.converged===false)coefficients.warnings.push('Last composite projection was unconverged; reported forces are not validated.');
    return {...coefficients,moment:[...f.slice(8,11)],wallArea:f[3],areaMeanCp:f[3]?f[7]/f[3]:null,maximumYPlus:f[11],cpuReadbackBytes:64};
  }
  async readSurfaceSamples(){
    // Optional postprocessing readback, not used by time integration or force reduction.
    this.writeParams(this.currentDt||0);const d=this.device,b=this.buffers,e=d.createCommandEncoder();this.encodeEvaluate(e);
    const read=d.createBuffer({size:b.result.size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    try{
      e.copyBufferToBuffer(b.result,0,read,0,read.size);d.queue.submit([e.finish()]);await read.mapAsync(GPUMapMode.READ);
      const data=new Float32Array(read.getMappedRange().slice(0));read.unmap();
      return this.geometry.walls.map((w,i)=>({point:[...w.point],normal:[...w.normal],area:w.area,cp:data[4+i*16+3],yPlus:data[4+i*16+7],
        pressureForce:[...data.subarray(4+i*16,7+i*16)],viscousForce:[...data.subarray(8+i*16,11+i*16)],
        sampleNormalSpeed:data[16+i*16],prescribedWallNormalFlux:0,wallVelocity:[...w.velocity]}));
    }finally{read.destroy();}
  }
  async advance(dt,{maximumSubsteps=256,cfl=.2}={}){
    if(!(dt>0&&Math.fround(dt)>0&&Number.isFinite(Math.fround(dt))&&cfl>0&&cfl<=.25&&Number.isInteger(maximumSubsteps)&&maximumSubsteps>=1&&maximumSubsteps<=4096))throw new Error('Invalid cut-wall time step');
    const d=this.device,b=this.buffers;this.writeParams(dt);
    let e=d.createCommandEncoder();this.encodeEvaluate(e);e.copyBufferToBuffer(b.result,0,b.controlRead,0,16);d.queue.submit([e.finish()]);
    await b.controlRead.mapAsync(GPUMapMode.READ);const data=b.controlRead.getMappedRange().slice(0);b.controlRead.unmap();
    const control=new Uint32Array(data),courant=new Float32Array(data)[0],substeps=Math.max(1,Math.ceil(courant/cfl));
    if(control[1]||!Number.isFinite(courant))throw new Error('Invalid cut-wall viscous rate');
    if(substeps>maximumSubsteps)throw new Error(`Cut-wall viscous operator requires ${substeps} substeps; reduce dt. Flux and volume are not clipped.`);
    this.writeParams(dt/substeps);e=d.createCommandEncoder();
    e.copyBufferToBuffer(this.projector.buffers.velocity,0,b.checkpointVelocity,0,this.topology.cellCount*16);e.clearBuffer(b.result,0,16);
    for(let s=0;s<substeps;s++){
      e.copyBufferToBuffer(this.projector.buffers.velocity,0,b.oldVelocity,0,this.topology.cellCount*16);
      this.encodeEvaluate(e,{resetControl:false});this.dispatch(e,'euler');this.encodeEvaluate(e,{resetControl:false});this.dispatch(e,'heun');
    }
    this.encodeEvaluate(e,{resetControl:false});
    e.copyBufferToBuffer(b.result,0,b.controlRead,0,16);d.queue.submit([e.finish()]);
    await b.controlRead.mapAsync(GPUMapMode.READ);const final=b.controlRead.getMappedRange().slice(0);b.controlRead.unmap();
    const finalFlags=new Uint32Array(final),maximumSubstepCourant=new Float32Array(final)[0];
    if(finalFlags[1]||!(maximumSubstepCourant<=cfl*(1+1e-5))){
      e=d.createCommandEncoder();e.copyBufferToBuffer(b.checkpointVelocity,0,this.projector.buffers.velocity,0,this.topology.cellCount*16);d.queue.submit([e.finish()]);
      throw new Error('Cut-wall stage exceeded its stability bound; velocity restored. Reduce dt.');
    }
    return {operator:'cut-wall-traction-ssprk2',substeps,maximumCourant:courant,maximumSubstepCourant,wallModel:this.options.wallModel,
      bulkViscosity:!!this.bulkViscosity,eddyViscosity:!!this.bulkViscosity?.turbulent,note:this.bulkViscosity?'Molecular/optional eddy bulk stress and cut-wall traction; no IBM, advection, k/omega transport or Poisson is advanced by this method.':'Boundary viscous traction only; no bulk diffusion, IBM, advection or Poisson is advanced by this method.'};
  }
  gpuBytes(){return Object.values(this.buffers).reduce((s,b)=>s+b.size,0)+this.levels.reduce((s,l)=>s+l.params.size+l.output.size,0);}
  dispose(){this.bulkViscosity?.dispose();for(const b of Object.values(this.buffers))b.destroy();for(const l of this.levels){l.params.destroy();l.output.destroy();}this.buffers={};this.levels=[];}
}
