import {cutCellViscosityMemoryShader} from './StaticCutCellMemoryLayout.js';
function storage(device,label,size){
  size=Math.max(16,size);if(size>device.limits.maxStorageBufferBindingSize||size>device.limits.maxBufferSize)throw new Error(label+' exceeds GPU limit');
  return device.createBuffer({label,size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
}
export class StaticCutCellBulkViscosity {
  constructor(boundary,{boundaryTraction=null,velocityGradientBuffer=null}={}){
    if(!boundary?.buffers.params||boundary.bulkViscosity)throw new Error('Bulk viscosity requires an initialized, unused experimental wall operator');
    this.boundary=boundary;this.projector=boundary.projector;this.device=boundary.device;this.boundaryTraction=boundaryTraction;this.buffers={};this.pipelines={};
    this.zeroExterior=boundaryTraction===null;
    if(!this.zeroExterior&&typeof boundaryTraction!=='function')throw new Error('Exterior boundary traction must be a function');
    this.sharedGradient=velocityGradientBuffer;
  }
  async initialize(){
    const d=this.device,b=this.buffers,p=this.projector.buffers,t=this.projector.topology;
    const response=await fetch(new URL('../shaders/staticCutCellViscosity.wgsl',import.meta.url));if(!response.ok)throw new Error('Cannot load static Cut-cell viscosity kernel');
    const module=d.createShaderModule({code:cutCellViscosityMemoryShader(await response.text(),this.zeroExterior)});
    const info=await module.getCompilationInfo(),errors=info.messages.filter(m=>m.type==='error');
    if(errors.length)throw new Error(errors.map(m=>`Cut-cell viscosity ${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
    for(const entryPoint of ['gradient','flux'])this.pipelines[entryPoint]=await d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint}});
    if(this.sharedGradient&&this.sharedGradient.size<t.cellCount*48)throw new Error('Shared velocity gradient scratch is too small');
    await globalThis.FluidPeekGpuResources.allocationScope(d,d=>{
    b.gradient=this.sharedGradient||storage(d,'cut-cell Newtonian velocity gradient',t.cellCount*48);b.exterior=storage(d,'cut-cell exterior viscous traction',this.zeroExterior?16:t.edgeCount*16);
    b.faces=storage(d,'cut-cell paired viscous face forces',t.edgeCount*16);
    b.zeroEddyViscosity=storage(d,'cut-cell laminar zero eddy viscosity',t.cellCount*4);
    });
    const external=new Float32Array(this.zeroExterior?4:t.edgeCount*4);
    if(!this.zeroExterior)for(const c of t.cells)for(let e=t.edgeOffsets[c.globalIndex];e<t.edgeOffsets[c.globalIndex+1];e++){
      const edge=t.edges[e];if(edge.neighbor!==0xffffffff||((edge.meta>>3)&3)!==1)continue;
      const normal=[0,0,0];normal[edge.meta&3]=edge.meta&4?1:-1;
      const traction=this.boundaryTraction({cell:c,edge,normal,point:[...t.cutCell.facePositions.subarray(e*4,e*4+3)].map((v,a)=>v+t.cutCell.positionOrigin[a])});
      if(traction.length!==3||!traction.every(Number.isFinite))throw new Error('Invalid exterior viscous traction');
      external.set(traction.map(v=>v*edge.fluxArea),e*4);
    }
    d.queue.writeBuffer(b.exterior,0,external);
    const bind=(pipeline,entries)=>d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:entries.map(([binding,buffer])=>({binding,resource:{buffer}}))});
    this.bind=bind;
    this.groups={gradient:bind(this.pipelines.gradient,[[0,this.boundary.buffers.params],[1,p.cells],[2,p.edges],[4,b.gradient],[5,p.velocity],[8,p.pressureGradientWeights],[9,b.zeroEddyViscosity]]),
      flux:bind(this.pipelines.flux,[[0,this.boundary.buffers.params],[1,p.cells],[2,p.edges],[3,p.pressurePositions],[4,b.gradient],[5,p.velocity],[6,this.boundary.buffers.bulkForce],[7,b.exterior],[10,b.faces]])};
    this.boundary.bulkViscosity=this;return this;
  }
  setEddyViscosity(buffer=this.buffers.zeroEddyViscosity){
    const p=this.projector.buffers;
    if(buffer.size<this.projector.topology.cellCount*4)throw new Error('Cut-cell eddy viscosity buffer is too small');
    this.groups.gradient=this.bind(this.pipelines.gradient,[[0,this.boundary.buffers.params],[1,p.cells],[2,p.edges],[4,this.buffers.gradient],[5,p.velocity],[8,p.pressureGradientWeights],[9,buffer]]);
    this.turbulent=buffer!==this.buffers.zeroEddyViscosity;
  }
  encodeEvaluate(encoder){
    for(const name of ['gradient','flux']){const pass=encoder.beginComputePass();pass.setPipeline(this.pipelines[name]);pass.setBindGroup(0,this.groups[name]);pass.dispatchWorkgroups(Math.ceil(this.projector.topology.cellCount/256));pass.end();}
  }
  gpuBytes(){return Object.values(this.buffers).reduce((s,b)=>s+(b===this.sharedGradient?0:b.size),0);}
  dispose(){if(this.boundary.bulkViscosity===this){this.boundary.bulkViscosity=null;this.device.queue.writeBuffer(this.boundary.buffers.bulkForce,0,new Float32Array(this.projector.topology.cellCount*4));}for(const b of Object.values(this.buffers))if(b!==this.sharedGradient)b.destroy();this.buffers={};}
}
