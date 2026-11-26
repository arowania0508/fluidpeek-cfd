import {validatePressureComponentRhs} from './CompositePressureComponents.js';

export class CompositeGpuPressureComponents {
  constructor(device,topology){this.device=device;this.topology=topology;this.buffers=[];}
  async initialize(){
    const data=this.topology.pressureComponents;
    if(!data.closed.length)return this;
    const response=await fetch(new URL('../shaders/compositePressureComponents.wgsl',import.meta.url));
    if(!response.ok)throw new Error('Cannot load pressure component compatibility shader');
    const module=this.device.createShaderModule({code:await response.text(),label:'closed pressure component RHS audit'});
    const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');
    if(errors.length)throw new Error(errors.map(e=>e.message).join('\n'));
    this.pipeline=await this.device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
    this.normalizePipeline=await this.device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'normalizePressure'}});
    try{
      await globalThis.FluidPeekGpuResources.allocationScope(this.device,device=>{
        const store=(name,values)=>{
          if(values.byteLength>device.limits.maxStorageBufferBindingSize||values.byteLength>device.limits.maxBufferSize)
            throw new Error('Pressure component audit exceeds GPU buffer capacity');
          const b=device.createBuffer({label:name,size:Math.max(4,values.byteLength),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
          this.buffers.push(b);device.queue.writeBuffer(b,0,values);return b;
        };
        this.offsets=store('closed pressure component offsets',data.offsets);
        this.indices=store('closed pressure component cell indices',data.indices);
        this.results=device.createBuffer({size:data.closed.length*16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,label:'closed pressure component RHS sums'});
        this.read=device.createBuffer({size:this.results.size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST,label:'closed pressure component scalar readback'});
        this.buffers.push(this.results,this.read);
      });
    }catch(error){this.dispose();throw error;}
    return this;
  }
  async check(encoder,rhs,options){
    const n=this.topology.pressureComponents.closed.length;
    if(!n)return;
    const pass=encoder.beginComputePass({label:'physical RHS compatibility before pressure gauge elimination'});
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0,this.device.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:
      [this.offsets,this.indices,rhs,this.results].map((buffer,binding)=>({binding,resource:{buffer}}))}));
    const x=Math.min(n,this.device.limits.maxComputeWorkgroupsPerDimension);
    pass.dispatchWorkgroups(x,Math.ceil(n/x));pass.end();
    encoder.copyBufferToBuffer(this.results,0,this.read,0,this.results.size);
    this.device.queue.submit([encoder.finish()]);
    await this.read.mapAsync(GPUMapMode.READ);
    const values=new Float32Array(this.read.getMappedRange().slice(0));this.read.unmap();
    validatePressureComponentRhs(this.topology,values,options);
    this.lastAudit={components:n,compatible:true,maximumAbsoluteRhsSum:values.reduce((m,v,i)=>i%4===0?Math.max(m,Math.abs(v)):m,0)};
  }
  normalizePressure(encoder,pressure,params){
    const n=this.topology.pressureComponents.closed.length;if(!n)return;
    const pass=encoder.beginComputePass({label:'component pressure reference; preserve initial pressure gradients'});
    pass.setPipeline(this.normalizePipeline);
    pass.setBindGroup(0,this.device.createBindGroup({layout:this.normalizePipeline.getBindGroupLayout(0),entries:
      [[0,this.offsets],[1,this.indices],[4,pressure],[5,params]].map(([binding,buffer])=>({binding,resource:{buffer}}))}));
    const x=Math.min(n,this.device.limits.maxComputeWorkgroupsPerDimension);pass.dispatchWorkgroups(x,Math.ceil(n/x));pass.end();
  }
  gpuBytes(){return this.buffers.reduce((s,b)=>s+b.size,0);}
  dispose(){for(const b of this.buffers)b.destroy();this.buffers=[];}
}
