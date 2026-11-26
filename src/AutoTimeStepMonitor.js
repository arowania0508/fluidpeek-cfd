// Read-only scalar rate reduction. Reuses the EXACT sampler/viscosity helpers
// from diffuse.wgsl; never modifies a velocity/turbulence/pressure field.
const cache = new WeakMap();
export function buildAutoDtShader(source){
  const end=source.indexOf('@compute');
  if(end<0||!source.includes('fn effective_viscosity('))throw new Error('Unsupported diffusion source for AUTO dt.');
  return source.slice(0,end)+`
@group(0) @binding(6) var<storage, read_write> rates: array<atomic<u32>>;
fn storeRate(slot:u32,value:f32){
  if(!(value>=0.0 && value<3.4e38)){atomicStore(&rates[4],1u);return;}
  atomicMax(&rates[slot],bitcast<u32>(value));
}
@compute @workgroup_size(8,4,4)
fn autoDtBounds(@builtin(global_invocation_id) gid:vec3<u32>){
  if(any(gid>=params.grid.xyz)){return;}
  let id=idx(gid.x,gid.y,gid.z);
  if(solidMask[id]<0.5){return;}
  let h=max(params.numbers.y,1e-6);
  let p=vec3<i32>(gid);
  let velocity=abs(srcVelocity[id].xyz);
  // Include fluid halo values: they can enter the next advection/gradient.
  storeRate(6,max(velocity.x,max(velocity.y,velocity.z)));
  if(fixedHalo(gid)){return;}
  storeRate(0,(velocity.x+velocity.y+velocity.z)/h);
  var selfWeights=vec3<f32>(0.0);
  for(var a=0u;a<3u;a++){
    for(var s=0u;s<2u;s++){
      var raw=p;raw[a]+=select(-1,1,s==1u);
      let reflected=diffusionCell(raw);
      let cell=clampCell(reflected.x,reflected.y,reflected.z);
      if(idx(cell.x,cell.y,cell.z)==id){selfWeights+=diffusionParity(reflected.w);}
    }
  }
  let selfWeight=min(selfWeights.x,min(selfWeights.y,selfWeights.z));
  let geometric=max(0.0,6.0-selfWeight)/(h*h);
  let nu=effective_viscosity(p);
  storeRate(1,geometric);storeRate(2,nu*geometric);storeRate(3,nu);
  atomicAdd(&rates[5],1u);
}
`;
}
export class AutoTimeStepMonitor{
  constructor(solver){this.solver=solver;this.device=solver.device;this.buffers={};}
  async initialize(){
    if(this.pipeline)return;
    const device=this.device,url=new URL('diffuse.wgsl',this.solver.shaderBaseUrl).href;
    let pipelines=cache.get(device);if(!pipelines){pipelines=new Map();cache.set(device,pipelines);}
    if(!pipelines.has(url))pipelines.set(url,(async()=>{
      const response=await fetch(url,{cache:'no-store'});if(!response.ok)throw new Error('Cannot load AUTO dt sampler.');
      const module=device.createShaderModule({label:'AUTO dt local rates',code:buildAutoDtShader(await response.text())});
      const info=await module.getCompilationInfo?.();if(info?.messages.some(m=>m.type==='error'))throw new Error('AUTO dt shader compilation failed.');
      return device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'autoDtBounds'}});
    })().catch(error=>{pipelines.delete(url);throw error;}));
    this.pipeline=await pipelines.get(url);
    try{
      this.buffers.rates=device.createBuffer({label:'AUTO dt rates',size:32,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
      this.buffers.read=device.createBuffer({label:'AUTO dt rates readback',size:32,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    }catch(error){this.dispose();throw error;}
  }
  async measure(){
    await this.initialize();const s=this.solver,d=this.device,b=this.buffers,p=s.buffers;
    const group=d.createBindGroup({layout:this.pipeline.getBindGroupLayout(0),entries:[[0,p.params],[1,p.velocityA],[3,p.mask],[4,p.turbulenceParams],[5,p.turbulenceA],[6,b.rates]].map(([binding,buffer])=>({binding,resource:{buffer}}))});
    const encoder=d.createCommandEncoder({label:'AUTO dt read-only local rates'});encoder.clearBuffer(b.rates);
    const pass=encoder.beginComputePass();pass.setPipeline(this.pipeline);pass.setBindGroup(0,group);
    pass.dispatchWorkgroups(Math.ceil(s.grid.x/8),Math.ceil(s.grid.y/4),Math.ceil(s.grid.z/4));pass.end();
    encoder.copyBufferToBuffer(b.rates,0,b.read,0,32);d.queue.submit([encoder.finish()]);
    await b.read.mapAsync(GPUMapMode.READ);
    let copied;try{copied=b.read.getMappedRange().slice(0);}finally{b.read.unmap();}
    const u=new Uint32Array(copied),f=new Float32Array(copied);if(u[4])throw new Error('Nonfinite local AUTO dt rate.');
    return {source:'gpu-step-start',advectionRate:f[0],geometryRate:f[1],diffusionRate:f[2],actualViscosity:f[3],maxVelocityComponent:f[6],envelopeCertified:true,fluidCells:u[5],scalarReadbackBytes:32};
  }
  dispose(){for(const b of Object.values(this.buffers))b.destroy();this.buffers={};this.pipeline=null;}
}
