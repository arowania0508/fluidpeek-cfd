import {buildCompositeMultigridHierarchy,MultigridMemoryError} from './CompositeMultigridHierarchy.js';

export async function withMultigridAllocationScope(device, allocate) {
  // Pop immediately after synchronous allocation, before another render task runs.
  device.pushErrorScope('out-of-memory'); device.pushErrorScope('validation');
  let result, failure;
  try { result = allocate(); } catch (error) { failure = error; }
  const [validation, memory] = await Promise.allSettled([device.popErrorScope(), device.popErrorScope()]);
  if (validation.status === 'rejected') throw validation.reason;
  if (memory.status === 'rejected') throw memory.reason;
  if (memory.value) throw new MultigridMemoryError('WebGPU multigrid allocation failed: ' + (memory.value.message || 'out of memory'));
  if (failure) throw failure;
  if (validation.value) throw new Error('WebGPU multigrid validation failed: ' + validation.value.message);
  return result;
}

// Fixed symmetric preconditioner for the constrained composite pressure operator.
export class CompositeGpuMultigrid{
  constructor(projector,options={}){
    this.projector=projector;this.device=projector.device;this.options=options;this.buffers=[];this.levels=[];this.groups=new Map();this.pipelines={};
  }
  storage(label,dataOrBytes){
    const size=Math.max(4,typeof dataOrBytes==='number'?dataOrBytes:dataOrBytes.byteLength),d=this.device;
    if(size>d.limits.maxStorageBufferBindingSize||size>d.limits.maxBufferSize)throw new MultigridMemoryError('Multigrid '+label+' exceeds GPU buffer capacity');
    const buffer=d.createBuffer({label:'multigrid '+label,size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
    this.buffers.push(buffer);if(typeof dataOrBytes!=='number')d.queue.writeBuffer(buffer,0,dataOrBytes);return buffer;
  }
  async initialize(){
    const start=performance.now();
    try{
      this.hierarchy=buildCompositeMultigridHierarchy(this.projector.topology,this.options);
      const estimatedBytes=this.hierarchy.coarseInverse.byteLength+(this.hierarchy.coarseInverseOffsets?.byteLength||0)+(this.hierarchy.coarseInverseIndices?.byteLength||0)+this.hierarchy.levels.reduce((s,l,i)=>s+32+l.count*(i?32:28)+l.neighbors.length*8+
        (l.transfer?l.transfer.parents.byteLength+l.transfer.childOffsets.byteLength+l.transfer.childIndices.byteLength:0),0);
      const maximum=this.options.maximumGpuBytes??0;
      if(!(Number.isFinite(maximum)&&maximum>=0))throw new Error('Invalid multigrid GPU memory budget');
      if(maximum>0&&estimatedBytes>maximum)throw new MultigridMemoryError('Multigrid exceeds its explicit additional GPU memory budget before allocation');
      const response=await fetch(new URL('../shaders/compositeMultigrid.wgsl',import.meta.url));if(!response.ok)throw new Error('Cannot load multigrid shader');
      const module=this.device.createShaderModule({label:'experimental composite multigrid',code:await response.text()});
      const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');if(errors.length)throw new Error(errors.map(m=>m.message).join('\n'));
      for(const entryPoint of ['reset','jacobiSweep','residual','restrictResidual','prolong','solveCoarse','copy'])
        this.pipelines[entryPoint]=await this.device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint}});
      await withMultigridAllocationScope(this.device, () => {
      for(const [index,l] of this.hierarchy.levels.entries()){
        const bytes=new ArrayBuffer(l.count*16),u=new Uint32Array(bytes),f=new Float32Array(bytes);
        for(let i=0;i<l.count;i++){u[i*4]=l.offsets[i];u[i*4+1]=l.offsets[i+1]-l.offsets[i];f[i*4+2]=1/l.diagonal[i];f[i*4+3]=l.anchors[i];}
        const edgeBytes=new ArrayBuffer(l.neighbors.length*8),eu=new Uint32Array(edgeBytes),ef=new Float32Array(edgeBytes);
        for(let i=0;i<l.neighbors.length;i++){eu[i*2]=l.neighbors[i];ef[i*2+1]=l.weights[i];}
        const params=this.device.createBuffer({size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});this.buffers.push(params);
        const values=new ArrayBuffer(32);new Uint32Array(values).set([l.count,this.hierarchy.levels[index+1]?.count||0,
          Number(index===this.hierarchy.levels.length-1&&!!this.hierarchy.coarseInverseOffsets),0]);new Float32Array(values)[4]=l.omega;
        this.device.queue.writeBuffer(params,0,values);
        const level={count:l.count,params,nodes:this.storage('nodes',bytes),edges:this.storage('edges',edgeBytes),
          rhs:index?this.storage('rhs',l.count*4):this.projector.buffers.residual,x:this.storage('iterate',l.count*4),
          scratch:this.storage('scratch',l.count*4),residual:this.storage('residual',l.count*4)};
        if(l.transfer){level.offsets=this.storage('child offsets',l.transfer.childOffsets);level.children=this.storage('children',l.transfer.childIndices);level.parents=this.storage('parents',l.transfer.parents);}
        this.levels.push(level);
      }
      this.coarseInverse=this.storage('SPD coarse inverse',this.hierarchy.coarseInverse);
      this.coarseRows=this.hierarchy.coarseInverseOffsets?this.storage('coarse inverse row offsets',this.hierarchy.coarseInverseOffsets):this.coarseInverse;
      this.coarseIndices=this.hierarchy.coarseInverseIndices?this.storage('coarse inverse columns',this.hierarchy.coarseInverseIndices):this.coarseInverse;
      });
      this.initializationMilliseconds=performance.now()-start;
      if(maximum>0&&this.gpuBytes()>maximum)throw new MultigridMemoryError('Multigrid exceeds its explicit additional GPU memory budget');
      return this;
    }catch(e){this.dispose();throw e;}
  }
  group(name,index,bindings){
    const key=name+':'+index+':'+bindings.map(([binding,buffer])=>binding+'='+this.bufferId(buffer)).join(',');
    if(!this.groups.has(key))this.groups.set(key,this.device.createBindGroup({layout:this.pipelines[name].getBindGroupLayout(0),entries:bindings.map(([binding,buffer])=>({binding,resource:{buffer}}))}));
    return this.groups.get(key);
  }
  bufferId(buffer){this.ids??=new WeakMap();if(!this.ids.has(buffer))this.ids.set(buffer,this.nextId=(this.nextId||0)+1);return this.ids.get(buffer);}
  dispatch(encoder,name,index,bindings,count=this.levels[index].count){
    const nested=typeof encoder.beginComputePass==='function',pass=nested?encoder.beginComputePass({label:'experimental multigrid '+name}):encoder;
    pass.setPipeline(this.pipelines[name]);pass.setBindGroup(0,this.group(name,index,bindings));pass.dispatchWorkgroups(Math.max(1,Math.ceil(count/256)));if(nested)pass.end();
  }
  encode(encoder,rhs=this.projector.buffers.residual,output=this.projector.buffers.z){
    const state=this.projector.buffers.state;
    const cycle=index=>{
      const l=this.levels[index],b=index?l.rhs:rhs;
      if(index===this.levels.length-1){this.dispatch(encoder,'solveCoarse',index,[[0,l.params],[3,b],[5,l.x],[6,state],[11,this.coarseInverse],[12,this.coarseRows],[13,this.coarseIndices]]);return;}
      let input=l.x,scratch=l.scratch;
      this.dispatch(encoder,'reset',index,[[0,l.params],[5,input],[6,state]]);
      const smooth=()=>{this.dispatch(encoder,'jacobiSweep',index,[[0,l.params],[1,l.nodes],[2,l.edges],[3,b],[4,input],[5,scratch],[6,state]]);[input,scratch]=[scratch,input];};
      for(let s=0;s<this.hierarchy.smoothingSteps;s++)smooth();
      this.dispatch(encoder,'residual',index,[[0,l.params],[1,l.nodes],[2,l.edges],[3,b],[4,input],[5,l.residual],[6,state]]);
      this.dispatch(encoder,'restrictResidual',index,[[0,l.params],[4,l.residual],[5,this.levels[index+1].rhs],[6,state],[7,l.offsets],[8,l.children]],this.levels[index+1].count);
      cycle(index+1);
      this.dispatch(encoder,'prolong',index,[[0,l.params],[4,input],[5,scratch],[6,state],[9,l.parents],[10,this.levels[index+1].x]]);[input,scratch]=[scratch,input];
      for(let s=0;s<this.hierarchy.smoothingSteps;s++)smooth();
      if(input!==l.x)this.dispatch(encoder,'copy',index,[[0,l.params],[4,input],[5,l.x],[6,state]]);
    };
    cycle(0);this.dispatch(encoder,'copy',0,[[0,this.levels[0].params],[4,this.levels[0].x],[5,output],[6,state]]);
  }
  encodeDirection(encoder){this.dispatch(encoder,'copy',0,[[0,this.levels[0].params],[4,this.projector.buffers.z],[5,this.projector.buffers.direction],[6,this.projector.buffers.state]]);}
  gpuBytes(){return this.buffers.reduce((s,b)=>s+b.size,0);}
  diagnostics(){return{...this.hierarchy?.diagnostics,additionalGpuBytes:this.gpuBytes(),initializationMilliseconds:this.initializationMilliseconds,fullFieldReadbacks:0};}
  dispose(){for(const b of this.buffers)b.destroy();this.buffers=[];this.groups.clear();this.levels=[];}
}
