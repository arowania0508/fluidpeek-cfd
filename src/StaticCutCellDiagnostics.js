import { flowToVector } from './config.js';
function storage(d,label,size){return d.createBuffer({label,size:Math.max(48,size),usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});}
export class StaticCutCellDiagnostics{
  constructor(stepper){this.stepper=stepper;this.p=stepper.projector;this.d=this.p.device;this.buffers=[];this.pipelines={};}
  async initialize(){
    const d=this.d,t=this.p.topology,w=this.stepper.boundary;
    const r=await fetch(new URL('../shaders/staticCutCellDiagnostics.wgsl', import.meta.url));if(!r.ok)throw new Error('Cannot load diagnostic-only SST stage audit');
    const module=d.createShaderModule({code:await r.text()}),errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');
    if(errors.length)throw new Error(errors.map(m=>`${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
    for(const entryPoint of ['cellsAudit','reduce','surface'])this.pipelines[entryPoint]=await d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint}});
    this.cellGroups=Math.ceil(t.cellCount/256);this.wallGroups=Math.max(1,Math.ceil(w.geometry.walls.length/256));
    this.params=d.createBuffer({size:64,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});this.buffers.push(this.params);
    const values=new ArrayBuffer(64);new Uint32Array(values).set([t.cellCount,t.edgeCount,w.geometry.walls.length,0]);
    new Float32Array(values).set([this.p.baseSolver.options.inletSpeed,this.p.baseSolver.options.dt,w.options.density,0],4);const flow=flowToVector(this.p.baseSolver.options.flow,1);const length=Math.hypot(...flow);
    new Float32Array(values).set(flow.map(v=>v/length),8);
    d.queue.writeBuffer(this.params,0,values);
    this.audit=storage(d,'diagnostic SST every-step scalar audit',256+this.cellGroups*48);this.surface=storage(d,'diagnostic SST Cp partials',this.wallGroups*48);
    this.read=d.createBuffer({size:128,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});this.buffers.push(this.audit,this.surface,this.read);
    const bind=(pipeline,entries)=>d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:entries.map(([binding,resource])=>({binding,resource:resource.buffer?resource:{buffer:resource}}))});
    const p=this.p.buffers,s=this.stepper.sst.buffers;
    d.pushErrorScope('validation');
    this.cellsGroup=bind(this.pipelines.cellsAudit,[[0,this.params],[1,p.cells],[2,p.edges],[3,p.faceFlux],[4,p.velocity],[5,s.state],[6,p.pressure],[7,s.eddyViscosity],[8,this.audit]]);
    this.surfaceGroup=bind(this.pipelines.surface,[[0,this.params],[10,this.surface],[11,w.buffers.walls],[12,w.buffers.result]]);
    this.reductions=[];
    const reduction=(buffer,count,offset)=>{
      let input=buffer;
      while(count>1){
        const params=d.createBuffer({size:64,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),next=Math.ceil(count/256),output=storage(d,'diagnostic SST reduction',next*48);
        const values=new Uint32Array(16);values[3]=count;d.queue.writeBuffer(params,0,values);this.buffers.push(params,output);
        this.reductions.push({group:bind(this.pipelines.reduce,[[0,params],[9,{buffer:input,offset,size:count*48}],[10,output]]),count:next});
        input=output;count=next;offset=0;
      }
      return {buffer:input,offset};
    };
    this.total=reduction(this.audit,this.cellGroups,256);this.cp=reduction(this.surface,this.wallGroups,0);
    const error=await d.popErrorScope();if(error)throw new Error('SST diagnostic binding validation: '+error.message);return this;
  }
  dispatch(e,pipeline,group,count){const pass=e.beginComputePass();pass.setPipeline(this.pipelines[pipeline]);pass.setBindGroup(0,group);pass.dispatchWorkgroups(count);pass.end();}
  async measure(){
    const d=this.d,initial=new Uint32Array(16);initial[4]=initial[6]=0x7f800000;d.queue.writeBuffer(this.audit,0,initial);
    const e=d.createCommandEncoder();this.dispatch(e,'cellsAudit',this.cellsGroup,this.cellGroups);this.dispatch(e,'surface',this.surfaceGroup,this.wallGroups);
    for(const r of this.reductions)this.dispatch(e,'reduce',r.group,r.count);
    e.copyBufferToBuffer(this.audit,0,this.read,0,64);e.copyBufferToBuffer(this.total.buffer,this.total.offset,this.read,64,48);e.copyBufferToBuffer(this.cp.buffer,this.cp.offset,this.read,112,16);d.queue.submit([e.finish()]);
    await this.read.mapAsync(GPUMapMode.READ);const copy=this.read.getMappedRange().slice(0);this.read.unmap();const u=new Uint32Array(copy),f=new Float32Array(copy);
    const result={flags:u[0],divergence:f[1],pairMismatch:f[2],wallFlux:f[3],minimumK:f[4],maximumK:f[5],minimumOmega:f[6],maximumOmega:f[7],maximumNuT:f[8],maximumSpeed:f[9],maximumAbsPressure:f[10],cellCourant:f[11],
      inletFlow:f[16],outletFlow:f[17],boundaryNetFlow:f[18],sumAbsoluteCellNetFlux:f[19],momentum:[...f.slice(20,23)],fluidVolume:f[23],
      integratedK:f[24],integratedOmega:f[25],cp:{front:{mean:f[28]/f[29],area:f[29]},back:{mean:f[30]/f[31],area:f[31]}}};
    result.relativeBoundaryImbalance=Math.abs(result.outletFlow-result.inletFlow)/Math.max(result.inletFlow,result.outletFlow,1e-30);
    const speed=this.p.baseSolver.options.inletSpeed;
    result.failed=!!result.flags||result.divergence>1e-5||result.pairMismatch>1e-12||result.wallFlux>1e-12||result.relativeBoundaryImbalance>1e-5||
      !(result.minimumK>=0&&result.minimumOmega>0)||result.maximumK>10*speed*speed||result.maximumOmega>1e12||result.maximumSpeed>20*speed||
      !Object.values(result.cp).every(q=>Number.isFinite(q.mean)&&q.area>0);
    return result;
  }
  dispose(){for(const b of this.buffers)b.destroy();this.buffers=[];}
}
