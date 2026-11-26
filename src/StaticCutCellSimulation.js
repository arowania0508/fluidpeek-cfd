import {WebGPUFluidSolver} from './WebGPUFluidSolver.js';
import {StaticCutCellGeometry} from './StaticCutCellGeometry.js';
import {buildStaticCutCellTopology} from './StaticCutCellTopology.js';
import {CompositeGpuPressureSolver} from './CompositeGpuPressureSolver.js';
import {StaticCutCellWallBoundary} from './StaticCutCellWallBoundary.js';
import {StaticCutCellSstStepper} from './StaticCutCellSstStepper.js';
import {StaticCutCellDiagnostics} from './StaticCutCellDiagnostics.js';
import {resampleCutCellBlocks} from './StaticCutCellResult.js';
import {flowToVector} from './config.js';
import {enforceCompositeGpuBudget} from './CompositePressurePolicy.js';

const axes=['x','y','z'];
function checkSignal(signal){if(signal?.aborted)throw new DOMException('Cut-cell analysis cancelled.','AbortError');}
export function validateStaticCutCellOptions(o){
  if(!['sst-rans','sst-urans'].includes(o.turbulenceModel))throw new Error('Static Cut-cell currently requires SST RANS or SST URANS; LES is not supported.');
  if(o.computeMode==='distributed')throw new Error('Static Cut-cell currently requires local WebGPU, not Community CFD.');
  if(o.groundEnabled)throw new Error('Static Cut-cell ground boundaries are not implemented. Disable the ground for this experimental method.');
  if(o.bodyVelocity?.some(v=>Math.abs(v)>1e-12))throw new Error('Moving Cut-cell objects are not implemented; use a stationary object.');
  if(!/^[+-][xyz]$/i.test(String(o.flow)))throw new Error('Static Cut-cell currently supports axial X/Y/Z wind directions only.');
  if(!(o.inletSpeed>0&&o.viscosity>0&&o.density>0))throw new Error('Cut-cell speed, viscosity and density must be positive.');
}
async function read(device,buffer){
  const b=await globalThis.FluidPeekGpuResources.allocationScope(device,d=>d.createBuffer({label:'cut-cell result readback',size:buffer.size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})),e=device.createCommandEncoder();
  try{e.copyBufferToBuffer(buffer,0,b,0,buffer.size);device.queue.submit([e.finish()]);await b.mapAsync(GPUMapMode.READ);return new Float32Array(b.getMappedRange().slice(0));}finally{b.destroy();}
}
function coefficients(force,area){
  const q={...force,referenceArea:area};
  for(const [key,value] of [['pressureCl',force.pressureForce],['viscousCl',force.viscousForce]])q[key]=value.reduce((s,v,a)=>s+v*force.liftDirection[a],0)/(.5*force.density*force.speed**2*area);
  return q;
}

export async function runStaticCutCellSimulation({plan,geometryObject,baseSolver,solverOptions={},totalSteps=500,
  couplingIntervalSteps=20,onProgress=null,onStepStart=null,signal=null,maximumGpuBytes=0}={}){
  const initial={...baseSolver?.options,...solverOptions};validateStaticCutCellOptions(initial);checkSignal(signal);
  if(!baseSolver?.device||!plan?.base)throw new Error('Cut-cell requires an initialized local WebGPU base grid.');
  // A one-level grid is the same leaf graph with no refinement patches.
  plan={...plan,adaptive:true,patches:plan.patches||[]};
  const geometry=StaticCutCellGeometry.fromObject(geometryObject),speed=initial.inletSpeed;
  geometryObject.traverse(node=>{
    if(!node.isMesh)return;const p=node.geometry?.getAttribute('position'),m=node.matrixWorld?.elements;
    for(let i=0;i<(p?.count||0);i++){
      const v=[p.getX(i),p.getY(i),p.getZ(i)],q=m?axes.map((_,a)=>m[a]*v[0]+m[4+a]*v[1]+m[8+a]*v[2]+m[12+a]):v;
      if(axes.some((a,j)=>q[j]<=baseSolver.domain.origin[a]+geometry.tolerance||q[j]>=baseSolver.domain.origin[a]+baseSolver.domain.size[a]-geometry.tolerance))
        throw new Error('Static Cut-cell requires the complete closed object strictly inside the analysis domain.');
    }
  });
  const dt=Math.min(Number(initial.dt)||Infinity,.2*(plan.finestDx||plan.base.dx)/speed);
  const options={...initial,dt,minDt:dt,maxDt:dt,autoTimeStep:false,bodyVelocity:[0,0,0],
    compositeConservativeVelocity:true,compositeNonOrthogonalCorrection:true,compositeNonOrthogonalPasses:32,
    compositeAdaptiveNonOrthogonal:true,compositeInexactNonOrthogonal:false,compositePressureIterations:1024,
    compositePressureRelativeTolerance:1e-7,compositePressureTolerance:1e-10,compositePcgChunkSize:32,
    compositePcgFusion:true,compositeAffineFaceVelocity:false,massConservationEnabled:false};
  const oldOptions={...baseSolver.options},runtimeCache={solvers:new Map()},owned=[],sources=[{id:'adaptive-base',solver:baseSolver}];
  let projector,boundary,stepper,audit;
  const history=[],steps=Math.max(1,Math.floor(totalSteps)),interval=Math.max(1,Math.floor(couplingIntervalSteps));
  const progress=(phase,done,extra={})=>{checkSignal(signal);onProgress?.({phase,stage:phase,completedGlobalSteps:done,targetSteps:steps,...extra});};
  try{
    baseSolver.setOptions(options);
    for(const patch of plan.patches||[]){
      checkSignal(signal);
      const solver=new WebGPUFluidSolver({grid:patch.storageGrid||patch.grid,domain:patch.storageDomain||patch.domain,options,gpuContext:baseSolver.getGpuContext()});
      owned.push(solver);await solver.initialize();runtimeCache.solvers.set(patch.id,{solver});sources.push({id:patch.id,solver,patch});
    }
    for(const [index,source] of sources.entries()){
      const s=source.solver,g=s.grid,n=g.x*g.y*g.z,mask=new Float32Array(n),sdf=new Float32Array(n);
      for(let k=0;k<g.z;k++){
        checkSignal(signal);
        for(let j=0;j<g.y;j++)for(let i=0;i<g.x;i++){
          const id=i+g.x*(j+g.y*k),min=[i,j,k].map((v,a)=>s.domain.origin[axes[a]]+v*s.domain.cellSize),cut=geometry.cell(min,s.domain.cellSize);
          mask[id]=Number(cut.volume>0);
          sdf[id]=Math.max(...geometry.planes.map(p=>p.normal.reduce((sum,v,a)=>sum+v*(min[a]+s.domain.cellSize/2),0)-p.distance));
        }
        if(k%8===0)await new Promise(resolve=>setTimeout(resolve,0));
      }
      s.setMask(mask);s.setSignedDistance(sdf);
      progress('mesh',0,{level:source.patch?.level||0,completedBlocks:index+1,totalBlocks:sources.length,patch:source.patch});
    }
    const topology=buildStaticCutCellTopology({plan,runtimeCache,baseSolver,geometry});checkSignal(signal);
    projector=new CompositeGpuPressureSolver({plan,runtimeCache,baseSolver,options,experimentalCutCellTopology:topology});await projector.initialize();
    const liftDirection=axes.includes(initial.liftAxis)?axes.map(a=>Number(a===initial.liftAxis)):undefined;
    boundary=new StaticCutCellWallBoundary(projector,{wallModel:initial.wallModel||'equilibrium',liftDirection});await boundary.initialize();
    const length=Math.max(initial.turbulenceLengthScale||initial.characteristicLength*.07||plan.base.dx,1e-12);
    const k=initial.cutCellInflowK??1.5*((initial.turbulenceIntensity??.05)*speed)**2;
    const omega=initial.cutCellInflowOmega??Math.max(Math.sqrt(k)/(.09**.25*length),1e-6);
    stepper=new StaticCutCellSstStepper(projector,boundary,{inflowK:k,inflowOmega:omega});
    let requestedGpuBytes;
    await stepper.initialize(flowToVector(options.flow,speed),undefined,{beforeBootstrap:async()=>{
      audit=new StaticCutCellDiagnostics(stepper);await audit.initialize();
      requestedGpuBytes=enforceCompositeGpuBudget(projector,maximumGpuBytes||options.compositeMaximumGpuBytes||0,
        boundary.gpuBytes()+stepper.gpuBytes()+audit.buffers.reduce((s,b)=>s+b.size,0));
    }});checkSignal(signal);
    const flow=flowToVector(options.flow,1),projectedArea=topology.cells.reduce((s,c)=>s+c.cutCell.walls.reduce((v,w)=>v+Math.max(0,w.normalArea.reduce((p,n,a)=>p+n*flow[a],0)),0),0);
    const area=initial.referenceAreaMode==='manual'&&initial.referenceArea>0?initial.referenceArea:projectedArea;
    if(!(area>0))throw new Error('Cut-cell has no physical projected reference area.');
    let lastAudit,lastForce;
    onStepStart?.();
    for(let step=1;step<=steps;step++){
      checkSignal(signal);const execution=await stepper.advance();
      if(step%interval===0||step===steps||step===1){
        lastForce=await boundary.readForces({referenceArea:area});
        lastAudit=await audit.measure();if(lastAudit.failed)throw new Error('Cut-cell finite/positivity/flux gate failed: '+JSON.stringify(lastAudit));
        const sample={step:baseSolver.stepCount,time:baseSolver.timeSeconds,...coefficients({...lastForce,density:initial.density,speed},area),audit:lastAudit,
          pressureRelativeResidual:execution.pressure.nonOrthogonalRelativeResidual};history.push(sample);
        progress('solve',step,{divergenceL2:lastAudit.divergence,pressureSolve:execution.pressure,coefficientAverages:sample,stepMilliseconds:execution.milliseconds});
      }
      if(step%4===0)await new Promise(resolve=>setTimeout(resolve,0));
    }
    checkSignal(signal);progress('finalize',steps);
    const u=await read(projector.device,projector.buffers.velocity),p=await read(projector.device,projector.buffers.pressure),pg=await read(projector.device,projector.buffers.pressureGradient);
    const vg=await read(projector.device,stepper.bulk.buffers.gradient),pressure=new Float32Array(topology.cellCount);
    for(let i=0;i<pressure.length;i++)pressure[i]=p[i]+p[pressure.length+i];
    const leaf={version:1,geometryRevision:geometry.revision,origin:axes.map(a=>baseSolver.domain.origin[a]),size:axes.map(a=>baseSolver.domain.size[a]),
      planes:geometry.planes,tolerance:geometry.tolerance,step:baseSolver.stepCount,time:baseSolver.timeSeconds,velocity:u,pressure,pressureGradient:pg,velocityGradient:vg,
      pressureUnits:'kinematic-m2-s2',pressureScale:initial.density,
      cells:topology.cells.map(c=>({i:c.i,j:c.j,k:c.k,level:c.level,dx:c.dx,centroid:c.cutCell.centroid,volume:c.cutCell.volume,alpha:c.cutCell.alpha}))};
    const exported=resampleCutCellBlocks(topology,leaf),surface=await boundary.readSurfaceSamples();
    const warnings=['Experimental static convex Cut-cell SST; absolute Cd/Cp accuracy and grid convergence are not certified.'];
    warnings.push(...projector.preconditionerWarnings);
    warnings.push(...lastForce.warnings);
    const surfaceForces={method:'static-cut-cell-wall-pressure-and-traction',valid:true,density:initial.density,referenceArea:area,
      referenceAreaMethod:initial.referenceAreaMode==='manual'?'manual':'cut-wall-projected-area',pressureReference:0,
      coefficients:coefficients({...lastForce,density:initial.density,speed},area),integratedArea:lastForce.wallArea,totalSurfaceArea:lastForce.wallArea,
      surfaceSamples:surface.map((w,i)=>({triangleId:i,center:w.point,normal:w.normal.map(v=>-v),sampleArea:w.area,cp:w.cp,pressurePa:.5*initial.density*speed**2*w.cp})),
      warnings,cutCellDiagnostics:lastAudit};
    const coarseFields=exported.get('adaptive-base');coarseFields.analysis={coefficients:surfaceForces.coefficients,surfaceForces,coefficientHistory:history,
      fluid:{density:initial.density},conservation:{relativeMassImbalance:lastAudit.relativeBoundaryImbalance},
      diagnostics:{divergenceNormalizedL2:lastAudit.divergence,pressureRelativeResidual:projector.lastSolve.nonOrthogonalRelativeResidual},
      convergence:{converged:false,finished:true,reason:'step-budget-reached-not-accuracy-certification'},run:{analysisMode:initial.analysisMode||'steady',done:steps,time:leaf.time}};
    return {method:'static-cut-cell-sst-gpu-resident',dynamic:false,meshBuiltBeforeSolve:true,regridCount:0,
      completedGlobalSteps:steps,targetGlobalSteps:steps,fineBlockSteps:steps,allocatedCells:plan.allocatedCells||plan.base.cellCount,effectiveLeafCells:topology.cellCount,
      coarseFields,patches:(plan.patches||[]).map(patch=>({...patch,fields:exported.get(patch.id)})),cutCellLeafFields:leaf,
      surfaceForces,coefficients:surfaceForces.coefficients,coefficientHistory:history,coefficientAverages:null,
      compositePressure:projector.lastSolve,compositeTopology:topology.diagnostics,cutCellDiagnostics:lastAudit,
      execution:{physics:'gpu',boundaryMethod:'cut-cell',fieldResidence:'gpu-throughout-time-integration',pressureDomain:'all-leaf-cells-single-matrix-free-poisson',
        fullFieldReadbacksDuringSolve:0,requestedGpuBytes,gpuMemory:globalThis.FluidPeekGpuResources.memorySnapshot(projector.device),geometryRevision:geometry.revision,movingGeometry:false,ibmPasses:0,
        advection:'conservative-muscl-ssprk2',turbulence:initial.turbulenceModel,synchronizedTimeStep:dt,
        pressurePreconditioner:projector.lastSolve.preconditioner,requestedPreconditioner:projector.lastSolve.requestedPreconditioner,
        multigrid:projector.getDiagnostics().multigrid,warnings}};
  }finally{
    try{await baseSolver.device.queue.onSubmittedWorkDone();}finally{audit?.dispose();stepper?.dispose();boundary?.dispose();projector?.dispose();for(const solver of owned)solver.disposeBuffers();baseSolver.setOptions(oldOptions);}
  }
}
