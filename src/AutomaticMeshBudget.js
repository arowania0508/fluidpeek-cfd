const axes=['x','y','z'];

// Search complete surface meshes on exact domain-compatible grids.
// Packing costs are discrete, so 95% is a target, never a reason to exceed N_max.
export function optimizeAutomaticMeshBudget({initial,allBases,maxLevels,budgetCells,explicitMinimum,
  enabled=true,evaluate,validate,maximumProbes=12,targetUtilization=.95}) {
  let chosen=initial;
  const initialSpacing=initial.base.dx/2**initial.depth;
  const diagnostics={enabled:false,targetUtilization,maximumProbes,probeCount:0,rebuildCount:0,reusedAttempts:0,
    initialAllocatedCells:initial.mesh.allocatedCells,initialUtilization:initial.mesh.allocatedCells/budgetCells,
    initialMinimumDx:initialSpacing,attempts:[]};
  const finish=reason=>({chosen,diagnostics:{...diagnostics,stopReason:reason,
    finalAllocatedCells:chosen.mesh.allocatedCells,finalUtilization:chosen.mesh.allocatedCells/budgetCells,
    finalMinimumDx:chosen.base.dx/2**chosen.depth,targetReached:chosen.mesh.allocatedCells>=Math.ceil(budgetCells*targetUtilization)}});
  if(!enabled)return finish('auto-budget-optimization-disabled');
  diagnostics.enabled=true;
  if(initial.mesh.allocatedCells>=Math.ceil(budgetCells*targetUtilization))return finish('target-utilization-reached');

  const shortest=axes.reduce((a,b)=>initial.base.domain.size[a]<initial.base.domain.size[b]?a:b);
  const unique=new Map(),variants=[];
  for(const base of allBases)for(let depth=1;depth<=maxLevels;depth++){
    const spacing=base.dx/2**depth;
    if(explicitMinimum!=null ? Math.abs(spacing/explicitMinimum-1)>1e-10 : spacing>=initialSpacing*(1-1e-10))continue;
    // Equivalent dyadic roots share an integer finest-lattice denominator.
    // Keep the coarsest root rather than spending extra cells in the far field.
    const denominator=base.grid[shortest]*2**depth,old=unique.get(denominator),candidate={base,depth,spacing,denominator};
    variants.push(candidate);
    if(!old||base.dx>old.base.dx)unique.set(denominator,candidate);
  }
  const candidates=[...unique.values()].sort((a,b)=>b.spacing-a.spacing||b.base.dx-a.base.dx);
  diagnostics.compatibleFinerCandidates=candidates.length;
  if(!candidates.length)return finish('no-finer-compatible-grid');
  const tested=new Set(),samples=[];
  const inspect=(candidate,phase)=>{
    const {mesh,cached=false}=evaluate(candidate.base,candidate.depth);
    tested.add(`${candidate.base.dx}|${candidate.depth}`);
    diagnostics.probeCount++;diagnostics[cached?'reusedAttempts':'rebuildCount']++;
    const fits=!!mesh.feasible&&Number.isSafeInteger(mesh.allocatedCells)&&mesh.allocatedCells>=candidate.base.cellCount&&mesh.allocatedCells<=budgetCells;
    const valid=fits&&validate(candidate.base,mesh);
    diagnostics.attempts.push({baseDx:candidate.base.dx,depth:candidate.depth,minimumDx:candidate.spacing,cached,phase,
      feasible:valid,allocatedCells:mesh.allocatedCells??null,requiredSurfaceAllocatedCells:mesh.requiredCells??null,
      surfaceEstimateComplete:mesh.estimateComplete!==false,balanceValid:fits?valid:null});
    if(valid){
      samples.push({candidate,allocatedCells:mesh.allocatedCells});
      if(mesh.allocatedCells>chosen.mesh.allocatedCells)chosen={base:candidate.base,depth:candidate.depth,mesh};
    }
    return valid;
  };
  let low=0,high=candidates.length-1;
  if(explicitMinimum!=null){
    // A different dyadic root can redistribute the same finest lattice
    // between background cells, transition levels and the connected wake.
    const compatible=variants.filter(c=>c.base.dx!==initial.base.dx||c.depth!==initial.depth)
      .sort((a,b)=>b.base.cellCount-a.base.cellCount);
    for(const candidate of compatible.slice(0,maximumProbes)){
      inspect(candidate,'fixed-spacing-alternate-root');
      if(chosen.mesh.allocatedCells>=Math.ceil(budgetCells*targetUtilization))return finish('target-utilization-reached');
    }
    return finish(compatible.length>maximumProbes?'fixed-spacing-probe-limit':'fixed-spacing-candidates-exhausted');
  }
  // A surface-area estimate selects only the first probe; later probes bracket
  // measured complete allocation costs, including halos and the connected wake.
  const desired=initialSpacing*Math.sqrt(diagnostics.initialUtilization/.975);
  let index=candidates.reduce((best,c,i)=>Math.abs(Math.log(c.spacing/desired))<Math.abs(Math.log(candidates[best].spacing/desired))?i:best,0);
  while(low<=high&&diagnostics.probeCount<maximumProbes){
    const candidate=candidates[index],valid=inspect(candidate,'spacing-bracket');
    if(valid){
      if(chosen.mesh.allocatedCells>=Math.ceil(budgetCells*targetUtilization))return finish('target-utilization-reached');
      low=index+1;
    }else high=index-1;
    index=Math.floor((low+high)/2);
  }
  // Halo/packing costs need not be monotone in h. Use remaining probes on
  // alternate roots and untested neighbors, rather than declaring a bracket
  // exhaustive. Cost estimates rank probes only; every mesh is rebuilt/checked.
  const pending=variants.filter(c=>!tested.has(`${c.base.dx}|${c.depth}`));
  while(pending.length&&diagnostics.probeCount<maximumProbes){
    const score=c=>{
      const sample=samples.find(s=>s.candidate.denominator===c.denominator);
      const estimate=sample ? sample.allocatedCells-sample.candidate.base.cellCount+c.base.cellCount
        : chosen.mesh.allocatedCells*(chosen.base.dx/2**chosen.depth/c.spacing)**2;
      return Math.abs(Math.log(Math.max(1,estimate)/(.975*budgetCells)));
    };
    pending.sort((a,b)=>score(a)-score(b)||b.spacing-a.spacing||b.base.dx-a.base.dx);
    inspect(pending.shift(),'alternate-root-or-neighbor');
    if(chosen.mesh.allocatedCells>=Math.ceil(budgetCells*targetUtilization))return finish('target-utilization-reached');
  }
  return finish(pending.length?'auto-budget-probe-limit':'compatible-candidate-search-exhausted');
}
