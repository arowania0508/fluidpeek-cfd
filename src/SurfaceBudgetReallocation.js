const AXES=["x","y","z"];

export function strictMeshBudget(targetCells,maxCells){
  const target=Number(targetCells),maximum=Number(maxCells);
  if(!Number.isFinite(target)||!Number.isFinite(maximum)||target<1||maximum<1)throw new Error('Surface-first AMR requires positive finite cell limits.');
  const result=Math.floor(Math.min(target,maximum));
  if(result>0xffffffff)throw new Error('Requested cell budget exceeds the GPU index range; the limit was not changed.');
  return result;
}

// Dispatch dimensions need not be workgroup multiples: the existing kernels
// round dispatches upward and bounds-check each invocation. Never pad the domain.
export function createSurfaceBudgetBaseCandidates({domain,budgetCells,maxFarFieldCellSize=null,minimumFarFieldCells=8,minimumCellSize=null,recommendedCellSize=null,maxLevels=8}){
  const size=domain?.size,minimum=Math.floor(Number(minimumFarFieldCells));
  if(!size||!AXES.every(a=>Number.isFinite(size[a])&&size[a]>0)||!(minimum>=4&&minimum<=64))throw new Error('Invalid surface-first domain or far-field boundary resolution.');
  const shortest=Math.min(...AXES.map(a=>size[a])),safetyCap=shortest/minimum;
  if(maxFarFieldCellSize!=null&&!(Number(maxFarFieldCellSize)>0&&Number.isFinite(Number(maxFarFieldCellSize))))throw new Error('Maximum far-field cell width must be positive and finite.');
  const cap=Math.min(safetyCap,maxFarFieldCellSize==null?safetyCap:Number(maxFarFieldCellSize));
  const aspect=AXES.reduce((v,a)=>v*size[a]/shortest,1),maximumN=Math.floor(Math.cbrt(budgetCells/aspect)+1e-8),grids=[];
  for(let n=minimum;n<=maximumN;n++){
    const dx=shortest/n,grid=Object.fromEntries(AXES.map(a=>[a,Math.round(size[a]/dx)]));
    if(dx>cap*(1+1e-10)||!AXES.every(a=>Math.abs(size[a]/dx-grid[a])<1e-8))continue;
    const cellCount=grid.x*grid.y*grid.z;if(cellCount>budgetCells)continue;
    const center={...domain.center},origin=Object.fromEntries(AXES.map(a=>[a,center[a]-size[a]/2]));
    grids.push({grid,dx,cellCount,estimatedGpuBytes:cellCount*96,requestedDomain:domain,
      domain:{origin,center,size:{...size},cellSize:dx,unit:'m'},quality:{isotropic:true,targetCells:cellCount,maxCells:budgetCells}});
  }
  if(!grids.length)throw new Error('Cannot cover the specified domain with an isotropic Cartesian base within the cell budget and maximum far-field width. Domain bounds and cell limit were not changed.');
  const bases=[];const add=base=>{if(base&&!bases.some(b=>b.dx===base.dx))bases.push(base);};
  for(const fraction of [.012,.02,.03,.045,.06,.075,.09,.11,.14,.18,.22]){
    const limit=Math.min(budgetCells,Math.max(8192,Math.floor(budgetCells*fraction)));
    add(grids.filter(g=>g.cellCount<=limit).at(-1));
  }
  if(!bases.length)add(grids[0]);
  const reference=bases.reduce((a,b)=>a.dx>b.dx?a:b);
  const automaticDepth=Math.min(maxLevels,Math.max(0,Math.floor(Math.log2(reference.dx/(recommendedCellSize||reference.dx))+1e-9)));
  const targetMinimumDx=minimumCellSize||reference.dx/2**automaticDepth;
  for(const base of grids){
    const level=Math.log2(base.dx/targetMinimumDx);
    if(level>=-1e-9&&level<=maxLevels+1e-9&&Math.abs(level-Math.round(level))<1e-8)add(base);
  }
  // Rebuild on successively coarser dyadic roots, including roots below the
  // old 8192-cell floor. A new root is accepted only at identical domain bounds.
  let parent=reference;
  while(AXES.every(a=>parent.grid[a]%2===0&&parent.grid[a]/2>=minimum)){
    const next=grids.find(g=>Math.abs(g.dx-parent.dx*2)<parent.dx*1e-10);
    if(!next)break;add(next);parent=next;
  }
  // A restrictive width cap can require a background above the old fractions.
  if(!bases.some(g=>g.cellCount<=budgetCells))add(grids[0]);
  bases.sort((a,b)=>a.dx-b.dx);
  return {bases,allBases:grids,referenceBaseDx:reference.dx,maxFarFieldCellSize:cap,minimumFarFieldCells:minimum,targetMinimumDx};
}

export function selectSurfaceBudgetCandidate(candidates){
  return [...candidates].sort((a,b)=>Number(b.fullSurfaceAtTarget)-Number(a.fullSurfaceAtTarget)||
    Number(b.spacingSatisfied)-Number(a.spacingSatisfied)||
    (a.fullSurfaceAtTarget?a.base.dx-b.base.dx:b.surfaceRegionsCovered-a.surfaceRegionsCovered)||
    a.finestSurfaceDx-b.finestSurfaceDx||(a.requiredSurfaceAllocatedCells??Infinity)-(b.requiredSurfaceAllocatedCells??Infinity)||b.score-a.score)[0]||null;
}

// Stream every triangle, retaining its complete AABB in a small oriented bucket.
// Unlike the display/curvature samples, these bounds are not sampled or trimmed.
export function collectSurfaceCoverageRegions(object,bounds,scale=1){
  if(!(scale>0&&Number.isFinite(scale)))throw new Error('Invalid surface geometry unit scale.');
  if(!AXES.every(a=>Number.isFinite(bounds?.min?.[a])&&Number.isFinite(bounds?.max?.[a])&&bounds.max[a]>bounds.min[a]))throw new Error('Surface coverage needs nondegenerate physical object bounds.');
  const buckets=new Map();let triangleCount=0;
  object.updateWorldMatrix?.(true,true);object.updateMatrixWorld?.(true);
  object.traverse(node=>{
    const position=node.geometry?.getAttribute?.('position')||node.geometry?.attributes?.position;
    if(!node.isMesh||!position)return;
    const index=node.geometry.index,m=node.matrixWorld?.elements,count=index?.count??position.count;
    if(count%3)throw new Error('Surface coverage requires complete triangles.');
    for(let i=0;i<count;i+=3){
      const vertices=[0,1,2].map(k=>{
        const id=index?index.getX(i+k):i+k,q=[position.getX(id),position.getY(id),position.getZ(id)];
        const point=m?[0,1,2].map(a=>m[a]*q[0]+m[4+a]*q[1]+m[8+a]*q[2]+m[12+a]):q;
        return point.map(v=>v*scale);
      });
      if(!vertices.flat().every(Number.isFinite))throw new Error('Non-finite surface triangle.');
      const u=vertices[1].map((v,a)=>v-vertices[0][a]),v=vertices[2].map((v,a)=>v-vertices[0][a]);
      const normal=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
      const axis=[0,1,2].reduce((a,b)=>Math.abs(normal[b])>Math.abs(normal[a])?b:a,0);
      if(Math.hypot(...normal)===0)continue;
      const center=vertices[0].map((_,a)=>(vertices[0][a]+vertices[1][a]+vertices[2][a])/3);
      const normalized=center.map((x,a)=>(x-bounds.min[AXES[a]])/(bounds.max[AXES[a]]-bounds.min[AXES[a]]));
      const key=[axis,normal[axis]<0?-1:1,...[0,1,2].filter(a=>a!==axis).map(a=>Math.min(1,Math.max(0,Math.floor(normalized[a]*2))))].join('-');
      const b=buckets.get(key)||{min:[Infinity,Infinity,Infinity],max:[-Infinity,-Infinity,-Infinity],count:0,axis,sign:normal[axis]<0?-1:1,focus:normalized};
      for(const point of vertices)for(let a=0;a<3;a++){
        const name=AXES[a],span=bounds.max[name]-bounds.min[name],x=(point[a]-bounds.min[name])/span;
        if(x< -1e-7||x>1+1e-7)throw new Error('Surface geometry does not match the supplied object bounds.');
        b.min[a]=Math.min(b.min[a],Math.max(0,x));b.max[a]=Math.max(b.max[a],Math.min(1,x));
      }
      b.count++;triangleCount++;buckets.set(key,b);
    }
  });
  if(!triangleCount)throw new Error('No valid triangles for surface coverage.');
  return {triangleCount,regions:[...buckets].sort(([a],[b])=>a.localeCompare(b)).map(([key,b])=>({
    id:'coverage-'+key,min:Object.fromEntries(AXES.map((a,i)=>[a,b.min[i]])),max:Object.fromEntries(AXES.map((a,i)=>[a,b.max[i]])),
    focus:Object.fromEntries(AXES.map((a,i)=>[a,Math.max(b.min[i],Math.min(b.max[i],b.focus[i]))])),
    normalAxis:AXES[b.axis],normalSign:b.sign,surfaceKind:b.max[b.axis]-b.min[b.axis]<1e-8?'planar-face':'curved-surface',
    triangleCount:b.count,areaWeight:1,weight:1,priority:1,
  }))};
}
