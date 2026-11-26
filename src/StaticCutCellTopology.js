import {buildCompositeLeafTopology,createCompositeSourceDescriptors} from './CompositeLeafTopology.js';
import {buildCompositePressureGeometry} from './CompositePressureGeometry.js';
import {packCutCellPressurePositions} from './StaticCutCellMemoryLayout.js';
const axes=['x','y','z'],INVALID=0xffffffff;

export function buildStaticCutCellTopology({plan,runtimeCache,baseSolver,geometry,minimumVolumeFraction=1e-8,sparseWallMoments=true}){
  if(!geometry?.cell||!geometry?.face)throw new Error('Explicit immutable cut-cell geometry is required');
  if(!(minimumVolumeFraction>0&&minimumVolumeFraction<=1))throw new Error('Invalid minimum cut-cell volume fraction');
  const started=performance.now(),original=createCompositeSourceDescriptors(plan,runtimeCache,baseSolver),clones=new Map();
  for(const source of original){
    const g=source.storageGrid,h=source.dx,origin=axes.map(a=>source.coreOrigin[a]-source.halo*h),mask=new Float32Array(source.mask.length);
    for(let k=0;k<g.z;k++)for(let j=0;j<g.y;j++)for(let i=0;i<g.x;i++){
      const cut=geometry.cell([i,j,k].map((v,a)=>origin[a]+v*h),h);
      if(cut.alpha>0&&cut.alpha<minimumVolumeFraction)throw new Error('Tiny cut-cell below geometric threshold; a lower threshold requires a validated time step or conservative merger. Volume is not inflated or discarded');
      mask[i+g.x*(j+g.y*k)]=Number(cut.volume>0);
    }
    clones.set(source.id,{grid:source.solver.grid,domain:source.solver.domain,options:source.solver.options,currentMask:mask,currentSdf:source.sdf});
  }
  const t=buildCompositeLeafTopology({plan,runtimeCache:{solvers:new Map(original.slice(1).map(s=>[s.id,{solver:clones.get(s.id)}]))},
    baseSolver:clones.get(original[0].id),flow:baseSolver.options.flow,facePressureBoundary:true,retainSolidNeighborGeometry:true});
  for(const source of t.sources)source.solver=original.find(s=>s.id===source.id).solver;
  const origin=axes.map(a=>t.sources[0].coreOrigin[a]);
  const positionOrigin=axes.map((a,i)=>origin[i]+t.sources[0].coreGrid[a]*t.sources[0].dx/2);
  const cellPositions=new Float32Array(t.cellCount*4),metrics=[];
  let totalVolume=0,cutCells=0,centerSolidFluidCells=0,minAlpha=1;
  for(const c of t.cells){
    const min=[c.i,c.j,c.k].map((v,a)=>origin[a]+v*c.dx),cut=geometry.cell(min,c.dx);
    for(const a of cut.walls)for(const b of cut.walls){
      const cosine=a.normalArea.reduce((s,v,i)=>s+v*b.normalArea[i],0)/(a.area*b.area);
      if(cosine<-.95)throw new Error('Opposing cut-wall patches require a validated disconnected-fluid component split');
    }
    c.cutCell=cut;c.fluidFraction=cut.alpha;metrics.push(cut);totalVolume+=cut.volume;minAlpha=Math.min(minAlpha,cut.alpha);
    if(cut.alpha<1-1e-10)cutCells++;
    if(c.sdf<=0)centerSolidFluidCells++;
    cellPositions.set(cut.centroid.map((v,a)=>v-positionOrigin[a]),c.globalIndex*4);
  }
  const facePositions=new Float32Array(t.edgeCount*4),edgeFloats=new Float32Array(t.edgeBuffer),diagonal=new Float64Array(t.cellCount);
  for(const c of t.cells)for(let e=t.edgeOffsets[c.globalIndex];e<t.edgeOffsets[c.globalIndex+1];e++){
    const edge=t.edges[e],axis=edge.meta&3,sign=edge.meta&4?1:-1,n=edge.neighbor;
    const other=n===INVALID?null:t.cells[n],neighborGeometry=other||edge.neighborGeometry;
    const small=neighborGeometry&&neighborGeometry.dx<c.dx?neighborGeometry:c,h=small.dx;
    const min=[small.i,small.j,small.k].map((v,a)=>origin[a]+v*h);
    const plane=origin[axis]+([c.i,c.j,c.k][axis]+(sign>0?1:0))*c.dx;min[axis]=plane;
    const face=geometry.face(axis,plane,min,h);let area=face.area,conductance=0;
    if(n===INVALID&&((edge.meta>>3)&3)===2){
      if(area>h*h*1e-8)throw new Error('Cut-cell topology still closes a physically open solid-neighbor face');
      area=0;
    }else if(area>0){
      const distance=other?Math.abs(c.cutCell.centroid[axis]-other.cutCell.centroid[axis]):Math.abs(c.cutCell.centroid[axis]-plane);
      if(distance<1e-12*h)throw new Error('Degenerate cut-cell centroid spacing');
      if(other||(edge.meta&32))conductance=area/distance;
    }
    edge.fluxArea=area;edge.conductance=conductance;
    edgeFloats[e*4+2]=conductance;edgeFloats[e*4+3]=area;
    facePositions.set(face.centroid.map((v,a)=>v-positionOrigin[a]),e*4);
    diagonal[c.globalIndex]+=conductance;
  }
  const gradient=buildCompositePressureGeometry(t.cells,t.edges,t.edgeOffsets,{cellPositions,forceAll:true});
  if(gradient.deficientStencils)throw new Error('Cut-cell prototype requires full-rank pressure stencils; do not silently continue in a disconnected/sliver domain');
  const floats=new Float32Array(t.cellBuffer),words=new Uint32Array(t.cellBuffer);
  for(const c of t.cells){
    const id=c.globalIndex;if(!(diagonal[id]>0))throw new Error('Isolated cut-cell fluid component needs an explicit pressure gauge');
    words[id*8+2]|=2;floats[id*8+4]=diagonal[id];floats[id*8+5]=1/diagonal[id];floats[id*8+6]=c.cutCell.volume;
  }
  const packed=packCutCellPressurePositions(t.cells,t.edgeCount,gradient.positions,facePositions,words,sparseWallMoments);
  const packedPositions=packed.positions;
  t.pressureGeometry={...gradient,positions:packedPositions};
  t.cutCell={revision:geometry.revision,geometry,positionOrigin,minimumVolumeFraction,metrics,facePositions,
    sparseWallMoments:packed.sparse,wallMomentLayout:packed.layout,wallMomentRows:packed.momentRows};
  t.diagnostics={...t.diagnostics,cutCell:true,geometryRevision:geometry.revision,activeFluidLeaves:t.cellCount,directedFaces:t.edgeCount,cutCells,centerSolidFluidCells,totalFluidVolume:totalVolume,
    minimumVolumeFraction:minAlpha,geometryBuildMilliseconds:performance.now()-started,
    wallMomentLayout:packed.layout,wallMomentBoundaryCells:packed.boundaryCells,wallMomentSavedBytes:packed.savedBytes,
    geometryCellCacheEntries:geometry.cache.size,geometryFaceCacheEntries:geometry.faceCache.size,
    gpuTopologyBytes:t.cellBuffer.byteLength+t.edgeBuffer.byteLength+packedPositions.byteLength+gradient.gradientWeights.byteLength};
  return t;
}
