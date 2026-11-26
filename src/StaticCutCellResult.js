const axes=['x','y','z'];
const key=(i,j,k)=>`${i},${j},${k}`;

// Display-only reconstruction. The authoritative solver velocity/flux is never overwritten.
export function createCutCellResultSampler(data){
  const levels=new Map();
  for(let i=0;i<data.cells.length;i++){
    const c=data.cells[i];if(!levels.has(c.level))levels.set(c.level,{dx:c.dx,cells:new Map()});
    levels.get(c.level).cells.set(key(c.i,c.j,c.k),i);
  }
  const ordered=[...levels.values()].sort((a,b)=>a.dx-b.dx);
  const inside=point=>axes.every((a,i)=>point[i]>=data.origin[i]&&point[i]<data.origin[i]+data.size[i])&&
    data.planes.some(p=>p.normal.reduce((s,v,i)=>s+v*point[i],0)>p.distance+data.tolerance);
  return {sample(point){
    if(!inside(point))return null;
    let id;
    for(const level of ordered){const q=point.map((v,a)=>Math.floor((v-data.origin[a])/level.dx));id=level.cells.get(key(...q));if(id!==undefined)break;}
    if(id===undefined)return null;
    const c=data.cells[id],delta=point.map((v,a)=>v-c.centroid[a]);
    const velocity=[0,1,2].map(a=>data.velocity[id*4+a]+delta.reduce((s,v,b)=>s+v*data.velocityGradient[id*12+a*4+b],0));
    const pressure=(data.pressure[id]+delta.reduce((s,v,a)=>s+v*data.pressureGradient[id*4+a],0))*(data.pressureScale??1);
    return {velocity,pressure,id,cell:c};
  }};
}

export function resampleCutCellBlocks(topology,leaf){
  const sampler=createCutCellResultSampler(leaf),fields=new Map();
  for(const source of topology.sources){
    const grid={...source.storageGrid},domain=source.solver.domain,n=grid.x*grid.y*grid.z;
    const velocity=new Float32Array(n*4),pressure=new Float32Array(n),mask=new Float32Array(n),sdf=new Float32Array(n);
    for(let k=0;k<grid.z;k++)for(let j=0;j<grid.y;j++)for(let i=0;i<grid.x;i++){
      const id=i+grid.x*(j+grid.y*k),point=[i,j,k].map((v,a)=>domain.origin[axes[a]]+(v+.5)*domain.cellSize),value=sampler.sample(point);
      sdf[id]=Math.max(...leaf.planes.map(p=>p.normal.reduce((s,v,a)=>s+v*point[a],0)-p.distance));
      if(value){mask[id]=1;velocity.set(value.velocity,id*4);pressure[id]=value.pressure;}
    }
    fields.set(source.id,{grid,domain,velocity,pressure,mask,sdf,step:leaf.step,time:leaf.time,pressureUnits:'Pa',analysis:{fluid:{density:leaf.pressureScale??1}},
      visualizationReconstruction:'cut-fluid-centroid-linear-at-cartesian-display-centers',sdfMeaning:'convex-plane-sign-indicator-not-euclidean-distance'});
  }
  return fields;
}
