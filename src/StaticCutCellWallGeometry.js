const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const sub=(a,b)=>a.map((v,i)=>v-b[i]);
const INVALID=0xffffffff;

function inverse3(a){
  const [x,y,z]=a,cofactor=[
    [y[1]*z[2]-y[2]*z[1],x[2]*z[1]-x[1]*z[2],x[1]*y[2]-x[2]*y[1]],
    [y[2]*z[0]-y[0]*z[2],x[0]*z[2]-x[2]*z[0],x[2]*y[0]-x[0]*y[2]],
    [y[0]*z[1]-y[1]*z[0],x[1]*z[0]-x[0]*z[1],x[0]*y[1]-x[1]*y[0]],
  ];
  const determinant=x[0]*cofactor[0][0]+x[1]*cofactor[1][0]+x[2]*cofactor[2][0];
  if(!(determinant>1e-11*(x[0]+y[1]+z[2])**3))throw new Error('Cut-wall one-sided gradient stencil is rank deficient');
  return cofactor.map(row=>row.map(v=>v/determinant));
}

// Dirichlet value is prescribed at the wall, not at a cut-cell centroid.
export function cutWallNormalStencil(support,point,inward,h){
  const rows=support.map(c=>{
    const delta=sub(c.cutCell.centroid,point).map(v=>v/h),r2=dot(delta,delta);
    return {id:c.globalIndex,delta,weight:Math.min(8,c.cutCell.volume/h**3)/(1+r2)**2};
  });
  const matrix=Array.from({length:3},()=>[0,0,0]);
  for(const row of rows)for(let i=0;i<3;i++)for(let j=0;j<3;j++)matrix[i][j]+=row.weight*row.delta[i]*row.delta[j];
  const inverse=inverse3(matrix),direction=inverse.map(row=>dot(row,inward));
  return rows.map(row=>({id:row.id,derivative:row.weight*dot(direction,row.delta)/h}));
}

export function buildStaticCutCellWallGeometry(topology,{wallVelocity=[0,0,0],radiusCells=3,maximumSupport=64}={}){
  const t=topology;
  if(!t?.cutCell||typeof t.cutCell.geometry.isFluidPoint!=='function')throw new Error('Cut-wall geometry requires an explicit fluid-side point query');
  if(!(radiusCells>=2&&radiusCells<=6&&maximumSupport>=4))throw new Error('Invalid cut-wall support limits');
  const walls=[],offsets=new Uint32Array(t.cellCount+1);let offSideCentroids=0;
  for(const c of t.cells){
    const id=c.globalIndex;offsets[id]=walls.length;
    if(!c.cutCell.walls.length)continue;
    const queue=[id],visited=new Set(queue),candidates=[];
    for(let head=0;head<queue.length&&head<512;head++){
      const current=queue[head],q=t.cells[current];
      if(Math.hypot(...sub(q.cutCell.centroid,c.cutCell.centroid))>(radiusCells+1)*Math.max(c.dx,q.dx))continue;
      if(t.cutCell.geometry.isFluidPoint(q.cutCell.centroid))candidates.push(q);
      for(let e=t.edgeOffsets[current];e<t.edgeOffsets[current+1];e++){
        const edge=t.edges[e];
        if(edge.neighbor!==INVALID&&edge.conductance>0&&!visited.has(edge.neighbor)){visited.add(edge.neighbor);queue.push(edge.neighbor);}
      }
    }
    for(const face of c.cutCell.walls){
      const inward=face.normal.map(v=>-v),point=face.centroid;
      const distance=dot(sub(c.cutCell.centroid,point),inward);if(distance<=1e-10*c.dx)offSideCentroids++;
      const support=candidates.filter(q=>dot(sub(q.cutCell.centroid,point),inward)>1e-10*c.dx&&
        Math.hypot(...sub(q.cutCell.centroid,point))<=radiusCells*Math.max(c.dx,q.dx));
      support.sort((a,b)=>Math.hypot(...sub(a.cutCell.centroid,point))-Math.hypot(...sub(b.cutCell.centroid,point))||a.globalIndex-b.globalIndex);
      support.length=Math.min(support.length,maximumSupport);
      const stencil=cutWallNormalStencil(support,point,inward,c.dx);
      const sample=[...support].sort((a,b)=>{
        const score=q=>{
          const d=sub(q.cutCell.centroid,point),y=dot(d,inward);
          return Math.max(0,dot(d,d)-y*y)+(.75*c.dx-y)**2;
        };
        return score(a)-score(b)||a.globalIndex-b.globalIndex;
      })[0];
      const velocity=typeof wallVelocity==='function'?wallVelocity(face,c):[...wallVelocity];
      if(velocity.length!==3||!velocity.every(Number.isFinite)||Math.abs(dot(velocity,face.normal))>1e-9*Math.max(1,Math.hypot(...velocity)))throw new Error('Static cut walls cannot move in their normal direction');
      walls.push({owner:id,ownerPoint:c.cutCell.centroid,sample:sample.globalIndex,point,normal:face.normal,area:face.area,velocity:[...velocity],stencil,
        sampleDistance:dot(sub(sample.cutCell.centroid,point),inward),derivativeBound:stencil.reduce((s,q)=>s+Math.abs(q.derivative),0)});
    }
  }
  offsets[t.cellCount]=walls.length;
  const wallBuffer=new ArrayBuffer(Math.max(80,walls.length*80)),f=new Float32Array(wallBuffer),u=new Uint32Array(wallBuffer);
  const count=walls.reduce((s,w)=>s+w.stencil.length,0),stencilBuffer=new ArrayBuffer(Math.max(16,count*16)),sf=new Float32Array(stencilBuffer),su=new Uint32Array(stencilBuffer);
  let start=0;
  walls.forEach((w,i)=>{
    u.set([w.owner,w.sample,start,w.stencil.length],i*20);
    f.set([...w.normal,w.area],i*20+4);
    f.set([...w.point.map((v,a)=>v-t.cutCell.positionOrigin[a]),w.sampleDistance],i*20+8);
    f.set([...w.velocity,0],i*20+12);f.set([...sub(w.point,w.ownerPoint),w.derivativeBound],i*20+16);
    w.stencil.forEach((s,j)=>{su[(start+j)*4]=s.id;sf[(start+j)*4+1]=s.derivative;});start+=w.stencil.length;
  });
  return {walls,offsets,wallBuffer,stencilBuffer,diagnostics:{wallFaces:walls.length,stencilEntries:count,offSideCentroids,
    totalWallArea:walls.reduce((s,w)=>s+w.area,0),maximumSupport:walls.reduce((s,w)=>Math.max(s,w.stencil.length),0)}};
}
