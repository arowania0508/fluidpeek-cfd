import {preparePressureComponents,PRESSURE_GAUGE} from './CompositePressureComponents.js';
const INVALID=0xffffffff;

export class MultigridUnavailableError extends Error {
  constructor(message) { super(message); this.name = 'MultigridUnavailableError'; }
}

export class MultigridMemoryError extends MultigridUnavailableError {
  constructor(message) { super(message); this.name = 'MultigridMemoryError'; this.compositePressureFailure = true; }
}

function validate(level){
  const {count,offsets,neighbors,weights,anchors,diagonal}=level;
  if(!count||offsets.length!==count+1||offsets[count]!==neighbors.length)throw new Error('Invalid multigrid CSR');
  let anchor=0,bound=0;const pairs=new Map();
  for(let i=0;i<count;i++){
    if(!(diagonal[i]>0&&Number.isFinite(diagonal[i])&&anchors[i]>=0&&Number.isFinite(anchors[i])))throw new Error('Nonpositive multigrid operator');
    let sum=anchors[i];anchor+=anchors[i];
    for(let e=offsets[i];e<offsets[i+1];e++){
      const j=neighbors[e],w=weights[e];if(j>=count||j===i||!(w>0&&Number.isFinite(w)))throw new Error('Invalid multigrid connection');
      sum+=w;const key=i<j?`${i},${j}`:`${j},${i}`;
      if(i<j)pairs.set(key,w);else{if(pairs.get(key)!==w)throw new Error('Asymmetric multigrid connections');pairs.delete(key);}
    }
    if(Math.abs(sum-diagonal[i])>1e-12*Math.max(sum,1))throw new Error('Inconsistent multigrid diagonal');
    bound=Math.max(bound,1+(sum-anchors[i])/diagonal[i]);
  }
  if(pairs.size)throw new Error('Missing reverse multigrid connection');
  if(!(anchor>0))throw new Error('Multigrid requires a pressure Dirichlet face anchor');
  const labels=new Uint32Array(count).fill(INVALID),components=[];
  for(let start=0;start<count;start++){
    if(labels[start]!==INVALID)continue;
    const id=components.length,stack=[start],members=[];labels[start]=id;let componentAnchor=0;
    while(stack.length){
      const i=stack.pop();members.push(i);componentAnchor+=anchors[i];
      for(let e=offsets[i];e<offsets[i+1];e++)if(labels[neighbors[e]]===INVALID){labels[neighbors[e]]=id;stack.push(neighbors[e]);}
    }
    if(!(componentAnchor>0))throw new Error('Multigrid component has no pressure reference');
    members.sort((a,b)=>a-b);components.push(members);
  }
  level.componentLabels=labels;level.components=components;
  // The same fixed damped-Jacobi sweep is used before and after coarse correction.
  level.omega=Math.min(2/3,1.8/bound);
}

function graph(rows,anchors,positions,width){
  const count=rows.length,offsets=new Uint32Array(count+1),diagonal=new Float64Array(count);
  for(let i=0;i<count;i++)offsets[i+1]=offsets[i]+rows[i].size;
  const neighbors=new Uint32Array(offsets[count]),weights=new Float64Array(offsets[count]);
  for(let i=0;i<count;i++){
    let e=offsets[i];diagonal[i]=anchors[i];
    for(const [j,w] of [...rows[i]].sort((a,b)=>a[0]-b[0])){neighbors[e]=j;weights[e++]=w;diagonal[i]+=w;}
  }
  const level={count,offsets,neighbors,weights,anchors,diagonal,positions,width};validate(level);return level;
}

function aggregate(level,width){
  const n=level.count,parent=Uint32Array.from({length:n},(_,i)=>i),bins=Array.from({length:n},(_,i)=>
    level.positions[i].map(v=>Math.floor(v/width)).join(','));
  function root(i){while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i];}return i;}
  for(let i=0;i<n;i++)for(let e=level.offsets[i];e<level.offsets[i+1];e++){
    const j=level.neighbors[e];if(j>=i||bins[i]!==bins[j])continue;
    const a=root(i),b=root(j);if(a!==b)parent[Math.max(a,b)]=Math.min(a,b);
  }
  const ids=new Map(),map=new Uint32Array(n),children=[];
  for(let i=0;i<n;i++){
    const r=root(i);if(!ids.has(r)){ids.set(r,ids.size);children.push([]);}map[i]=ids.get(r);children[map[i]].push(i);
  }
  return{map,children};
}

function coarsen(level,groups,width){
  const {map,children}=groups,n=children.length,rows=Array.from({length:n},()=>new Map()),anchors=new Float64Array(n);
  for(const list of children)if(list.some(i=>level.componentLabels[i]!==level.componentLabels[list[0]]))throw new Error('Multigrid aggregation joined disconnected fluid components');
  const positions=children.map(list=>[0,1,2].map(a=>list.reduce((s,i)=>s+level.positions[i][a],0)/list.length));
  for(let i=0;i<level.count;i++){
    const a=map[i];anchors[a]+=level.anchors[i];
    // Accumulate each undirected face once so paired coarse coefficients are identical.
    for(let e=level.offsets[i];e<level.offsets[i+1];e++){
      const j=level.neighbors[e],b=map[j];if(j<=i||a===b)continue;
      const w=level.weights[e];rows[a].set(b,(rows[a].get(b)||0)+w);rows[b].set(a,(rows[b].get(a)||0)+w);
    }
  }
  const next=graph(rows,anchors,positions,width);
  if(next.components.length!==level.components.length)throw new Error('Multigrid coarsening changed fluid connectivity');
  const childOffsets=new Uint32Array(n+1),childIndices=new Uint32Array(level.count);
  let offset=0;for(let i=0;i<n;i++){childOffsets[i]=offset;for(const j of children[i])childIndices[offset++]=j;}childOffsets[n]=offset;
  level.transfer={parents:map,childOffsets,childIndices};return next;
}

function denseInverse(level){
  const n=level.count,a=Array.from({length:n},()=>new Float64Array(n)),l=Array.from({length:n},()=>new Float64Array(n));
  for(let i=0;i<n;i++){
    a[i][i]=level.diagonal[i];for(let e=level.offsets[i];e<level.offsets[i+1];e++)a[i][level.neighbors[e]]=-level.weights[e];
    for(let j=0;j<=i;j++){
      let s=a[i][j];for(let k=0;k<j;k++)s-=l[i][k]*l[j][k];
      if(i===j){if(!(s>0&&Number.isFinite(s)))throw new Error('Multigrid coarse operator is not SPD');l[i][j]=Math.sqrt(s);}else l[i][j]=s/l[j][j];
    }
  }
  const inverse=new Float64Array(n*n);
  for(let col=0;col<n;col++){
    const y=new Float64Array(n),x=new Float64Array(n);
    for(let i=0;i<n;i++){let s=Number(i===col);for(let j=0;j<i;j++)s-=l[i][j]*y[j];y[i]=s/l[i][i];}
    for(let i=n-1;i>=0;i--){let s=y[i];for(let j=i+1;j<n;j++)s-=l[j][i]*x[j];x[i]=s/l[i][i];inverse[i*n+col]=x[i];}
  }
  // Store an explicitly symmetric FP32 coarse inverse, validated after rounding.
  const packed=new Float32Array(n*n);
  for(let i=0;i<n;i++)for(let j=0;j<=i;j++)packed[i*n+j]=packed[j*n+i]=.5*(inverse[i*n+j]+inverse[j*n+i]);
  const check=Array.from({length:n},()=>new Float64Array(n));
  for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
    let s=packed[i*n+j];for(let k=0;k<j;k++)s-=check[i][k]*check[j][k];
    if(i===j){if(!(s>0&&Number.isFinite(s)))throw new Error('Rounded multigrid coarse inverse is not SPD');check[i][j]=Math.sqrt(s);}else check[i][j]=s/check[j][j];
  }
  return packed;
}

function componentInverse(level){
  if(level.components.length===1)return {values:denseInverse(level),offsets:null,indices:null};
  const offsets=new Uint32Array(level.count+1);
  for(let i=0;i<level.count;i++)offsets[i+1]=offsets[i]+level.components[level.componentLabels[i]].length;
  const values=new Float32Array(offsets[level.count]),indices=new Uint32Array(values.length);
  const local=new Int32Array(level.count).fill(-1);
  for(const members of level.components){
    members.forEach((i,j)=>{local[i]=j;});
    const rows=members.map(i=>{
      const row=new Map();for(let e=level.offsets[i];e<level.offsets[i+1];e++)row.set(local[level.neighbors[e]],level.weights[e]);return row;
    });
    const inverse=denseInverse(graph(rows,Float64Array.from(members,i=>level.anchors[i]),members.map(i=>level.positions[i]),level.width));
    members.forEach((i,r)=>{values.set(inverse.subarray(r*members.length,(r+1)*members.length),offsets[i]);indices.set(members,offsets[i]);});
    members.forEach(i=>{local[i]=-1;});
  }
  return {values,offsets,indices};
}

export function buildCompositeMultigridHierarchy(topology,{coarseSize=32,maxLevels=12,smoothingSteps=2,maximumCoarseRatio=.65}={}){
  if(topology?.diagnostics?.pressureBoundaryLocation!=='outlet-face')throw new MultigridUnavailableError('Multigrid requires an outlet-face pressure topology');
  if(!Number.isInteger(coarseSize)||coarseSize<2||coarseSize>128||!Number.isInteger(maxLevels)||maxLevels<2||maxLevels>16||
    !Number.isInteger(smoothingSteps)||smoothingSteps<1||smoothingSteps>4||!(maximumCoarseRatio>=.125&&maximumCoarseRatio<=.8))throw new Error('Invalid fixed multigrid parameters');
  const constraints=preparePressureComponents(topology);
  const n=topology.cellCount,rows=Array.from({length:n},()=>new Map()),anchors=new Float64Array(n),f=new Float32Array(topology.edgeBuffer);
  const cellFlags=new Uint32Array(topology.cellBuffer);
  const positions=topology.cells.map((c,i)=>{
    if(cellFlags[i*8+2]&1)throw new MultigridUnavailableError('Cell-pinned pressure rows are unsupported by multigrid');
    return [c.i+.5,c.j+.5,c.k+.5].map(v=>v*c.dx);
  });
  for(let i=0;i<n;i++){
    if(cellFlags[i*8+2]&PRESSURE_GAUGE){anchors[i]=1;continue;}
    for(let e=topology.edgeOffsets[i];e<topology.edgeOffsets[i+1];e++){
    const edge=topology.edges[e],w=f[e*4+2];if(!(w>=0&&Number.isFinite(w)))throw new Error('Invalid pressure conductance');if(!w)continue;
    if(edge.neighbor!==INVALID){
      if(cellFlags[edge.neighbor*8+2]&PRESSURE_GAUGE)anchors[i]+=w;
      else rows[i].set(edge.neighbor,(rows[i].get(edge.neighbor)||0)+w);
    }
    else if(edge.meta&32)anchors[i]+=w;
  }
  }
  let width=topology.cells.reduce((v,c)=>Math.min(v,c.dx),Infinity),level=graph(rows,anchors,positions,width);
  const levels=[level];
  while(level.components.some(c=>c.length>coarseSize)){
    if(levels.length>=maxLevels)throw new MultigridUnavailableError('Multigrid hierarchy exceeds the configured level budget');
    let groups;
    for(let attempt=0;attempt<32;attempt++){
      width*=2;groups=aggregate(level,width);
      if(groups.children.length<=Math.max(coarseSize,level.count*maximumCoarseRatio))break;
    }
    if(!groups||groups.children.length>=level.count)throw new Error('Multigrid cannot coarsen disconnected fluid components');
    level=coarsen(level,groups,width);levels.push(level);
  }
  const coarse=componentInverse(level),coarseInverse=coarse.values;
  return{levels,coarseInverse,coarseInverseOffsets:coarse.offsets,coarseInverseIndices:coarse.indices,smoothingSteps,diagnostics:{method:'experimental-fixed-symmetric-aggregation-v-cycle',
    transfer:'piecewise-constant-P, summed-R=transpose(P)',coarseOperator:'Galerkin shared-face graph',levelCounts:levels.map(l=>l.count),
    smoothingSteps,maximumCoarseRatio,coarseSolve:coarse.offsets?'FP32-SPD-validated-component-block-inverse':'FP32-SPD-validated-dense-inverse',
    stationary:true,pressureBoundaryLocation:'outlet-face',pressureComponents:constraints.diagnostics,
    connectivityPreserved:true,algebraicComponentCounts:levels.map(l=>l.components.length)}};
}

export function applyMultigridReference(hierarchy,rhs){
  function cycle(index,b){
    const l=hierarchy.levels[index],n=l.count,x=new Float64Array(n);
    if(index===hierarchy.levels.length-1){
      for(let i=0;i<n;i++){
        if(hierarchy.coarseInverseOffsets){for(let e=hierarchy.coarseInverseOffsets[i];e<hierarchy.coarseInverseOffsets[i+1];e++)x[i]+=hierarchy.coarseInverse[e]*b[hierarchy.coarseInverseIndices[e]];}
        else for(let j=0;j<n;j++)x[i]+=hierarchy.coarseInverse[i*n+j]*b[j];
      }
      return x;
    }
    const apply=v=>Float64Array.from({length:n},(_,i)=>{
      let s=l.anchors[i]*v[i];for(let e=l.offsets[i];e<l.offsets[i+1];e++)s+=l.weights[e]*(v[i]-v[l.neighbors[e]]);return s;
    });
    const smooth=()=>{const ax=apply(x);for(let i=0;i<n;i++)x[i]+=l.omega*(b[i]-ax[i])/l.diagonal[i];};
    for(let i=0;i<hierarchy.smoothingSteps;i++)smooth();
    const residual=apply(x),coarse=new Float64Array(hierarchy.levels[index+1].count);
    for(let i=0;i<n;i++)coarse[l.transfer.parents[i]]+=b[i]-residual[i];
    const correction=cycle(index+1,coarse);for(let i=0;i<n;i++)x[i]+=correction[l.transfer.parents[i]];
    for(let i=0;i<hierarchy.smoothingSteps;i++)smooth();return x;
  }
  if(rhs.length!==hierarchy.levels[0].count)throw new Error('Invalid multigrid RHS size');return cycle(0,rhs);
}
