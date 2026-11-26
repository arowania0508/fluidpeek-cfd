// Reserved above the Cut-cell wall-moment index (bits 2..30).
export const PRESSURE_GAUGE = 0x80000000;
const INVALID = 0xffffffff;

export function analyzePressureComponents(topology) {
  const {cellCount:n,edgeOffsets,edges}=topology;
  const packed=new Float32Array(topology.edgeBuffer),flags=new Uint32Array(topology.cellBuffer);
  const labels=new Uint32Array(n).fill(INVALID),queue=new Uint32Array(n),components=[];
  for(let start=0;start<n;start++){
    if(labels[start]!==INVALID)continue;
    const id=components.length;let head=0,tail=1,anchor=0,connections=0;
    queue[0]=start;labels[start]=id;
    const members=[];
    while(head<tail){
      const i=queue[head++];members.push(i);
      if(flags[i*8+2]&1)anchor+=1;
      for(let e=edgeOffsets[i];e<edgeOffsets[i+1];e++){
        const w=packed[e*4+2],j=edges[e].neighbor;
        if(!(w>=0&&Number.isFinite(w)))throw new Error(`Invalid pressure conductance at row ${i}, edge ${e}`);
        if(!w)continue;
        if(j===INVALID){if(edges[e].meta&32)anchor+=w;continue;}
        if(j>=n||j===i)throw new Error(`Invalid pressure neighbor at row ${i}, edge ${e}`);
        connections++;
        if(labels[j]===INVALID){labels[j]=id;queue[tail++]=j;}
        else if(labels[j]!==id)throw new Error('Pressure graph has a directed connection between disconnected components');
      }
    }
    members.sort((a,b)=>a-b);
    components.push({id,count:members.length,anchor,anchored:anchor>0,isolated:members.length===1&&connections===0,
      gauge:members[0],members:Uint32Array.from(members)});
  }
  return {labels,components};
}

export function preparePressureComponents(topology) {
  if(topology.pressureComponents)return topology.pressureComponents;
  const {labels,components}=analyzePressureComponents(topology),closed=components.filter(c=>!c.anchored);
  const flags=new Uint32Array(topology.cellBuffer),offsets=new Uint32Array(closed.length+1);
  let count=0;
  for(let i=0;i<closed.length;i++){
    offsets[i]=count;count+=closed[i].count;
    flags[closed[i].gauge*8+2]|=PRESSURE_GAUGE;
  }
  offsets[closed.length]=count;
  const indices=new Uint32Array(count);
  for(let i=0;i<closed.length;i++)indices.set(closed[i].members,offsets[i]);
  const result={labels,components,closed,offsets,indices,diagnostics:{componentCount:components.length,
    closedComponents:closed.length,isolatedFluidCells:closed.filter(c=>c.isolated).length,
    closedFluidCells:count,pressureGaugeRows:closed.length,physicalFluidCells:topology.cellCount,
    physicalConnectionsUnchanged:true,policy:'component-wise-symmetric-pressure-gauge; isolated-fluid-pressure-DOF-excluded'}};
  topology.pressureComponents=result;
  return result;
}

export function pressureComponentLocation(topology,component) {
  const cell=topology.cells[component.gauge],origin=topology.sources?.[0]?.coreOrigin||{x:0,y:0,z:0};
  return {row:component.gauge,block:cell.source?.id||null,level:cell.level??0,
    center:['x','y','z'].map((a,d)=>origin[a]+([cell.i,cell.j,cell.k][d]+.5)*cell.dx)};
}

export class PressureComponentCompatibilityError extends Error {
  constructor(topology,component,{sum,rms,absoluteTolerance,relativeTolerance,dt}) {
    const tolerance=Math.max(absoluteTolerance,relativeTolerance*rms),location=pressureComponentLocation(topology,component);
    super(`Pressure RHS is incompatible in ${component.isolated?'isolated fluid cell':'closed fluid component'} ${component.id}: `+
      `${component.count} cells, row ${location.row}, block ${location.block||'unknown'}, `+
      `center (${location.center.map(v=>v.toPrecision(7)).join(', ')}), RHS sum ${sum.toExponential(6)}, limit ${tolerance.toExponential(6)}. `+
      'Check wall flux, the solid mask and AMR connectivity; no pressure row was silently discarded.');
    this.name='PressureComponentCompatibilityError';this.compositePressureFailure=true;
    this.details={component:component.id,cells:component.count,isolated:component.isolated,...location,sum,rms,tolerance,
      netVolumetricFlux:-sum*dt};
  }
}

export function validatePressureComponentRhs(topology,values,{absoluteTolerance,relativeTolerance,dt=1}={}) {
  if(!Number.isFinite(absoluteTolerance)||absoluteTolerance<0||!Number.isFinite(relativeTolerance)||relativeTolerance<0||!Number.isFinite(dt)||dt<=0)
    throw new Error('Invalid pressure component compatibility tolerances or time step');
  const data=preparePressureComponents(topology);
  if(values.length!==data.closed.length*4)throw new Error('Invalid component RHS audit size');
  for(let i=0;i<data.closed.length;i++){
    const sum=values[i*4],rms=values[i*4+1];
    if(!Number.isFinite(sum)||!Number.isFinite(rms)||rms<0||Math.abs(sum)>Math.max(absoluteTolerance,relativeTolerance*rms))
      throw new PressureComponentCompatibilityError(topology,data.closed[i],{sum,rms,absoluteTolerance,relativeTolerance,dt});
  }
}
