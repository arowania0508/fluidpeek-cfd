// Experimental variants reuse existing kernels; template drift fails closed.
function replace(source,before,after){
  if(source.split(before).length!==2)throw new Error('Cut-cell shader template changed: '+before.slice(0,70));
  return source.replace(before,after);
}
// SDF and Cut-cell share the same pressure arithmetic, not boundary geometry.
export function compositePressureShader(name,source){return staticCutCellShader(name,source,{pressureOnly:true});}
export function staticCutCellShader(name,source,{sparseWallMoments=false,pressureOnly=false}={}){
  source=source.replace(/\r\n/g,'\n');
  if(!pressureOnly&&name==='nonOrthogonalRhs')return replace(source,'edge.neighbor != 0xffffffffu && cells[edge.neighbor].level != cell.level','edge.neighbor != 0xffffffffu');
  if(!pressureOnly&&name==='projectMomentum'){
    source=replace(source,'axis: u32) -> f32','axis: u32, e: u32) -> f32');
    source=replace(source,`  var face = positions[left].xyz;
  if (b.dx < a.dx) { face = positions[right].xyz; }`,`  let face = positions[params.counts.x + e].xyz;`);
    source=replace(source,'return (b.dx * pa + a.dx * pb) / (a.dx + b.dx);',`let daxis = abs(face[axis] - positions[left][axis]);
  let dbaxis = abs(face[axis] - positions[right][axis]);
  return (dbaxis * pa + daxis * pb) / max(daxis + dbaxis, 1e-20);`);
    source=replace(source,'sharedFacePressure(id, edge.neighbor, axis)','sharedFacePressure(id, edge.neighbor, axis, e)');
    source=replace(source,'  velocity[id] = vec4<f32>',`  let wall = params.counts.x + params.counts.y + 3u * ${sparseWallMoments?'((cells[id].flags & 0x7fffffffu) >> 2u)':'id'};
  let g = gradient[id].xyz;
  impulse -= vec3<f32>(dot(positions[wall].xyz,g),dot(positions[wall+1u].xyz,g),dot(positions[wall+2u].xyz,g));
  velocity[id] = vec4<f32>`);
    const begin=source.indexOf('fn sharedFacePressure('),end=source.indexOf('@compute',begin);
    if(begin<0||end<0)throw new Error('Cut-cell shared pressure template changed');
    source=source.slice(0,begin)+`fn sharedFacePressure(id: u32, neighbor: u32, axis: u32, e: u32) -> f32 {
  let left=min(id,neighbor); let right=max(id,neighbor);
  let face=positions[params.counts.x+e].xyz;
  var da=face-positions[left].xyz; var db=face-positions[right].xyz;
  let la=abs(da[axis]); let lb=abs(db[axis]); da[axis]=0.0; db[axis]=0.0;
  let delta=(la*pressureDifference(right,left)+lb*dot(gradient[left].xyz,da)+la*dot(gradient[right].xyz,db))/max(la+lb,1e-20);
  return select(delta-pressureDifference(right,left),delta,id==left);
}

`+source.slice(end);
    source=replace(source,'edge.weight * (neighborPressure - pressure[id])','edge.weight * pressureDifference(edge.neighbor,id)');
    source=replace(source,'edge.area * (pf - pressure[id])','edge.area * pf');
  }
  if(pressureOnly&&name==='gather')source=replace(source,'  leafPressure[leaf] = localPressure[local];',`  let count=arrayLength(&leafVelocity);
  let incoming=localPressure[local];
  if(arrayLength(&leafPressure)>=2u*count && leafPressure[leaf]!=incoming){leafPressure[count+leaf]=0.0;}
  leafPressure[leaf]=incoming;`);
  if(pressureOnly&&name==='projectVelocity')source=replace(source,'(neighborPressure - centerPressure)','pressureDifference(edge.neighbor,id)');
  if(pressureOnly&&name==='projectMomentum'){
    const begin=source.indexOf('fn sharedFacePressure('),end=source.indexOf('@compute',begin);
    if(begin<0||end<0)throw new Error('Composite shared pressure template changed');
    source=source.slice(0,begin)+`fn sharedFacePressure(id: u32,neighbor: u32,axis: u32) -> f32 {
  let left=min(id,neighbor);let right=max(id,neighbor);let a=cells[left];let b=cells[right];
  var face=positions[left].xyz;if(b.dx<a.dx){face=positions[right].xyz;}
  var da=face-positions[left].xyz;var db=face-positions[right].xyz;da[axis]=0.0;db[axis]=0.0;
  let delta=(b.dx*dot(gradient[left].xyz,da)+a.dx*(pressureDifference(right,left)+dot(gradient[right].xyz,db)))/(a.dx+b.dx);
  return select(delta-pressureDifference(right,left),delta,id==left);
}

`+source.slice(end);
    source=replace(source,'var pf = 0.0;','var pf = -pressureDifference(id,0xffffffffu);');
    source=replace(source,'edge.weight * (neighborPressure - pressure[id])','edge.weight * pressureDifference(edge.neighbor,id)');
    source=replace(source,'edge.area * (pf - pressure[id])','edge.area * pf');
  }
  if(name==='pressureGradient')source=replace(source,'(pressure[edges[e].neighbor] - pressure[id])','pressureDifference(edges[e].neighbor,id)');
  if(name==='nonOrthogonalResidual'){
    if(!pressureOnly)source=replace(source,'if (params.numbers.z > 0.5 && cells[edge.neighbor].level != cell.level)','if (params.numbers.z > 0.5 && edge.conductance > 0.0)');
    source=replace(source,'(pressure[id] - pressure[edge.neighbor])','pressureDifference(id,edge.neighbor)');
    source=replace(source,'edge.conductance * pressure[id]','edge.conductance * (pressure[id]+pressure[params.counts.x+id])');
    source=replace(source,'var value = -baseRhs[id];','var value = vec2<f32>(-baseRhs[id],0.0);');
    source=replace(source,'value += edge.conductance * (pressure[id]+pressure[params.counts.x+id]);','value = addProduct(value,edge.conductance,pressurePair(id,0xffffffffu));');
    source=replace(source,'value += edge.conductance * pressureDifference(id,edge.neighbor);','value = addProduct(value,edge.conductance,pressurePair(id,edge.neighbor));');
    source=replace(source,'value += edge.conductance * dot(0.5 * (gradient[id].xyz + gradient[edge.neighbor].xyz), tangent);','value = addProduct(value,edge.conductance,vec2<f32>(dot(0.5 * (gradient[id].xyz + gradient[edge.neighbor].xyz), tangent),0.0));');
    source=replace(source,'residual[id] = value;','residual[id] = value.x+value.y;');
  }
  if(name==='pcgInit'){
    source=replace(source,'pressure[id] = 0.0;','pressure[id] = 0.0; pressure[params.counts.x+id] = 0.0;');
    source=replace(source,'var ax = cell.diagonal * center;','var ax = 0.0;');
    source=replace(source,'ax -= edge.conductance * pressure[edge.neighbor];','ax += edge.conductance * pressureDifference(id,edge.neighbor);');
    source=replace(source,`      ax += edge.conductance * pressureDifference(id,edge.neighbor);
    }`,`      ax += edge.conductance * pressureDifference(id,edge.neighbor);
    } else if ((edge.metadata & 32u) != 0u) {
      ax += edge.conductance * (pressure[id]+pressure[params.counts.x+id]);
    }`);
    source=replace(source,'var ax = 0.0;','var ax = vec2<f32>(0.0);');
    source=replace(source,'ax += edge.conductance * pressureDifference(id,edge.neighbor);','ax = addProduct(ax,edge.conductance,pressurePair(id,edge.neighbor));');
    source=replace(source,'ax += edge.conductance * (pressure[id]+pressure[params.counts.x+id]);','ax = addProduct(ax,edge.conductance,pressurePair(id,0xffffffffu));');
    source=replace(source,'let r = rhs[id] - ax;','let difference=twoSum(rhs[id],-ax.x); let r = difference.x+(difference.y-ax.y);');
  }
  if(name==='applyMatrix'){
    source=replace(source,'var value = cell.diagonal * xField[id];','var value = 0.0;');
    source=replace(source,`      value -= edge.conductance * xField[edge.neighbor];
    }`,`      value += edge.conductance * (xField[id]-xField[edge.neighbor]);
    } else if ((edge.metadata & 32u) != 0u) {
      value += edge.conductance * xField[id];
    }`);
  }
  if(name==='applyMatrixReduce'){
    source=replace(source,'var ax = cell.diagonal * x;','var ax = 0.0;');
    source=replace(source,'if (edge.neighbor != 0xffffffffu && edge.weight > 0.0) { ax -= edge.weight * direction[edge.neighbor]; }',
      'if (edge.neighbor != 0xffffffffu && edge.weight > 0.0) { ax += edge.weight * (x-direction[edge.neighbor]); } else if ((edge.metadata & 32u) != 0u) { ax += edge.weight * x; }');
  }
  if(name==='pcgUpdate'||name==='pcgUpdateReduce'){
    // A low part in the same storage binding avoids losing small pressure updates.
    source=replace(source,'pressure[id] = 0.0;','pressure[id] = 0.0; pressure[params.counts.x+id] = 0.0;');
    source=replace(source,'pressure[id] += state.scalars.x * direction[id];',`let increment=state.scalars.x*direction[id];
      let old=pressure[id]; let sum=old+increment; let v=sum-old;
      let error=(old-(sum-v))+(increment-v)+pressure[params.counts.x+id]+productError(state.scalars.x,direction[id],increment);
      let high=sum+error;
      pressure[id]=high; pressure[params.counts.x+id]=error-(high-sum);`);
  }
  if(['pcgInit','pressureGradient','nonOrthogonalResidual','projectMomentum','pcgUpdate','pcgUpdateReduce'].includes(name)||(pressureOnly&&name==='projectVelocity'))source+=`
fn pressureDifference(a: u32,b: u32) -> f32 {
  let pair=pressurePair(a,b); return pair.x+pair.y;
}
fn pressurePair(a: u32,b: u32) -> vec2<f32> {
  if(a==0xffffffffu){return vec2<f32>(-pressure[b],-pressure[params.counts.x+b]);}
  if(b==0xffffffffu){return vec2<f32>(pressure[a],pressure[params.counts.x+a]);}
  let difference=twoSum(pressure[a],-pressure[b]);
  return twoSum(difference.x,difference.y+(pressure[params.counts.x+a]-pressure[params.counts.x+b]));
}
fn twoSum(a: f32,b: f32) -> vec2<f32> {
  let sum=a+b; let v=sum-a;
  return vec2<f32>(sum,(a-(sum-v))+(b-v));
}
fn addProduct(accumulator: vec2<f32>,coefficient: f32,value: vec2<f32>) -> vec2<f32> {
  let product=coefficient*value.x;
  let error=productError(coefficient,value.x,product)+coefficient*value.y;
  let sum=twoSum(accumulator.x,product);
  return twoSum(sum.x,sum.y+accumulator.y+error);
}
// Recover the rounded product's mantissa error without floating-point contraction.
fn productError(a: f32,b: f32,product: f32) -> f32 {
  let ua=bitcast<u32>(a); let ub=bitcast<u32>(b); let up=bitcast<u32>(product);
  let ea=(ua>>23u)&255u; let eb=(ub>>23u)&255u; let ep=(up>>23u)&255u;
  if(ea==0u||eb==0u||ep==0u||ea==255u||eb==255u||ep==255u){return 0.0;}
  let shift=i32(ep)-i32(ea)-i32(eb)+150;
  if(shift<1||shift>31){return 0.0;}
  let ma=(ua&0x7fffffu)|0x800000u; let mb=(ub&0x7fffffu)|0x800000u;
  let mp=(up&0x7fffffu)|0x800000u;
  let bottom=(ma&65535u)*(mb&65535u);
  let middle=(bottom>>16u)+(ma>>16u)*(mb&65535u)+(mb>>16u)*(ma&65535u);
  let high=(ma>>16u)*(mb>>16u)+(middle>>16u);
  let low=(bottom&65535u)|(middle<<16u);
  let roundedHigh=mp>>u32(32-shift); let roundedLow=mp<<u32(shift);
  let positive=high>roundedHigh||(high==roundedHigh&&low>=roundedLow);
  let magnitude=select(roundedLow-low,low-roundedLow,positive);
  let sign=select(-1.0,1.0,positive)*select(1.0,-1.0,((ua^ub)&0x80000000u)!=0u);
  return sign*f32(magnitude)*exp2(f32(i32(ea)+i32(eb)-300));
}
`;
  if(name==='muscl'){
    const begin=source.indexOf('fn facePosition('),end=source.indexOf('\nfn inlet(',begin);
    if(begin<0||end<0)throw new Error('Cut-cell MUSCL face template changed');
    source=source.slice(0,begin)+`fn facePosition(id: u32, edge: Edge, e: u32) -> vec3<f32> {
  return positions[params.counts.x + e].xyz;
}
`+source.slice(end);
    source=replace(source,'facePosition(id, edge) - positions[id].xyz','facePosition(id, edge, e) - positions[id].xyz');
    source=replace(source,'fn transportedValue(id: u32, edge: Edge, flux: f32)','fn transportedValue(id: u32, edge: Edge, flux: f32, e: u32)');
    source=replace(source,'facePosition(id, edge) - positions[donor].xyz','facePosition(id, edge, e) - positions[donor].xyz');
    source=replace(source,'transportedValue(id, edges[e], flux)','transportedValue(id, edges[e], flux, e)');
  }
  return source;
}
