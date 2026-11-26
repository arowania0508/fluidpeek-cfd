struct Params { counts:vec4<u32>, physics:vec4<f32>, inflow:vec4<f32> };
struct Cell { offset:u32,count:u32,flags:u32,level:u32,diagonal:f32,inverse:f32,volume:f32,dx:f32 };
struct Edge { neighbor:u32,metadata:u32,weight:f32,area:f32 };
struct Wall { info:vec4<u32>, normalArea:vec4<f32>, pointDistance:vec4<f32>, velocity:vec4<f32>, deltaBound:vec4<f32> };
struct Support { cell:u32,derivative:f32,padding:vec2<u32> };
struct Control { courant:atomic<u32>,bad:atomic<u32>,padding:vec2<u32> };
// SST_CLOSURE_LIBRARY
// SST_WALL_LAW_LIBRARY
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> cells:array<Cell>;
@group(0) @binding(2) var<storage,read> edges:array<Edge>;
@group(0) @binding(3) var<storage,read> positions:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read> weights:array<f32>;
@group(0) @binding(5) var<storage,read> state:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> gradients:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> closures:array<Closure>;
@group(0) @binding(8) var<storage,read> velocityGradient:array<vec4<f32>>;
@group(0) @binding(9) var<storage,read> metrics:array<vec4<f32>>;
@group(0) @binding(10) var<storage,read> projectedFlux:array<f32>;
@group(0) @binding(11) var<storage,read_write> faces:array<vec4<f32>>;
@group(0) @binding(12) var<storage,read_write> rates:array<vec4<f32>>;
@group(0) @binding(13) var<storage,read_write> control:Control;
@group(0) @binding(14) var<storage,read> wallOffsets:array<u32>;
@group(0) @binding(15) var<storage,read> walls:array<Wall>;
@group(0) @binding(16) var<storage,read> support:array<Support>;
@group(0) @binding(17) var<storage,read_write> wallRates:array<vec4<f32>>;
@group(0) @binding(18) var<storage,read_write> output:array<vec4<f32>>;
@group(0) @binding(19) var<storage,read> oldState:array<vec4<f32>>;
@group(0) @binding(20) var<storage,read_write> eddyViscosity:array<f32>;
@group(0) @binding(21) var<storage,read> velocity:array<vec4<f32>>;
@group(0) @binding(22) var<storage,read_write> wallFunctionData:array<vec4<f32>>;

@compute @workgroup_size(256)
fn wallFunction(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  var area=0.0;var omega=0.0;var production=0.0;var positiveShear=0.0;
  for(var i=wallOffsets[id];i<wallOffsets[id+1u];i++){
    let w=walls[i];let n=w.normalArea.xyz;let a=w.normalArea.w;let y=w.pointDistance.w;
    let relative=velocity[w.info.y].xyz-w.velocity.xyz;let speed=length(relative-dot(relative,n)*n);
    // The momentum wall law still uses its own physical fluid probe distance.
    // This table stores the SST first-point distance and scalar sample id.
    let scalarSample=w.info.x;
    let utau=friction(speed,w.deltaBound.x,params.physics.y);
    let root=sqrt(state[scalarSample].x);
    let viscous=6.0*params.physics.y/(0.075*y*y);let logarithmic=root/(0.5477225575*0.41*y);
    let high=max(viscous,logarithmic);let low=min(viscous,logarithmic);
    omega+=a*high*sqrt(1.0+(low/high)*(low/high));
    production+=a*utau*utau*0.5477225575*root/(0.41*y);
    positiveShear+=a*utau*utau;area+=a;
  }
  var q=state[id];
  if(area>0.0){q.y=omega/area;production/=area;positiveShear/=area;}
  output[id]=q;wallFunctionData[id]=vec4<f32>(q.y,production,area,positiveShear);
  if(!positive(q.xy)||!finite2(vec2<f32>(production,positiveShear))){atomicStore(&control.bad,1u);}
}

fn finite2(q:vec2<f32>)->bool { return all(abs(q)<vec2<f32>(1e30)); }
fn positive(q:vec2<f32>)->bool { return q.x>=0.0 && q.y>0.0 && finite2(q); }
fn externalValue(id:u32,flux:f32)->vec2<f32> {
  if(flux<0.0){return params.inflow.xy;}return state[id].xy;
}

@compute @workgroup_size(256)
fn gradient(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  var gk=vec3<f32>(0.0);var gw=gk;var lo=state[id].xy;var hi=lo;
  for(var e=cells[id].offset;e<cells[id].offset+cells[id].count;e++){
    let n=edges[e].neighbor;
    if(n==0xffffffffu){continue;}
    let delta=state[n].xy-state[id].xy;let w=vec3<f32>(weights[e*3u],weights[e*3u+1u],weights[e*3u+2u]);
    gk+=w*delta.x;gw+=w*delta.y;lo=min(lo,state[n].xy);hi=max(hi,state[n].xy);
  }
  if(params.counts.z==0u){
    for(var i=wallOffsets[id];i<wallOffsets[id+1u];i++){
      let y=walls[i].pointDistance.w;let q=vec2<f32>(0.0,60.0*params.physics.y/(0.075*y*y));
      let j=3u*(params.counts.y+i);let w=vec3<f32>(weights[j],weights[j+1u],weights[j+2u]);
      gk+=w*(q.x-state[id].x);gw+=w*(q.y-state[id].y);lo=min(lo,q);hi=max(hi,q);
    }
  }
  var theta=vec2<f32>(1.0);
  for(var e=cells[id].offset;e<cells[id].offset+cells[id].count;e++){
    if(edges[e].area<=0.0){continue;}
    let delta=positions[params.counts.x+e].xyz-positions[id].xyz;
    let change=vec2<f32>(dot(gk,delta),dot(gw,delta));
    for(var a=0u;a<2u;a++){
      if(change[a]>1e-25){theta[a]=min(theta[a],(hi[a]-state[id][a])/change[a]);}
      if(change[a]< -1e-25){theta[a]=min(theta[a],(lo[a]-state[id][a])/change[a]);}
    }
  }
  gradients[id*2u]=vec4<f32>(gk,clamp(theta.x,0.0,1.0));
  gradients[id*2u+1u]=vec4<f32>(gw,clamp(theta.y,0.0,1.0));
}

@compute @workgroup_size(256)
fn evaluate(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  let kw=state[id].xy;
  let q=Input(vec4<f32>(kw,metrics[id].x,params.physics.y),velocityGradient[3u*id],velocityGradient[3u*id+1u],velocityGradient[3u*id+2u],gradients[2u*id],gradients[2u*id+1u]);
  if(!valid(q,kw)){atomicStore(&control.bad,1u);return;}
  var r=closure(q,kw);
  if(params.counts.z==1u&&wallFunctionData[id].z>0.0){
    let production=min(wallFunctionData[id].y,0.9*kw.x*kw.y);
    var omegaProduction=0.0;
    if(r.viscosity.x>0.0){omegaProduction=r.coefficients.w*production/r.viscosity.x;}
    else if(wallFunctionData[id].w>0.0){omegaProduction=r.coefficients.w*0.9*kw.y*max(0.31*kw.y,r.viscosity.w*r.viscosity.z)/0.31;}
    r.rates=vec4<f32>(production,omegaProduction,production-0.09*kw.x*kw.y,omegaProduction-r.coefficients.z*kw.y*kw.y+r.extra.x);
  }
  closures[id]=r;eddyViscosity[id]=r.viscosity.x;
  if(!finite(r)){atomicStore(&control.bad,1u);}
}

fn faceState(donor:u32,e:u32)->vec2<f32>{
  let delta=positions[params.counts.x+e].xyz-positions[donor].xyz;
  let gk=gradients[2u*donor];let gw=gradients[2u*donor+1u];
  return state[donor].xy+vec2<f32>(gk.w*dot(gk.xyz,delta),gw.w*dot(gw.xyz,delta));
}

@compute @workgroup_size(256)
fn faceTransport(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  for(var e=cells[id].offset;e<cells[id].offset+cells[id].count;e++){
    let edge=edges[e];let f=projectedFlux[e];var flux=vec2<f32>(0.0);var diffusionRate=0.0;
    if(edge.area>0.0){
      if(edge.neighbor==0xffffffffu){
        flux=f*externalValue(id,f);
        // Prescribed inflow, zero-normal-gradient outflow; the same open area
        // and physical face distance are used by the pressure graph.
        if(f<0.0){
          let axis=edge.metadata&3u;
          let length=abs(positions[params.counts.x+e][axis]-positions[id][axis]);
          let d=params.physics.y+closures[id].coefficients.xy*closures[id].viscosity.x;
          let conductance=d*edge.area/length;
          flux-=conductance*(params.inflow.xy-state[id].xy);diffusionRate=max(conductance.x,conductance.y);
        }
      }else{
        // Canonical evaluation gives identical opposing subface fluxes,
        // including nonorthogonal/tangential gradient corrections.
        let left=min(id,edge.neighbor);let right=max(id,edge.neighbor);let axis=edge.metadata&3u;
        let delta=positions[right].xyz-positions[left].xyz;let distance=delta[axis];
        let sign=select(-1.0,1.0,(edge.metadata&4u)!=0u);let canonical=f*sign;
        let donor=select(right,left,canonical*distance>=0.0);
        flux=f*faceState(donor,e);
        let la=abs(positions[params.counts.x+e][axis]-positions[left][axis]);
        let lb=abs(positions[params.counts.x+e][axis]-positions[right][axis]);
        let dl=params.physics.y+closures[left].coefficients.xy*closures[left].viscosity.x;
        let dr=params.physics.y+closures[right].coefficients.xy*closures[right].viscosity.x;
        let d=(la+lb)/(la/dl+lb/dr);
        var tangent=delta;tangent[axis]=0.0;
        let gk=.5*(gradients[left*2u].xyz+gradients[right*2u].xyz);
        let gw=.5*(gradients[left*2u+1u].xyz+gradients[right*2u+1u].xyz);
        let derivative=(state[right].xy-state[left].xy-vec2<f32>(dot(gk,tangent),dot(gw,tangent)))/distance;
        flux-=sign*edge.area*d*derivative;
        diffusionRate=max(d.x,d.y)*edge.area/abs(distance);
      }
    }
    faces[e]=vec4<f32>(flux,max(f,0.0),diffusionRate);
  }
}

@compute @workgroup_size(256)
fn wallBoundary(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  if(params.counts.z==1u){wallRates[id]=vec4<f32>(0.0);return;}
  var rate=vec2<f32>(0.0);var bound=0.0;
  for(var i=wallOffsets[id];i<wallOffsets[id+1u];i++){
    let w=walls[i];let y=w.pointDistance.w;
    let prescribed=vec2<f32>(0.0,60.0*params.physics.y/(0.075*y*y));
    var derivative=vec2<f32>(0.0);
    for(var j=w.info.z;j<w.info.z+w.info.w;j++){derivative+=support[j].derivative*(state[support[j].cell].xy-prescribed);}
    // nu_t=0 at a resolved stationary wall; no scalar advective wall flux.
    rate-=params.physics.y*w.normalArea.w*derivative;
    bound+=params.physics.y*w.normalArea.w*w.deltaBound.w;
  }
  wallRates[id]=vec4<f32>(rate,bound,0.0);
}

@compute @workgroup_size(256)
fn derivative(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  var flux=vec2<f32>(0.0);var rate=wallRates[id].z;
  for(var e=cells[id].offset;e<cells[id].offset+cells[id].count;e++){
    flux+=faces[e].xy;rate+=2.0*faces[e].z+2.0*faces[e].w;
  }
  var rhs=(wallRates[id].xy-flux)/cells[id].volume+closures[id].rates.zw;
  var constrainedOmegaSource=0.0;
  if(params.counts.z==1u&&wallFunctionData[id].z>0.0){constrainedOmegaSource=-rhs.y;rhs.y=0.0;}
  rates[id]=vec4<f32>(rhs,constrainedOmegaSource,0.0);
  let kw=state[id].xy;
  // Source destruction and the actual signed reconstructed residual determine
  // subcycling. A later invalid SSPRK stage rejects the entire transaction.
  var restriction=rate/cells[id].volume;
  restriction=max(restriction,max(0.0,-rhs.y)/kw.y);
  if(kw.x>0.0){restriction=max(restriction,max(0.0,-rhs.x)/kw.x);}
  let courant=params.physics.x*restriction;
  if(!finite2(rhs)||!(courant>=0.0)||courant>1e30){atomicStore(&control.bad,1u);return;}
  atomicMax(&control.courant,bitcast<u32>(courant));
}

@compute @workgroup_size(256)
fn euler(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  let q=state[id].xy+params.physics.x*rates[id].xy;
  if(!positive(q)){atomicStore(&control.bad,1u);output[id]=state[id];return;}
  output[id]=vec4<f32>(q,0.0,0.0);
}
@compute @workgroup_size(256)
fn heun(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  var q=.5*(oldState[id].xy+state[id].xy+params.physics.x*rates[id].xy);
  if(params.counts.z==1u&&wallFunctionData[id].z>0.0){q.y=state[id].y;}
  if(!positive(q)){atomicStore(&control.bad,1u);output[id]=oldState[id];return;}
  output[id]=vec4<f32>(q,0.0,0.0);
}
