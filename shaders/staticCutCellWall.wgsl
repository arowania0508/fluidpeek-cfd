struct Params { counts: vec4<u32>, physics: vec4<f32>, reference: vec4<f32>, origin: vec4<f32> };
struct Cell { offset:u32, count:u32, flags:u32, level:u32, diagonal:f32, inverse:f32, volume:f32, dx:f32 };
struct Wall { info:vec4<u32>, normalArea:vec4<f32>, pointDistance:vec4<f32>, velocity:vec4<f32>, deltaBound:vec4<f32> };
struct Support { cell:u32, derivative:f32, padding:vec2<u32> };
struct WallResult { pressure:vec4<f32>, viscous:vec4<f32>, moment:vec4<f32>, state:vec4<f32> };
struct Results { courant:atomic<u32>, bad:atomic<u32>, padding:vec2<u32>, wall:array<WallResult> };
struct Partial { pressure:vec4<f32>, viscous:vec4<f32>, moment:vec4<f32> };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> cells:array<Cell>;
@group(0) @binding(2) var<storage,read> offsets:array<u32>;
@group(0) @binding(3) var<storage,read> walls:array<Wall>;
@group(0) @binding(4) var<storage,read> support:array<Support>;
@group(0) @binding(5) var<storage,read_write> velocity:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read> pressure:array<f32>;
@group(0) @binding(7) var<storage,read> pressureGradient:array<vec4<f32>>;
@group(0) @binding(8) var<storage,read_write> result:Results;
@group(0) @binding(9) var<storage,read> oldVelocity:array<vec4<f32>>;
@group(0) @binding(10) var<storage,read_write> partials:array<Partial>;
@group(0) @binding(11) var<storage,read> bulkForce:array<vec4<f32>>;

fn uPlus(y:f32)->f32 {
  if(y<=11.5301074023){return y;}
  return log(9.8*y)/0.41;
}
fn friction(speed:f32,distance:f32,nu:f32)->f32 {
  if(speed<=1e-20){return 0.0;}
  var lo=0.0;var hi=max(speed,sqrt(nu*speed/distance));
  for(var i=0u;i<28u;i++){
    let u=0.5*(lo+hi);
    if(u*uPlus(distance*u/nu)<speed){lo=u;}else{hi=u;}
  }
  return 0.5*(lo+hi);
}

@compute @workgroup_size(256)
fn evaluate(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  let nu=params.physics.y;let rho=params.physics.z;
  var rate=0.0;
  for(var k=offsets[id];k<offsets[id+1u];k++){
    let wall=walls[k];let n=wall.normalArea.xyz;let area=wall.normalArea.w;
    var derivative=vec3<f32>(0.0);
    for(var s=wall.info.z;s<wall.info.z+wall.info.w;s++){
      derivative+=support[s].derivative*(velocity[support[s].cell].xyz-wall.velocity.xyz);
    }
    let normal=dot(derivative,n);let tangent=derivative-normal*n;
    let relative=velocity[wall.info.y].xyz-wall.velocity.xyz;
    let sampledTangent=relative-n*dot(relative,n);let sampledSpeed=length(sampledTangent);
    var shear=nu*tangent;var utau=sqrt(length(shear));
    var wallRate=4.0*nu*area*wall.deltaBound.w;
    if(params.counts.z==1u){
      utau=friction(sampledSpeed,wall.pointDistance.w,nu);
      shear=sampledTangent*(utau*utau/max(sampledSpeed,1e-30));
      wallRate+=4.0*area*utau*utau/max(sampledSpeed,1e-30);
    }
    let p=(pressure[id]-params.physics.w)+pressure[params.counts.x+id]+dot(pressureGradient[id].xyz,wall.deltaBound.xyz);
    let fp=rho*area*p*n;
    let fv=rho*area*(shear+2.0*nu*normal*n);
    let moment=cross(wall.pointDistance.xyz-params.origin.xyz,fp+fv);
    result.wall[k].pressure=vec4<f32>(fp,2.0*p/(params.reference.x*params.reference.x));
    result.wall[k].viscous=vec4<f32>(fv,wall.pointDistance.w*utau/nu);
    result.wall[k].moment=vec4<f32>(moment,area);
    result.wall[k].state=vec4<f32>(dot(relative,n),wallRate,0.0,length(shear));
    rate+=wallRate;
    if(!all(abs(fp)<vec3<f32>(1e30))||!all(abs(fv)<vec3<f32>(1e30))){atomicStore(&result.bad,1u);}
  }
  let courant=params.physics.x*rate/cells[id].volume;
  if(!(courant>=0.0)||courant>1e30){atomicStore(&result.bad,1u);return;}
  atomicMax(&result.courant,bitcast<u32>(courant));
}

fn viscousForce(id:u32)->vec3<f32>{
  var force=vec3<f32>(0.0);
  for(var k=offsets[id];k<offsets[id+1u];k++){force+=result.wall[k].viscous.xyz;}
  return force;
}
@compute @workgroup_size(256)
fn control(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  var rate=bulkForce[id].w;
  for(var k=offsets[id];k<offsets[id+1u];k++){rate+=result.wall[k].state.y;}
  let courant=params.physics.x*rate/cells[id].volume;
  if(!(courant>=0.0)||courant>1e30||!all(abs(bulkForce[id].xyz)<vec3<f32>(1e30))){atomicStore(&result.bad,1u);return;}
  atomicMax(&result.courant,bitcast<u32>(courant));
}
@compute @workgroup_size(256)
fn euler(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  // Pressure is applied by the composite projector, never by this boundary operator.
  velocity[id]=vec4<f32>(velocity[id].xyz+params.physics.x*(bulkForce[id].xyz-viscousForce(id)/params.physics.z)/cells[id].volume,0.0);
}
@compute @workgroup_size(256)
fn heun(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  velocity[id]=vec4<f32>(0.5*(oldVelocity[id].xyz+velocity[id].xyz+params.physics.x*(bulkForce[id].xyz-viscousForce(id)/params.physics.z)/cells[id].volume),0.0);
}

var<workgroup> pressureSums:array<vec4<f32>,256>;
var<workgroup> viscousSums:array<vec4<f32>,256>;
var<workgroup> momentSums:array<vec4<f32>,256>;
@compute @workgroup_size(256)
fn reduce(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(local_invocation_index) lid:u32,@builtin(workgroup_id) wid:vec3<u32>){
  var p=vec4<f32>(0.0);var v=p;var m=p;
  if(gid.x<params.counts.y){
    let r=result.wall[gid.x];p=vec4<f32>(r.pressure.xyz,r.moment.w);v=vec4<f32>(r.viscous.xyz,r.moment.w*r.pressure.w);m=vec4<f32>(r.moment.xyz,r.viscous.w);
  }
  pressureSums[lid]=p;viscousSums[lid]=v;momentSums[lid]=m;workgroupBarrier();
  for(var stride=128u;stride>0u;stride/=2u){
    if(lid<stride){pressureSums[lid]+=pressureSums[lid+stride];viscousSums[lid]+=viscousSums[lid+stride];momentSums[lid]=vec4<f32>(momentSums[lid].xyz+momentSums[lid+stride].xyz,max(momentSums[lid].w,momentSums[lid+stride].w));}
    workgroupBarrier();
  }
  if(lid==0u){partials[wid.x].pressure=pressureSums[0];partials[wid.x].viscous=viscousSums[0];partials[wid.x].moment=momentSums[0];}
}
