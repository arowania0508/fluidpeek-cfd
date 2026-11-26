struct Params { counts:vec4<u32>, physics:vec4<f32>, flow:vec4<f32>, limits:vec4<f32> };
struct Cell { offset:u32,count:u32,flags:u32,level:u32,diagonal:f32,inverse:f32,volume:f32,dx:f32 };
struct Edge { neighbor:u32,metadata:u32,weight:f32,area:f32 };
struct Partial { boundary:vec4<f32>,momentum:vec4<f32>,turbulence:vec4<f32> };
struct Audit { flags:array<atomic<u32>,16>,padding:array<vec4<u32>,12>,partials:array<Partial> };
struct Wall { info:vec4<u32>,normalArea:vec4<f32>,pointDistance:vec4<f32>,velocity:vec4<f32>,deltaBound:vec4<f32> };
struct WallResult { pressure:vec4<f32>,viscous:vec4<f32>,moment:vec4<f32>,state:vec4<f32> };
struct WallResults { control:vec4<u32>,wall:array<WallResult> };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> cells:array<Cell>;
@group(0) @binding(2) var<storage,read> edges:array<Edge>;
@group(0) @binding(3) var<storage,read> flux:array<f32>;
@group(0) @binding(4) var<storage,read> velocity:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read> scalars:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read> pressure:array<f32>;
@group(0) @binding(7) var<storage,read> nut:array<f32>;
@group(0) @binding(8) var<storage,read_write> audit:Audit;
@group(0) @binding(9) var<storage,read> inputPartials:array<Partial>;
@group(0) @binding(10) var<storage,read_write> outputPartials:array<Partial>;
@group(0) @binding(11) var<storage,read> walls:array<Wall>;
@group(0) @binding(12) var<storage,read> wallResult:WallResults;
var<workgroup> boundarySums:array<vec4<f32>,256>;
var<workgroup> momentumSums:array<vec4<f32>,256>;
var<workgroup> turbulenceSums:array<vec4<f32>,256>;

fn sumGroups(lid:u32){
  workgroupBarrier();
  for(var s=128u;s>0u;s/=2u){
    if(lid<s){boundarySums[lid]+=boundarySums[lid+s];momentumSums[lid]+=momentumSums[lid+s];turbulenceSums[lid]+=turbulenceSums[lid+s];}
    workgroupBarrier();
  }
}
fn maximum(slot:u32,value:f32){atomicMax(&audit.flags[slot],bitcast<u32>(value));}
@compute @workgroup_size(256)
fn cellsAudit(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(local_invocation_index) lid:u32,@builtin(workgroup_id) group:vec3<u32>){
  let id=gid.x;var boundary=vec4<f32>(0.0);var momentum=boundary;var turbulent=boundary;
  if(id<params.counts.x){
    let c=cells[id];let u=velocity[id].xyz;let kw=scalars[id].xy;let p=pressure[id]+pressure[params.counts.x+id];let n=nut[id];
    let valid=all(abs(u)<vec3<f32>(1e30))&&all(abs(kw)<vec2<f32>(1e30))&&abs(p)<1e30&&n>=0.0&&n<1e30&&kw.x>=0.0&&kw.y>0.0;
    if(!valid){atomicOr(&audit.flags[0],1u);}
    if(kw.x>=0.0){atomicMin(&audit.flags[4],bitcast<u32>(kw.x));maximum(5u,kw.x);}
    if(kw.y>0.0){atomicMin(&audit.flags[6],bitcast<u32>(kw.y));maximum(7u,kw.y);}
    maximum(8u,abs(n));maximum(9u,length(u));maximum(10u,abs(p));maximum(11u,length(u)*params.physics.y/c.dx);
    var net=0.0;
    for(var e=c.offset;e<c.offset+c.count;e++){
      let f=flux[e];let edge=edges[e];net+=f;
      if(!(abs(f)<1e30)){atomicOr(&audit.flags[0],2u);}
      if(edge.neighbor==0xffffffffu){
        let kind=(edge.metadata>>3u)&3u;
        if(kind==1u){boundary.x+=max(-f,0.0);boundary.y+=max(f,0.0);boundary.z+=f;}
        else if(kind==2u){maximum(3u,abs(f));}
      }else if(edge.neighbor>id){
        var found=false;let other=cells[edge.neighbor];
        for(var r=other.offset;r<other.offset+other.count;r++){
          if(edges[r].neighbor==id){maximum(2u,abs(f+flux[r]));found=true;break;}
        }
        if(!found){atomicOr(&audit.flags[0],4u);}
      }
    }
    maximum(1u,abs(net)*c.dx/(params.physics.x*c.volume));
    boundary.w=abs(net);momentum=vec4<f32>(params.physics.z*c.volume*u,c.volume);
    turbulent=vec4<f32>(c.volume*kw,c.volume*n,c.volume*p);
  }
  boundarySums[lid]=boundary;momentumSums[lid]=momentum;turbulenceSums[lid]=turbulent;sumGroups(lid);
  if(lid==0u){audit.partials[group.x]=Partial(boundarySums[0],momentumSums[0],turbulenceSums[0]);}
}
@compute @workgroup_size(256)
fn reduce(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(local_invocation_index) lid:u32,@builtin(workgroup_id) group:vec3<u32>){
  var p=Partial(vec4<f32>(0.0),vec4<f32>(0.0),vec4<f32>(0.0));if(gid.x<params.counts.w){p=inputPartials[gid.x];}
  boundarySums[lid]=p.boundary;momentumSums[lid]=p.momentum;turbulenceSums[lid]=p.turbulence;sumGroups(lid);
  if(lid==0u){outputPartials[group.x]=Partial(boundarySums[0],momentumSums[0],turbulenceSums[0]);}
}
@compute @workgroup_size(256)
fn surface(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(local_invocation_index) lid:u32,@builtin(workgroup_id) group:vec3<u32>){
  var value=vec4<f32>(0.0);
  if(gid.x<params.counts.z){
    let w=walls[gid.x];let direction=dot(w.normalArea.xyz,params.flow.xyz);let area=w.normalArea.w;let cp=wallResult.wall[gid.x].pressure.w;
    if(direction>1e-6){value=vec4<f32>(cp*area,area,0.0,0.0);}else if(direction< -1e-6){value=vec4<f32>(0.0,0.0,cp*area,area);}
  }
  boundarySums[lid]=value;momentumSums[lid]=vec4<f32>(0.0);turbulenceSums[lid]=vec4<f32>(0.0);sumGroups(lid);
  if(lid==0u){outputPartials[group.x]=Partial(boundarySums[0],vec4<f32>(0.0),vec4<f32>(0.0));}
}
