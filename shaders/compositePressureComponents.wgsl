@group(0) @binding(0) var<storage,read> offsets:array<u32>;
@group(0) @binding(1) var<storage,read> indices:array<u32>;
@group(0) @binding(2) var<storage,read> rhs:array<f32>;
@group(0) @binding(3) var<storage,read_write> results:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> pressure:array<f32>;
struct Params { counts:vec4<u32> };
@group(0) @binding(5) var<uniform> params:Params;
var<workgroup> sums:array<vec2<f32>,256>;
var<workgroup> gauge:vec2<f32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid:u32,@builtin(workgroup_id) wid:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>){
  let c=wid.x+wid.y*groups.x;
  if(c+1u>=arrayLength(&offsets)){return;}
  let begin=offsets[c];let end=offsets[c+1u];
  var sum=0.0;var error=0.0;var square=0.0;
  for(var e=begin+lid;e<end;e+=256u){
    let value=rhs[indices[e]];let y=value-error;let next=sum+y;error=(next-sum)-y;sum=next;square+=value*value;
  }
  sums[lid]=vec2<f32>(sum,square);workgroupBarrier();
  for(var stride=128u;stride>0u;stride/=2u){if(lid<stride){sums[lid]+=sums[lid+stride];}workgroupBarrier();}
  if(lid==0u){results[c]=vec4<f32>(sums[0].x,sqrt(max(sums[0].y,0.0)/f32(end-begin)),f32(end-begin),0.0);}
}

@compute @workgroup_size(256)
fn normalizePressure(@builtin(local_invocation_index) lid:u32,@builtin(workgroup_id) wid:vec3<u32>,@builtin(num_workgroups) groups:vec3<u32>){
  let c=wid.x+wid.y*groups.x;if(c+1u>=arrayLength(&offsets)){return;}
  let begin=offsets[c];let end=offsets[c+1u];let n=params.counts.x;
  let compensated=arrayLength(&pressure)>=2u*n;
  if(lid==0u){let row=indices[begin];gauge=vec2<f32>(pressure[row],0.0);if(compensated){gauge.y=pressure[n+row];}}
  workgroupBarrier();
  for(var e=begin+lid;e<end;e+=256u){
    let i=indices[e];let a=pressure[i];let b=-gauge.x;let high=a+b;let v=high-a;
    var low=(a-(high-v))+(b-v);
    if(compensated){low+=pressure[n+i]-gauge.y;}
    let rounded=high+low;pressure[i]=rounded;
    if(compensated){pressure[n+i]=low-(rounded-high);}
  }
}
