struct Partial { pressure:vec4<f32>, viscous:vec4<f32>, moment:vec4<f32> };
@group(0) @binding(0) var<uniform> count:vec4<u32>;
@group(0) @binding(1) var<storage,read> input:array<Partial>;
@group(0) @binding(2) var<storage,read_write> output:array<Partial>;
var<workgroup> ps:array<vec4<f32>,256>;
var<workgroup> vs:array<vec4<f32>,256>;
var<workgroup> ms:array<vec4<f32>,256>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(local_invocation_index) lid:u32,@builtin(workgroup_id) wid:vec3<u32>){
  var p=vec4<f32>(0.0);var v=p;var m=p;
  if(gid.x<count.x){p=input[gid.x].pressure;v=input[gid.x].viscous;m=input[gid.x].moment;}
  ps[lid]=p;vs[lid]=v;ms[lid]=m;workgroupBarrier();
  for(var stride=128u;stride>0u;stride/=2u){
    if(lid<stride){ps[lid]+=ps[lid+stride];vs[lid]+=vs[lid+stride];ms[lid]=vec4<f32>(ms[lid].xyz+ms[lid+stride].xyz,max(ms[lid].w,ms[lid+stride].w));}workgroupBarrier();
  }
  if(lid==0u){output[wid.x].pressure=ps[0];output[wid.x].viscous=vs[0];output[wid.x].moment=ms[0];}
}
