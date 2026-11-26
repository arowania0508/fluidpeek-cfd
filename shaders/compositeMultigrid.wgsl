struct Params { counts:vec4<u32>, numbers:vec4<f32> };
struct Node { offset:u32, count:u32, inverse:f32, anchor:f32 };
struct Edge { neighbor:u32, weight:f32 };
struct PcgState { scalars:vec4<f32>, tolerances:vec4<f32>, counters:vec4<u32> };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> nodes:array<Node>;
@group(0) @binding(2) var<storage,read> edges:array<Edge>;
@group(0) @binding(3) var<storage,read> rhs:array<f32>;
@group(0) @binding(4) var<storage,read> input:array<f32>;
@group(0) @binding(5) var<storage,read_write> output:array<f32>;
@group(0) @binding(6) var<storage,read> state:PcgState;
@group(0) @binding(7) var<storage,read> offsets:array<u32>;
@group(0) @binding(8) var<storage,read> children:array<u32>;
@group(0) @binding(9) var<storage,read> parents:array<u32>;
@group(0) @binding(10) var<storage,read> coarse:array<f32>;
@group(0) @binding(11) var<storage,read> inverse:array<f32>;
@group(0) @binding(12) var<storage,read> inverseRows:array<u32>;
@group(0) @binding(13) var<storage,read> inverseColumns:array<u32>;

fn ax(i:u32)->f32 {
  let node=nodes[i];let x=input[i];var sum=node.anchor*x;
  for(var e=node.offset;e<node.offset+node.count;e++){sum+=edges[e].weight*(x-input[edges[e].neighbor]);}
  return sum;
}
@compute @workgroup_size(256)
fn reset(@builtin(global_invocation_id) gid:vec3<u32>){
  if(gid.x<params.counts.x&&state.counters.w!=0u){output[gid.x]=0.0;}
}
@compute @workgroup_size(256)
fn jacobiSweep(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;if(i>=params.counts.x||state.counters.w==0u){return;}
  output[i]=input[i]+params.numbers.x*nodes[i].inverse*(rhs[i]-ax(i));
}
@compute @workgroup_size(256)
fn residual(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;if(i<params.counts.x&&state.counters.w!=0u){output[i]=rhs[i]-ax(i);}
}
@compute @workgroup_size(256)
fn restrictResidual(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;if(i>=params.counts.y||state.counters.w==0u){return;}var sum=0.0;
  for(var j=offsets[i];j<offsets[i+1u];j++){sum+=input[children[j]];}
  output[i]=sum;
}
@compute @workgroup_size(256)
fn prolong(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;if(i<params.counts.x&&state.counters.w!=0u){output[i]=input[i]+coarse[parents[i]];}
}
@compute @workgroup_size(256)
fn solveCoarse(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;if(i>=params.counts.x||state.counters.w==0u){return;}var sum=0.0;
  if(params.counts.z!=0u){
    for(var e=inverseRows[i];e<inverseRows[i+1u];e++){sum+=inverse[e]*rhs[inverseColumns[e]];}
  }else{
    for(var j=0u;j<params.counts.x;j++){sum+=inverse[i*params.counts.x+j]*rhs[j];}
  }
  output[i]=sum;
}
@compute @workgroup_size(256)
fn copy(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;if(i<params.counts.x&&state.counters.w!=0u){output[i]=input[i];}
}
