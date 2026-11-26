// Isolated SST-2003m algebra and local source step. No transport or wall BC here.
struct Params { counts:vec4<u32>, time:vec4<f32> };
struct Input { state:vec4<f32>, gx:vec4<f32>, gy:vec4<f32>, gz:vec4<f32>, gradK:vec4<f32>, gradOmega:vec4<f32> };
struct Closure { viscosity:vec4<f32>, rates:vec4<f32>, coefficients:vec4<f32>, extra:vec4<f32> };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> input:array<Input>;
@group(0) @binding(2) var<storage,read_write> output:array<Closure>;
@group(0) @binding(3) var<storage,read_write> state:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> bad:atomic<u32>;

fn closure(q:Input,kw:vec2<f32>)->Closure{
  let k=kw.x;let omega=kw.y;let y=q.state.z;let nu=q.state.w;
  let squared=2.0*(q.gx.x*q.gx.x+q.gy.y*q.gy.y+q.gz.z*q.gz.z)+
    (q.gx.y+q.gy.x)*(q.gx.y+q.gy.x)+(q.gx.z+q.gz.x)*(q.gx.z+q.gz.x)+(q.gy.z+q.gz.y)*(q.gy.z+q.gz.y);
  let strain=sqrt(squared);let product=dot(q.gradK.xyz,q.gradOmega.xyz);
  let cd=max(2.0*0.856*product/omega,1e-10);
  let viscous=500.0*nu/(y*y*omega);let outer=sqrt(k)/(0.09*omega*y);
  let arg1=min(max(outer,viscous),4.0*0.856*k/(cd*y*y));let arg2=max(2.0*outer,viscous);
  // tanh(16) rounds to 1 in FP32. Avoid large-argument overflow on GPU drivers.
  var f1=1.0;var f2=1.0;
  if(arg1<2.0){f1=tanh(arg1*arg1*arg1*arg1);}
  if(arg2<4.0){f2=tanh(arg2*arg2);}
  let denominator=max(0.31*omega,strain*f2);let nut=0.31*k/denominator;
  let beta=mix(0.0828,0.075,f1);let gamma=mix(0.44,0.5555555556,f1);
  let pk=min(nut*squared,0.9*k*omega);
  let pw=gamma*min(squared,0.9*omega*denominator/0.31);
  let crossDiffusion=2.0*(1.0-f1)*0.856*product/omega;
  return Closure(vec4<f32>(nut,f1,f2,strain),vec4<f32>(pk,pw,pk-0.09*k*omega,pw-beta*omega*omega+crossDiffusion),
    vec4<f32>(mix(1.0,0.85,f1),mix(0.856,0.5,f1),beta,gamma),vec4<f32>(crossDiffusion,0.0,0.0,0.0));
}
fn valid(q:Input,kw:vec2<f32>)->bool{
  return kw.x>=0.0&&kw.y>0.0&&q.state.z>0.0&&q.state.w>0.0&&all(abs(kw)<vec2<f32>(1e30))&&
    all(abs(q.state)<vec4<f32>(1e30))&&all(abs(q.gx.xyz)<vec3<f32>(1e30))&&all(abs(q.gy.xyz)<vec3<f32>(1e30))&&
    all(abs(q.gz.xyz)<vec3<f32>(1e30))&&all(abs(q.gradK.xyz)<vec3<f32>(1e30))&&all(abs(q.gradOmega.xyz)<vec3<f32>(1e30));
}
fn finite(r:Closure)->bool{
  return all(abs(r.viscosity)<vec4<f32>(1e30))&&all(abs(r.rates)<vec4<f32>(1e30))&&
    all(abs(r.coefficients)<vec4<f32>(1e30))&&all(abs(r.extra)<vec4<f32>(1e30));
}
@compute @workgroup_size(256)
fn evaluate(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  let q=input[id];if(!valid(q,q.state.xy)){atomicStore(&bad,1u);return;}
  let r=closure(q,q.state.xy);output[id]=r;if(!finite(r)){atomicStore(&bad,1u);}
}
@compute @workgroup_size(256)
fn initialize(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id<params.counts.x){state[id]=input[id].state;}
}
@compute @workgroup_size(256)
fn advance(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  let q=input[id];let old=state[id];
  if(!valid(q,old.xy)){atomicStore(&bad,1u);return;}
  let r0=closure(q,old.xy);let predictor=old.xy+params.time.x*r0.rates.zw;
  if(!finite(r0)||!valid(q,predictor)){atomicStore(&bad,1u);return;}
  let r1=closure(q,predictor);let next=0.5*(old.xy+predictor+params.time.x*r1.rates.zw);
  if(!finite(r1)||!valid(q,next)){atomicStore(&bad,1u);return;}
  state[id]=vec4<f32>(next,old.zw);
}
