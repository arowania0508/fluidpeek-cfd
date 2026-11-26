// Composite pressure only: operator, MG cycle and vector updates are unchanged.
struct PcgState { scalars: vec4<f32>, tolerances: vec4<f32>, counters: vec4<u32> };
struct Control { counters: vec4<u32>, values: vec4<f32>, limits: vec4<f32> };
@group(0) @binding(0) var<storage, read> reduction: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> state: PcgState;
@group(0) @binding(2) var<storage, read_write> control: Control;
fn finite(x:f32)->bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn fail() { state.counters.z=1u; state.counters.w=0u; }

@compute @workgroup_size(1)
fn setPhysicalTarget() {
  let sum = reduction[0].y;
  let count = reduction[0].w;
  if (!finite(sum) || sum<0.0 || !finite(count) || count<=0.0) { fail(); return; }
  let reference = sqrt(sum / count);
  let absolute = control.limits.x;
  let relative = control.limits.y;
  var goal = absolute;
  if (relative>0.0) {
    goal=relative*reference;
    if (absolute>0.0) { goal=min(goal,absolute); }
  }
  if (!finite(goal) || goal<0.0) { fail(); return; }
  state.tolerances.z=goal;
  state.tolerances.w=0.0;
  control.limits=vec4<f32>(goal,0.0,reference,relative);
}

@compute @workgroup_size(1)
fn prepare() {
  if (state.counters.w==0u) { return; }
  let v=reduction[0];
  if (!finite(v.y) || v.y<0.0 || !finite(v.w) || v.w<=0.0 || !finite(v.x)) { fail(); return; }
  let residual=sqrt(v.y/v.w);
  state.tolerances.x=residual;
  state.tolerances.y=residual;
  state.tolerances.w=0.0; // never relax the physical target using warm-start r0
  state.scalars.z=v.x;
  let done=residual<=state.tolerances.z;
  if (v.x<0.0 || (!done && v.x<=0.0)) { fail(); return; }
  state.counters.z=0u;
  state.counters.w=select(1u,0u,done);
}

@compute @workgroup_size(1)
fn alpha() {
  if (state.counters.w==0u) { state.scalars.x=0.0; return; }
  let denominator=reduction[0].x;
  let numerator=state.scalars.z;
  if (!finite(denominator) || !finite(numerator) || denominator<=0.0 || numerator<=0.0) {
    state.scalars.x=0.0; fail(); return;
  }
  let value=numerator/denominator;
  if (!finite(value) || value<=0.0) { state.scalars.x=0.0; fail(); return; }
  state.scalars.x=value;
}

@compute @workgroup_size(1)
fn beta() {
  if (state.counters.w==0u) { state.scalars.y=0.0; return; }
  let v=reduction[0];
  let previous=state.scalars.z;
  if (!finite(v.y) || v.y<0.0 || !finite(v.w) || v.w<=0.0 || !finite(v.x) || v.x<0.0 || !finite(previous) || previous<0.0) {
    state.scalars.y=0.0; fail(); return;
  }
  let residual=sqrt(v.y/v.w);
  state.counters.x+=1u;
  state.tolerances.x=residual;
  state.scalars.z=v.x;
  if (residual<=state.tolerances.z) {
    state.scalars.y=0.0; state.counters.z=0u; state.counters.w=0u; return;
  }
  if (previous<=0.0 || v.x<=0.0) { state.scalars.y=0.0; fail(); return; }
  let value=v.x/previous;
  if (!finite(value) || value<=0.0) { state.scalars.y=0.0; fail(); return; }
  state.scalars.y=value;
  state.counters.z=0u;
  state.counters.w=select(0u,1u,state.counters.x<state.counters.y);
}
