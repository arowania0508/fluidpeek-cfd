const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const sub=(a,b)=>a.map((v,i)=>v-b[i]);
export const CUT_WALL_KAPPA=.41,CUT_WALL_E=9.8;
let lower=10,upper=14;
for(let i=0;i<60;i++){const y=(lower+upper)/2;if(CUT_WALL_KAPPA*y<Math.log(CUT_WALL_E*y))lower=y;else upper=y;}
export const CUT_WALL_YPLUS_SWITCH=(lower+upper)/2;
export function cutWallUPlus(y){return y<=CUT_WALL_YPLUS_SWITCH?y:Math.log(CUT_WALL_E*y)/CUT_WALL_KAPPA;}
export function cutWallFrictionVelocity(speed,distance,nu){
  if(!(speed>=0&&distance>0&&nu>0)||![speed,distance,nu].every(Number.isFinite))throw new Error('Invalid equilibrium wall-law inputs');
  if(speed===0)return 0;
  let lo=0,hi=Math.max(speed,Math.sqrt(nu*speed/distance));
  for(let i=0;i<48;i++){const u=(lo+hi)/2;if(u*cutWallUPlus(distance*u/nu)<speed)lo=u;else hi=u;}
  return (lo+hi)/2;
}

export function evaluateStaticCutWall(w,velocity,pressure,gradient,{viscosity,density=1,wallModel='no-slip',pressureReference=0,speed=1}={}){
  if(!(viscosity>0&&density>0&&speed>0)||!['no-slip','equilibrium'].includes(wallModel))throw new Error('Invalid cut-wall physics');
  const n=w.normal,d=[0,0,0];
  for(const s of w.stencil){const relative=sub(velocity(s.id),w.velocity);for(let a=0;a<3;a++)d[a]+=s.derivative*relative[a];}
  const dn=dot(d,n),tangent=d.map((v,a)=>v-dn*n[a]);
  let shear=tangent.map(v=>viscosity*v),utau=0;
  if(wallModel==='equilibrium'){
    const relative=sub(velocity(w.sample),w.velocity),normal=dot(relative,n),ut=relative.map((v,a)=>v-normal*n[a]),length=Math.hypot(...ut);
    utau=cutWallFrictionVelocity(length,w.sampleDistance,viscosity);
    shear=ut.map(v=>length?utau**2*v/length:0);
  }else utau=Math.sqrt(Math.hypot(...shear));
  const p=pressure(w.owner)-pressureReference+dot(gradient(w.owner),sub(w.point,w.ownerPoint));
  return {pressureForce:n.map(v=>density*w.area*p*v),viscousForce:shear.map((v,a)=>density*w.area*(v+2*viscosity*dn*n[a])),
    cp:2*p/speed**2,yPlus:w.sampleDistance*utau/viscosity,normalDerivative:d,wallVelocity:[...w.velocity],wallNormalFlux:0};
}

export function cutCellForceCoefficients(pressureForce,viscousForce,{density=1,speed,referenceArea,flowDirection=[1,0,0],liftDirection=[0,1,0]}={}){
  const length=Math.hypot(...flowDirection);
  if(!(density>0&&speed>0&&referenceArea>0&&length>0)||![...pressureForce,...viscousForce,...flowDirection,...liftDirection,density,speed,referenceArea].every(Number.isFinite))throw new Error('Invalid cut-cell force reference');
  const drag=flowDirection.map(v=>v/length),parallel=dot(liftDirection,drag),transverse=liftDirection.map((v,a)=>v-parallel*drag[a]),ll=Math.hypot(...transverse);
  if(!(ll>1e-10))throw new Error('Lift reference must not be parallel to flow');
  const lift=transverse.map(v=>v/ll),scale=.5*density*speed**2*referenceArea,total=pressureForce.map((v,a)=>v+viscousForce[a]);
  if(!(scale>0&&Number.isFinite(scale)))throw new Error('Force reference scale is outside the finite range');
  const cd=dot(total,drag)/scale;
  return {force:total,pressureForce:[...pressureForce],viscousForce:[...viscousForce],cd,cl:dot(total,lift)/scale,
    pressureCd:dot(pressureForce,drag)/scale,viscousCd:dot(viscousForce,drag)/scale,dragDirection:drag,liftDirection:lift,
    warnings:cd<0?['Negative drag coefficient retained; inspect flow and force balance.']:[]};
}
