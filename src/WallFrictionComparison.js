// Opt-in CPU post-processing only. No solver/UI imports this module.
import {computeCompositeSurfaceForceCoefficients,collectSurfaceTriangles} from './SurfaceForceIntegrator.js';
import {createCompositeCoreSampler} from './CompositeCoreSampler.js';

const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const norm=a=>Math.hypot(...a);
const add=(a,b,s=1)=>a.map((v,i)=>v+s*b[i]);
const tangent=(v,n)=>add(v,n,-dot(v,n));
const idx=(g,i,j,k)=>i+g.x*(j+g.y*k);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
function cylinderLocation(p,n,cylinder,flow){
  if(!cylinder)return {};
  const {center,axis=2}=cylinder,span=[0,1,2].map(a=>Number(a===axis)),downstream=tangent(flow,span);
  if(norm(downstream)<1e-10)throw Error('Cylinder axis must not be parallel to flow');
  const side=cross(span,downstream),radial=add(p,center,-1),angleDegrees=Math.atan2(dot(radial,side),-dot(radial,downstream))*180/Math.PI;
  return {angleDegrees,region:Math.abs(angleDegrees)<45?'front':Math.abs(angleDegrees)>135?'rear':'side',surfacePart:Math.abs(n[axis])>.5?'end-cap':'barrel'};
}
function distribution(samples){
  const groups={};
  for(const s of samples){if(s.angleDegrees==null)continue;
    for(const key of [s.surfacePart+':'+s.region,s.surfacePart+':angle:'+Math.floor((s.angleDegrees+180)/10)*10]){
      const g=groups[key]??={area:0,shearIntegral:0,maxShear:0,drag:0};g.area+=s.area;g.shearIntegral+=s.shearMagnitude*s.area;g.maxShear=Math.max(g.maxShear,s.shearMagnitude);g.drag+=s.dragContribution;
    }
  }
  return Object.fromEntries(Object.entries(groups).map(([k,g])=>[k,{...g,meanShear:g.shearIntegral/g.area}]));
}
export const IBM_WALL_CONSTANTS=Object.freeze({kappa:.41,E:9.8,switchYPlus:11.06,iterations:4,relaxation:.65});

// Literal arithmetic translation of ibm.wgsl equilibriumWallVelocity's u_tau loop.
// JS uses double intermediates; this is formula parity, not FP32 bit parity.
export function ibmFrictionVelocity(speed,distance,nu){
  if(![speed,distance,nu].every(Number.isFinite)||speed<0||distance<=0||nu<=0)throw Error('Invalid wall-law inputs');
  if(speed<=1e-7)return 0;
  nu=Math.max(nu,1e-9);
  let u=Math.sqrt(Math.max(nu*speed/Math.max(distance,1e-9),1e-12));
  for(let i=0;i<4;i++){
    const y=distance*u/nu,up=y<=11.06?y:Math.log(Math.max(9.8*y,1.000001))/.41;
    const estimate=speed/Math.max(up,1e-4);
    u=u*(1-.65)+estimate*.65;
  }
  return u;
}

// Interpolating polynomial through u_t(0)=0 and nonuniform fluid samples.
// L_i'(0) = 1/y_i * product_{j!=i}(-y_j)/(y_i-y_j).
export function wallGradient(samples){
  if(samples.length<2||samples.length>3)throw Error('Need two or three wall samples');
  const ys=samples.map(s=>s.distance),scale=Math.max(...ys);
  if(!ys.every(y=>Number.isFinite(y)&&y>0)||new Set(ys).size!==ys.length)throw Error('Invalid sample distances');
  if(ys.some((y,i)=>ys.some((z,j)=>i!==j&&Math.abs(y-z)<1e-7*scale)))throw Error('Ill-conditioned sample spacing');
  const weights=ys.map((y,i)=>ys.reduce((w,z,j)=>i===j?w:w*(-z)/(y-z),1/y));
  if(!samples.every(s=>s.velocity.length===3&&s.velocity.every(Number.isFinite)))throw Error('Invalid sample velocities');
  return {gradient:[0,1,2].map(a=>weights.reduce((v,w,i)=>v+w*samples[i].velocity[a],0)),weights};
}

function sample(f,p,{strict=false,halo=0}={}){
  const g=f.grid,dx=f.domain.cellSize,o=f.domain.origin,axes=['x','y','z'];
  let q=p.map((v,a)=>(v-o[axes[a]])/dx-.5);
  if(strict&&q.some((v,a)=>v<0||v>g[axes[a]]-1))return {reason:'outside-interpolation-grid'};
  q=q.map((v,a)=>Math.max(0,Math.min(g[axes[a]]-1,v)));
  const lo=q.map(Math.floor),hi=lo.map((v,a)=>Math.min(v+1,g[axes[a]]-1)),t=q.map((v,a)=>v-lo[a]);
  const u=[0,0,0];let phi=0,mask=0;
  for(let z=0;z<2;z++)for(let y=0;y<2;y++)for(let x=0;x<2;x++){
    const bits=[x,y,z],c=bits.map((b,a)=>b?hi[a]:lo[a]),w=bits.reduce((v,b,a)=>v*(b?t[a]:1-t[a]),1);
    if(w<=1e-14)continue;
    const id=idx(g,...c);
    if(strict&&c.some((v,a)=>v<halo||v>=g[axes[a]]-halo))return {reason:'halo-stencil'};
    if(strict&&(!(f.mask[id]>=.5)||!(f.sdf[id]>0)))return {reason:'solid-stencil'};
    if(![f.sdf[id],f.mask[id],...f.velocity.subarray(id*4,id*4+3)].every(Number.isFinite))return {reason:'nonfinite-stencil'};
    phi+=w*f.sdf[id];mask+=w*f.mask[id];for(let a=0;a<3;a++)u[a]+=w*f.velocity[id*4+a];
  }
  return {velocity:u,phi,mask};
}

function sourceFor(sources,p,n){
  const inside=(s,p)=>['x','y','z'].every((a,i)=>p[i]>=s.fields.domain.origin[a]&&p[i]<=s.fields.domain.origin[a]+s.fields.grid[a]*s.fields.domain.cellSize);
  return sources.find(s=>inside(s,p)&&(inside(s,add(p,n,1.5*s.fields.domain.cellSize))||inside(s,add(p,n,-1.5*s.fields.domain.cellSize))));
}

function legacyProbe(f,p,n){
  const dx=f.domain.cellSize;
  for(const requested of [.65*dx,1.3*dx,2.1*dx])
    for(let d=requested;d<=Math.min(4*dx,requested+.85*dx)+1e-8;d+=.2*dx){const point=add(p,n,d),s=sample(f,point);
      if(!s.reason&&s.phi>.05*dx)return point;
    }
  return null;
}
function legacyStress(f,p,n,mu){
  const dx=f.domain.cellSize,rows=[[],[],[]];
  for(let a=0;a<3;a++){
    const axis=[0,0,0];axis[a]=dx;
    const plus=sample(f,add(p,axis)),minus=sample(f,add(p,axis,-1));
    if(plus.reason||minus.reason)return null;
    for(let b=0;b<3;b++)rows[b][a]=(plus.velocity[b]-minus.velocity[b])/(2*dx);
  }
  return [0,1,2].map(i=>mu*n.reduce((s,v,j)=>s+(rows[i][j]+rows[j][i])*v,0));
}

function ibmAtCell(source,point,surfaceNormal,nu,rho){
  const f=source.fields,g=f.grid,dx=f.domain.cellSize,axes=['x','y','z'];
  const c=point.map((v,a)=>Math.round((v-f.domain.origin[axes[a]])/dx-.5));
  const halo=source.haloCells;
  if(c.some((v,a)=>v<halo||v>=g[axes[a]]-halo))return {reason:'ibm-halo-cell'};
  const id=idx(g,...c),phi=f.sdf[id];
  if(!(f.mask[id]>=.5&&phi>0&&phi<1.5*dx))return {reason:'outside-ibm-wall-band'};
  const grad=axes.map((_,a)=>{
    const plus=[...c],minus=[...c];plus[a]=Math.min(g[axes[a]]-1,plus[a]+1);minus[a]=Math.max(0,minus[a]-1);
    return f.sdf[idx(g,...plus)]-f.sdf[idx(g,...minus)];
  });
  const length=norm(grad);if(!(length>=1e-6))return {reason:'invalid-ibm-normal'};
  const normal=grad.map(v=>v/length),offset=Math.max(1.25*dx,2*phi),distance=phi+offset;
  const center=c.map((v,a)=>f.domain.origin[axes[a]]+(v+.5)*dx),position=add(center,normal,offset);
  const raw=sample(f,position),checked=sample(f,position,{strict:true,halo});
  if(raw.reason||checked.reason)return {reason:checked.reason||raw.reason};
  const ut=tangent(raw.velocity,normal),speed=norm(ut),uTau=ibmFrictionVelocity(speed,distance,nu);
  const direction=tangent(ut,surfaceNormal),len=norm(direction);
  return {stress:len?direction.map(v=>rho*uTau*uTau*v/len):[0,0,0],uTau,yPlus:distance*uTau/nu,
    cell:c,sdf:phi,sampleDistance:distance,samplePosition:position,ibmNormal:normal};
}

/** Entries: {id,level,fields,haloCells}. fields use storage-grid dimensions/origin.
 * Refined entries must declare haloCells (0 for deliberately core-only arrays).
 * Values are never changed. No fallback across sources on invalid stencils.
 */
export function compareWallFriction(entries,options,geometry,geometryStats=null,{methods=['legacy','wall-gradient','wall-law'],distancesInCells=[.65,1.3,2.1],cylinder=null,compositeSampling=false}={}){
  const started=performance.now();
  if(methods.some(m=>!['legacy','wall-gradient','wall-law'].includes(m)))throw Error('Unknown friction method');
  if(!Array.isArray(distancesInCells)||distancesInCells.length<2||distancesInCells.length>3||!distancesInCells.every(x=>Number.isFinite(x)&&x>0))throw Error('Invalid wall sample distances');
  if(options.bodyVelocity?.some(v=>v!==0))throw Error('Comparison requires a stationary no-slip wall');
  const sources=entries.map((e,i)=>({id:e.id??String(i),level:e.level??0,fields:e.fields??e,haloCells:e.haloCells??0,haloKnown:e.haloCells!=null||!(e.level>0)})).sort((a,b)=>a.fields.domain.cellSize-b.fields.domain.cellSize);
  for(const {fields:f} of sources){const count=f.grid.x*f.grid.y*f.grid.z;if(!(f.domain.cellSize>0)||f.velocity.length!==count*4||f.pressure.length!==count||f.mask?.length!==count||f.sdf?.length!==count)throw Error('Full velocity, pressure, mask, SDF and physical grid required');}
  const legacyStart=performance.now();
  const legacy=computeCompositeSurfaceForceCoefficients(sources.map(s=>s.fields),options,geometry,geometryStats,{maxSurfaceSamples:Infinity});
  const legacyMilliseconds=performance.now()-legacyStart;
  const rho=legacy.density,mu=legacy.dynamicViscosity,nu=Math.max(Number(options.viscosity)||mu/rho,1e-9);
  if(!(rho>0&&mu>0&&options.inletSpeed>0))throw Error('Positive fluid properties/speed required');
  if(Math.abs(mu/rho-nu)>1e-6*Math.max(nu,mu/rho))throw Error('Inconsistent molecular mu/rho and nu');
  const reports={},scale=Math.max(.5*rho*options.inletSpeed**2*legacy.referenceArea,1e-8),overlapGradientChecks=[];
  const composite=compositeSampling?createCompositeCoreSampler(sources):null;
  for(const method of methods){
    const start=performance.now(),samples=[],force=[0,0,0],rejected=[];let area=0,stressIntegral=0,maxStress=0;
    for(const s of legacy.surfaceSamples){
      const p=s.center,n=s.normal,source=method==='wall-gradient'&&composite?composite.sourceFor(p):sourceFor(sources,p,n);let value;
      if(!source)value={reason:'missing-source'};
      else if(method!=='legacy'&&!source.haloKnown)value={reason:'unknown-halo-metadata'};
      else if(method==='legacy'){
        const point=legacyProbe(source.fields,p,n),stress=point&&legacyStress(source.fields,point,n,mu);
        value=stress?{stress}:{reason:'legacy-reconstruction-unavailable'};
        if(point){value.probePosition=point;value.stencilWarnings=[];const dx=source.fields.domain.cellSize;
          for(let a=0;a<3;a++)for(const sign of [-1,1]){const q=[...point];q[a]+=sign*dx;const audit=sample(source.fields,q,{strict:true,halo:source.haloCells});if(audit.reason)value.stencilWarnings.push(audit.reason);}}
      }else if(method==='wall-gradient'){
        const measurements=[],failures=[],interpolation=[];
        for(const d of distancesInCells){const distance=d*source.fields.domain.cellSize,q=composite?composite.sample(add(p,n,distance)):sample(source.fields,add(p,n,distance),{strict:true,halo:source.haloCells});
          if(q.reason)failures.push({distance,reason:q.reason,attempts:q.attempts});else {measurements.push({distance,velocity:tangent(q.velocity,n)});if(q.interpolation)interpolation.push(q.interpolation);}}
        if(measurements.length<2)value={reason:'insufficient-fluid-samples',failures};
        else {const fit=wallGradient(measurements);value={stress:fit.gradient.map(v=>mu*v),distances:measurements.map(s=>s.distance),weights:fit.weights,failures,interpolation};
          for(const other of sources.filter(o=>o.level!==source.level&&o.haloKnown)){
            const alternate=measurements.map(m=>{const v=sample(other.fields,add(p,n,m.distance),{strict:true,halo:other.haloCells});return {...m,velocity:v.velocity&&tangent(v.velocity,n),reason:v.reason};});
            if(alternate.some(a=>a.reason))continue;
            const otherFit=wallGradient(alternate).gradient;
            overlapGradientChecks.push({position:p,source:source.id,other:other.id,gradientDifference:norm(add(fit.gradient,otherFit,-1)),note:'Same physical sample positions on overlapping levels; not an interface jump measurement.'});
          }
        }
      }else{
        const point=legacyProbe(source.fields,p,n);value=point?ibmAtCell(source,point,n,nu,rho):{reason:'missing-ibm-probe'};
      }
      const base={triangleId:s.triangleId,quadratureIndex:s.quadratureIndex,position:p,normal:n,area:s.sampleArea,source:source?.id,level:source?.level,...cylinderLocation(p,n,cylinder,legacy.dragDirection)};
      if(!value.stress?.every(Number.isFinite)){rejected.push({...base,...value});continue;}
      const tau=norm(tangent(value.stress,n));area+=s.sampleArea;stressIntegral+=tau*s.sampleArea;maxStress=Math.max(maxStress,tau);
      for(let a=0;a<3;a++)force[a]+=value.stress[a]*s.sampleArea;
      const row={...base,...value,shearMagnitude:tau,dragContribution:dot(value.stress,legacy.dragDirection)*s.sampleArea};
      if(cylinder)row.signedAzimuthalShear=dot(value.stress,cross([0,1,2].map(a=>Number(a===(cylinder.axis??2))),n));
      samples.push(row);
    }
    const complete=rejected.length===0&&Math.abs(area-legacy.totalSurfaceArea)<1e-8*Math.max(1,area);
    const viscousCd=dot(force,legacy.dragDirection)/scale,viscousCl=dot(force,legacy.liftDirection)/scale;
    const coefficients=method==='legacy'?{...legacy.coefficients}:complete?{...legacy.coefficients,viscousCd,viscousCl,cd:legacy.coefficients.pressureCd+viscousCd,cl:legacy.coefficients.pressureCl+viscousCl}:null;
    reports[method]={coefficients,pressureCd:legacy.coefficients.pressureCd,pressureCl:legacy.coefficients.pressureCl,
      partialViscousForce:force,complete,validArea:area,totalArea:legacy.totalSurfaceArea,areaFraction:area/legacy.totalSurfaceArea,
      meanShear:area?stressIntegral/area:null,maxShear:area?maxStress:null,rejected,samples,
      distribution:distribution(samples),diagnosticMilliseconds:performance.now()-start,
      milliseconds:method==='legacy'?legacyMilliseconds:performance.now()-start};
  }
  const accepted=new Set(legacy.surfaceSamples.map(s=>s.triangleId+':'+s.quadratureIndex));
  const legacyRejected=[];
  collectSurfaceTriangles(geometry).forEach((t,triangleId)=>{
    [[-1/6,-1/6],[1/3,-1/6],[-1/6,1/3]].forEach(([a,b],quadratureIndex)=>{
      if(!accepted.has(triangleId+':'+quadratureIndex))legacyRejected.push({triangleId,quadratureIndex,
        position:t.center.clone().addScaledVector(t.edgeAB,a).addScaledVector(t.edgeAC,b).toArray(),
        area:t.area*(t.sampleWeight||1)/3,reason:'rejected-by-unchanged-legacy-pressure-or-field-selection'});
    });
  });
  const ratios={};
  for(const [a,x] of Object.entries(reports))for(const [b,y] of Object.entries(reports))if(a!==b&&x.coefficients&&y.coefficients){
    const denominator=y.coefficients.viscousCd;
    ratios[a+'/'+b]={viscousCdDifference:x.coefficients.viscousCd-denominator,viscousCdRatio:Math.abs(denominator)>1e-14?x.coefficients.viscousCd/denominator:null};
  }
  return {legacy,reports,ratios,overlapGradientChecks,compositeSampling:composite?.diagnostics||null,sharedSetupMilliseconds:legacyMilliseconds,legacyRejected,sharedIntegrationPoints:legacy.surfaceSamples.length,legacyMissingArea:legacy.totalSurfaceArea-legacy.integratedArea,
    milliseconds:performance.now()-started,limitations:['Post-processing of the supplied frozen field; no CFD solve.',
      'Wall Gradient on IBM wall-law velocity is not ground-truth wall shear.',
      'Wall Law reconstructs the IBM cell formula from a saved field; pre-IBM runtime velocity is unavailable.',
      'Wall-law surface mapping projects the selected IBM cell tangent onto the triangle tangent.',
      'Missing samples produce partial forces and null alternative coefficients, not zero-filled full-body coefficients.',
      'AMR neighbor jumps require samples on both sides; rejected cross-boundary stencils are reported, not extrapolated.']};
}
