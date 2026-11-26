// Shared browser/worker policy. No GPU, DOM, network, or pressure-solver dependencies.
import {cpuLocalRates} from './AutoTimeStepCpuRates.js';
export const EXPLICIT_DIFFUSION_SCHEME = 'forward-euler-v1';
export const AUTO_DT_POLICY = 'local-rates-v2';
export function validateDiffusionIterations(options = {}) {
  const value = options.diffusionIterations === undefined ? 1 : options.diffusionIterations;
  if (typeof value !== 'number' || !Number.isInteger(value) ||
      (value !== 1 && !(value === 0 && options.allowZeroDiffusion === true))) {
    throw new Error('Standard explicit diffusion requires diffusionIterations=1. Zero requires allowZeroDiffusion=true for diagnostics; full-dt repetitions/subcycling are unsupported.');
  }
  return value;
}
function positive(value, name, fallback) {
  const n = value === undefined ? fallback : Number(value);
  if (!(Number.isFinite(n) && n > 0)) throw new Error(`Invalid explicit timestep ${name}.`);
  return n;
}
const ratio = (value, fallback, maximum) => Math.min(maximum, Math.max(1, Number(value) || fallback));
export function explicitViscosityUpperBound(options = {}) {
  const molecular = options.viscosity === undefined ? 1.5e-5 : Number(options.viscosity);
  if (!(Number.isFinite(molecular) && molecular >= 0 && Number.isFinite(Math.fround(molecular)))) throw new Error('Explicit diffusion requires FP32-representable nonnegative kinematic viscosity.');
  const configured = String(options.turbulenceModel || 'auto').toLowerCase();
  const legacy = String(options.lesModel || 'none').toLowerCase();
  const les = ['wale', 'wale-les', 'smagorinsky'].includes(configured) || ['wale', 'smagorinsky'].includes(legacy);
  const known = ['none', 'laminar', 'wale', 'wale-les', 'smagorinsky'].includes(configured);
  // Include BOTH caps for conflicting legacy/model settings: local and worker
  // model resolution have historical precedence differences.
  const sst = !known;
  let cap = 0;
  if (les) cap = ratio(options.lesMaxViscosityRatio, 100, 1000);
  if (sst) cap = Math.max(cap, ratio(options.sstMaxViscosityRatio, 1000, 10000));
  const bound = molecular + (cap ? Math.max(molecular, 1e-9) * cap : 0);
  if (!Number.isFinite(Math.fround(bound))) throw new Error('Effective viscosity cap overflows FP32.');
  return bound;
}
export function velocityL1Maximum(velocity) {
  if (!velocity || velocity.length % 4) throw new Error('Invalid explicit timestep velocity array.');
  let maximum = 0;
  for (let i = 0; i < velocity.length; i += 4) {
    const speed = Math.abs(velocity[i]) + Math.abs(velocity[i + 1]) + Math.abs(velocity[i + 2]);
    if (!Number.isFinite(speed)) throw new Error('Nonfinite velocity in explicit timestep evidence.');
    maximum = Math.max(maximum, speed);
  }
  return maximum;
}
export function explicitTimeStepBounds(options = {}, evidence = {}) {
  const {dx = options.dx, maxSpeed = 0, maxVelocityL1 = 0} = evidence;
  const iterations = validateDiffusionIterations(options);
  const h = Math.max(positive(dx, 'dx', 1), 1e-6); // matches both diffusion shaders
  const nu = explicitViscosityUpperBound(options);
  const safety = positive(options.diffusionSafety, 'diffusionSafety', 1-1e-5);
  if (!(safety < 1)) throw new Error('diffusionSafety must be strictly below 1.');
  const inflow = options.inflow || [Number(options.inletSpeed ?? 1), 0, 0];
  const body = options.bodyVelocity || [0, 0, 0];
  if (![maxSpeed, maxVelocityL1, ...inflow, ...body].every(Number.isFinite) || maxSpeed < 0 || maxVelocityL1 < 0) throw new Error('Invalid explicit velocity evidence.');
  const speed = Math.max(inflow.reduce((s,v)=>s+Math.abs(v),0), body.reduce((s,v)=>s+Math.abs(v),0), evidence.advectionRate === undefined ? Math.sqrt(3)*maxSpeed : 0, maxVelocityL1);
  const cfl = Math.min(1, positive(options.cflTarget, 'cflTarget', 1));
  // Ordinary 6-neighbour rows; reflected/clamped ground samples can modify
  // self-coefficients. Use the worst 12*nu/h² diagonal bound, not 6, for ground.
  const reflected = options.groundEnabled === true || Number(options.groundFace) > 0;
  const rowFactor = reflected ? 12 : 6;
  const validRate = (value,name) => {if(!(Number.isFinite(value)&&value>=0))throw new Error(`Invalid local ${name} rate.`);return value;};
  const geometryRate = evidence.geometryRate === undefined ? rowFactor/(h*h) : validRate(evidence.geometryRate,'boundary');
  const advectionRate = evidence.authoritativeFaceRate === undefined
    ? Math.max(speed/h, evidence.advectionRate === undefined ? 0 : validRate(evidence.advectionRate,'advection'))
    : validRate(evidence.authoritativeFaceRate,'face flux');
  // A pre-step SST/LES measurement is NOT a bound after turbulence/advection.
  // Use actual rates only for constant laminar viscosity; otherwise preserve
  // the proven future cap while reporting the actual pre-step measurement.
  const laminar = nu === Number(options.viscosity ?? 1.5e-5);
  let futureNu=nu,viscositySource=laminar?'constant-local':'future-cap-required-after-turbulence-update';
  const model=String(options.turbulenceModel||'auto').toLowerCase(),legacy=String(options.lesModel||'none').toLowerCase();
  const explicitSst=['sst','sst-rans','rans','sst-urans','urans'].includes(model);
  const wale=['wale','wale-les'].includes(model)||legacy==='wale',smag=model==='smagorinsky'||legacy==='smagorinsky';
  if(!laminar && !explicitSst && (wale||smag) && options.compositeMomentumTransport!=='muscl' && evidence.envelopeCertified===true){
    const m=Math.max(validRate(evidence.maxVelocityComponent,'velocity envelope'),...inflow.map(Math.abs),...body.map(Math.abs));
    const c=wale?Math.min(.8,Math.max(.01,Number(options.waleConstant)||.325)):Math.min(.4,Math.max(.01,Number(options.smagorinskyConstant)||.17));
    // Convex semi-Lagrangian / clipped BFECC preserves each component's
    // envelope. Then ||G||_F <= 3 M/h after advection. Smag: sqrt(2)||G||;
    // WALE: numerator/denominator <= ||dev(sym(G²))||_F^(1/2) <= ||G||_F.
    // Thus this bounds the NEXT viscosity, unlike the measured old gradient.
    const envelopeNu=Number(options.viscosity??1.5e-5)+(wale?3:Math.sqrt(18))*c*c*h*m*(1+1e-5);
    futureNu=Math.min(nu,envelopeNu);viscositySource='transport-envelope-LES-bound';
  }
  const diffusionRate = laminar && evidence.diffusionRate !== undefined
    ? validRate(evidence.diffusionRate,'diffusion') : geometryRate*futureNu;
  const diffusionDt = iterations && diffusionRate > 0 ? safety/diffusionRate : Infinity;
  const advectiveDt = advectionRate > 0 ? cfl/advectionRate : Infinity;
  const accuracyDt = options.diffusionAccuracyDt === undefined ? Infinity : positive(options.diffusionAccuracyDt, 'diffusionAccuracyDt');
  const userCoupledDt = options.coupledStabilityDt === undefined ? Infinity : positive(options.coupledStabilityDt,'coupledStabilityDt');
  const unsplitDt=options.timeStepComposition==='unsplit-euler' && advectionRate+diffusionRate>0?1/(advectionRate+diffusionRate):Infinity;
  const coupledDt=Math.min(userCoupledDt,unsplitDt);
  const timeAccuracyDt = options.timeAccuracyDt === undefined ? Infinity : positive(options.timeAccuracyDt,'timeAccuracyDt');
  // Scalar split advection (convex interpolation / clipped BFECC) followed by
  // convex explicit diffusion is a product of bounded maps. No artificial
  // unsplit a+d restriction is imposed on those separate stages. This does
  // NOT certify the nonlinear IBM/AMR pressure-projection composition.
  const schemeName = options.compositeMomentumTransport === 'muscl' ? 'muscl-ssprk2-subcycled' : (options.advectionScheme || 'bfecc');
  return {scheme: EXPLICIT_DIFFUSION_SCHEME, policy:AUTO_DT_POLICY, iterations, dx:h, viscosityUpperBound:futureNu, configuredViscosityCap:nu, rowFactor, geometryRate, advectionRate, diffusionRate,
    measuredDiffusionRate:evidence.diffusionRate ?? null, measuredViscosity:evidence.actualViscosity ?? null,
    viscositySource,
    evidenceSource:evidence.source || 'conservative-fallback', cflTarget:cfl, advectionScheme:schemeName,
    innerMusclCflLimit:schemeName==='muscl-ssprk2-subcycled'?.5:null,
    coupledStability:'scalar-split-bound; IBM/AMR/projection require regression',
    diffusionDt, advectiveDt, accuracyDt, timeAccuracyDt, coupledDt,
    maximumDt:Math.min(diffusionDt, advectiveDt, accuracyDt, timeAccuracyDt, coupledDt), speedBound:speed};
}
export function resolveExplicitTimeStep(options = {}, evidence = {}) {
  const bounds = explicitTimeStepBounds(options, evidence);
  const requested = positive(options.dt, 'dt', .04);
  const automatic = options.autoTimeStep !== false;
  let dt = requested;
  if (automatic) {
    const maxDt = positive(options.maxDt, 'maxDt', requested);
    const refinement = positive(options.timeStepRefinement, 'timeStepRefinement', 1);
    if(refinement<1)throw new Error('timeStepRefinement must be >=1 (use 2/4 for accuracy comparisons).');
    dt = Math.min(maxDt, bounds.maximumDt)/refinement;
    if(evidence.previousDt!==undefined){
      const previous=positive(evidence.previousDt,'previousDt');
      const growth=positive(options.timeStepGrowth,'timeStepGrowth',1.25);
      if(growth<1)throw new Error('timeStepGrowth must be >=1.');
      dt=Math.min(dt,previous*growth);
    }
    const minimum = Number(options.minDt ?? 0);
    if (!(Number.isFinite(minimum) && minimum >= 0)) throw new Error('Invalid explicit minDt.');
    if (dt < minimum) throw new Error('Stable explicit dt is below minDt; lower minDt. Never clamp upward past stability.');
  } else if (dt > bounds.maximumDt * (1 + 1e-7)) {
    throw new Error('Fixed dt exceeds explicit advection/diffusion/accuracy limit. Reduce dt or enable AUTO.');
  }
  if (!(Number.isFinite(dt) && dt > 0 && Number.isFinite(Math.fround(dt)) && Math.fround(dt) > 0)) throw new Error('No positive FP32-representable explicit timestep.');
  return {...bounds, dt, automatic, accuracyLimitProvided:options.diffusionAccuracyDt !== undefined};
}
export function assertExplicitTask(metadata, velocity = null, fields = null) {
  if (metadata.diffusionScheme !== EXPLICIT_DIFFUSION_SCHEME) throw new Error('Distributed diffusion scheme mismatch; update workers before accepting full-step tasks/results.');
  if(metadata.autoDtPolicy!==AUTO_DT_POLICY)throw new Error('Distributed AUTO dt policy mismatch.');
  const evidence=fields?.mask&&fields?.grid?cpuLocalRates({velocity,mask:fields.mask,grid:fields.grid,dx:metadata.dx,viscosity:Number(metadata.viscosity??1.5e-5)}):velocity?{maxVelocityL1:velocityL1Maximum(velocity)}:{};
  if(explicitViscosityUpperBound(metadata)!==Number(metadata.viscosity??1.5e-5)){
    delete evidence.diffusionRate;delete evidence.actualViscosity;
  }
  return resolveExplicitTimeStep({...metadata, autoTimeStep:false}, evidence);
}
