import { CompositeMomentumTransport } from './CompositeMomentumTransport.js';
import { StaticCutCellBulkViscosity } from './StaticCutCellBulkViscosity.js';
import { StaticCutCellSstTransport } from './StaticCutCellSstTransport.js';

// Explicit experimental entry point. No production/default solver imports it.
export class StaticCutCellSstStepper {
  constructor(projector, boundary, options = {}) {
    if (!projector?.topology.cutCell || boundary?.projector !== projector) throw new Error('Matching Cut-cell pressure/wall operators required');
    if (projector.topology.sources.some(s => !['sst-rans', 'sst-urans'].includes(s.solver.options.turbulenceModel))) throw new Error('Explicit SST model required on every source block');
    this.projector = projector; this.boundary = boundary; this.options = options;
    this.ready = false; this.failed = false; this.checkpoints = {};
  }
  physicsKey() {
    return JSON.stringify([this.boundary.options, this.options, this.projector.topology.sources.map(s => {
      const o = s.solver.options;
      return [o.turbulenceModel, o.dt, o.flow, o.inletSpeed, o.viscosity, o.density, o.wallModel, o.bodyVelocity];
    })]);
  }
  async initialize(velocity, initial, { beforeBootstrap = null } = {}) {
    const p = this.projector, t = p.topology, d = p.device;
    if (p.solveCount || this.ready || velocity.length !== 3 || !velocity.every(Number.isFinite)) throw new Error('Fresh projector and finite initial velocity required');
    // The wall owns this scratch; each sequential stage overwrites it before use.
    const stageBuffer=this.options.reuseWorkspaces===false?null:this.boundary.buffers.oldVelocity;
    this.transport = await new CompositeMomentumTransport(p,{stageBuffer}).initialize();
    // Transport and viscous/SST stages are sequential; both fully overwrite this scratch.
    this.bulk = this.boundary.bulkViscosity || await new StaticCutCellBulkViscosity(this.boundary,{velocityGradientBuffer:this.transport.buffers.gradients}).initialize();
    this.sst = new StaticCutCellSstTransport(this.boundary, {...this.options,stageBuffer}); await this.sst.initialize(initial);
    this.bulk.setEddyViscosity(this.sst.buffers.eddyViscosity);
    // Account for the complete working set before choosing the first projection.
    await globalThis.FluidPeekGpuResources.allocationScope(d,d=>{
    for (const name of ['velocity', 'pressure', 'faceFlux', 'previousVelocity', 'pressureGradient', 'nonOrthogonalCorrection']) this.checkpoints[name] = d.createBuffer({
      size: p.buffers[name].size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.scalarCheckpoint = d.createBuffer({ size: this.sst.buffers.state.size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    });
    if (beforeBootstrap) await beforeBootstrap();
    const u = new Float32Array(t.cellCount * 4);
    for (let i = 0; i < t.cellCount; i++) u.set(velocity, i * 4);
    d.queue.writeBuffer(p.buffers.velocity, 0, u);
    let e = d.createCommandEncoder(); e.clearBuffer(p.buffers.pressure); e.clearBuffer(p.buffers.faceFlux); e.clearBuffer(p.buffers.previousVelocity); d.queue.submit([e.finish()]);
    const pressure = await p.project({ wait: true, experimentalLeafResident: true });
    if (!pressure.converged || pressure.failed) throw new Error('SST bootstrap projection did not converge');
    await this.sst.refresh();
    this.generations = t.sources.map(s => Number(s.solver.fieldGeneration) || 0);
    this.key = this.physicsKey(); this.ready = true;
    return pressure;
  }
  async advance() {
    const p = this.projector, t = p.topology, d = p.device;
    if (!this.ready || this.failed) throw new Error('SST Cut-cell driver is uninitialized or failed');
    this.boundary.validate();
    if (this.key !== this.physicsKey() || t.sources.some((s, i) => (Number(s.solver.fieldGeneration) || 0) !== this.generations[i])) throw new Error('SST physics/fields changed; rebuild the driver');
    const dt = Number(p.baseSolver.options.dt), started = performance.now();
    let e = d.createCommandEncoder();
    for (const [name, b] of Object.entries(this.checkpoints)) e.copyBufferToBuffer(p.buffers[name], 0, b, 0, b.size);
    e.copyBufferToBuffer(this.sst.buffers.state, 0, this.scalarCheckpoint, 0, this.scalarCheckpoint.size); d.queue.submit([e.finish()]);
    const solveCount = p.solveCount, lastSolve = p.lastSolve;
    try {
      const transport = await this.transport.advance();
      const turbulence = await this.sst.advance(dt, { faceFlux: this.transport.buffers.flux });
      // SST and momentum use exactly the same extrapolated projected open-face
      // field. No center-velocity interpolation, block IBM or second Poisson.
      const viscosity = await this.boundary.advance(dt);
      const pressure = await p.project({ wait: true, experimentalLeafResident: true });
      if (!pressure.converged || pressure.failed) throw new Error('SST coupled projection did not converge');
      await this.sst.refresh();
      for (const s of new Set(t.sources.map(s => s.solver))) { s.stepCount++; s.timeSeconds += dt; }
      return { transport, turbulence, viscosity, pressure, step: p.baseSolver.stepCount, time: p.baseSolver.timeSeconds,
        milliseconds: performance.now() - started, ibmPasses: 0,
        physics: 'experimental SST-2003m, resolved cut wall, conservative leaf transport, shared composite Poisson',
        limitations: ['Sequential coupled splitting is not certified globally second order.', 'Separated-flow SST wall-function accuracy and long-time grid convergence require validation.'] };
    } catch (error) {
      e = d.createCommandEncoder();
      for (const [name, b] of Object.entries(this.checkpoints)) e.copyBufferToBuffer(b, 0, p.buffers[name], 0, b.size);
      e.copyBufferToBuffer(this.scalarCheckpoint, 0, this.sst.buffers.state, 0, this.scalarCheckpoint.size); d.queue.submit([e.finish()]);
      p.solveCount = solveCount; p.lastSolve = lastSolve; p.faceFluxHistoryValid = true;
      await p.synchronizeLocalCopies({ wait: true }); await this.sst.refresh();
      this.failed = true;
      throw new Error('SST coupled step rejected; fields restored, driver stopped: ' + error.message);
    }
  }
  gpuBytes() { return this.sst.gpuBytes() + this.transport.gpuBytes() + this.bulk.gpuBytes() + this.scalarCheckpoint.size + Object.values(this.checkpoints).reduce((s, b) => s + b.size, 0); }
  dispose() {
    this.bulk?.setEddyViscosity(); this.sst?.dispose(); this.transport?.dispose(); this.bulk?.dispose();
    for (const b of Object.values(this.checkpoints)) b.destroy(); this.scalarCheckpoint?.destroy(); this.ready = false;
  }
}
