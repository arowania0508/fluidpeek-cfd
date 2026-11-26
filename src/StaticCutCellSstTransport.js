import { buildCutCellSstDistances, buildCutCellSstWallData, buildCutCellSstGradientWeights, cutCellSstShader } from './StaticCutCellSstGeometry.js';

function storage(device, label, size) {
  size = Math.max(16, size);
  if (size > device.limits.maxStorageBufferBindingSize || size > device.limits.maxBufferSize) throw new Error(label + ' exceeds GPU limits');
  return device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
}

// Opt-in leaf-resident SST-2003m. It never calls the block SST/IBM kernels and
// never replaces the existing pressure operator or the authoritative face field.
export class StaticCutCellSstTransport {
  constructor(boundary, { inflowK, inflowOmega, maximumSubsteps = 4096, cfl = .2, stageBuffer=null } = {}) {
    if (!boundary?.buffers.params || !boundary.bulkViscosity) throw new Error('SST needs initialized Cut-cell wall and bulk operators');
    if (!['no-slip', 'equilibrium'].includes(boundary.options.wallModel)) throw new Error('Explicit resolved or equilibrium SST wall treatment required');
    if (!(inflowK >= 0 && inflowOmega > 0) || ![inflowK, inflowOmega].every(Number.isFinite)) throw new Error('Explicit finite SST inflow k >= 0 and omega > 0 are required');
    if (![inflowK, inflowOmega].every(v => Number.isFinite(Math.fround(v))) || !(Math.fround(inflowOmega) > 0) || (inflowK > 0 && Math.fround(inflowK) === 0)) throw new Error('SST inflow is not representable in FP32');
    if (!(cfl > 0 && cfl <= .25) || !Number.isInteger(maximumSubsteps) || maximumSubsteps < 1 || maximumSubsteps > 16384) throw new Error('Invalid SST substep controls');
    this.boundary = boundary; this.projector = boundary.projector; this.device = boundary.device;
    this.options = { inflowK, inflowOmega, maximumSubsteps, cfl };
    this.wallModel = boundary.options.wallModel;
    this.sharedStage=stageBuffer;
    this.buffers = {}; this.pipelines = {}; this.groups = {}; this.initialized = false;
  }

  async initialize(initial = () => [this.options.inflowK, this.options.inflowOmega]) {
    if (this.initialized) return this;
    try {
    const p = this.projector, t = p.topology, d = this.device, b = this.buffers;
    this.distances = buildCutCellSstDistances(t);
    this.wallData = buildCutCellSstWallData(t, this.boundary.geometry);
    const gradientWeights = buildCutCellSstGradientWeights(t, this.boundary.geometry, this.wallModel);
    const load = async name => {
      const r = await fetch(new URL('../shaders/' + name, import.meta.url));
      if (!r.ok) throw new Error('Cannot load ' + name);
      return r.text();
    };
    const code = cutCellSstShader(await load('staticCutCellSstTransport.wgsl'), await load('staticCutCellSstSources.wgsl'), await load('staticCutCellWall.wgsl'));
    const module = d.createShaderModule({ code });
    const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
    if (errors.length) throw new Error(errors.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
    for (const entryPoint of ['wallFunction', 'gradient', 'evaluate', 'faceTransport', 'wallBoundary', 'derivative', 'euler', 'heun']) {
      this.pipelines[entryPoint] = await d.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } });
    }
    await globalThis.FluidPeekGpuResources.allocationScope(d,d=>{
    b.params = d.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    if(this.sharedStage&&this.sharedStage.size<t.cellCount*16)throw new Error('Shared SST stage buffer is too small');
    for (const name of ['state', 'stage', 'conditioned', 'old', 'checkpoint', 'metrics', 'wallRates', 'rates', 'wallFunctionData']) b[name] = name==='stage'&&this.sharedStage?this.sharedStage:storage(d, 'cut SST ' + name, t.cellCount * 16);
    b.walls = storage(d, 'cut SST physical first-point wall table', this.wallData.data.byteLength);
    b.weights = storage(d, 'cut SST neighbor and wall gradient weights', gradientWeights.byteLength);
    b.gradients = storage(d, 'cut SST scalar gradients', t.cellCount * 32);
    b.closures = storage(d, 'cut SST verified closures', t.cellCount * 64);
    b.eddyViscosity = storage(d, 'cut SST eddy viscosity', t.cellCount * 4);
    b.faces = storage(d, 'cut SST paired conservative scalar fluxes', t.edgeCount * 16);
    b.control = storage(d, 'cut SST positivity/substep control', 16);
    b.read = d.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    });
    d.queue.writeBuffer(b.metrics, 0, this.distances.data);
    d.queue.writeBuffer(b.walls, 0, this.wallData.data);
    d.queue.writeBuffer(b.weights, 0, gradientWeights);
    const values = new Float32Array(t.cellCount * 4);
    for (const c of t.cells) {
      const q = initial(c);
      if (q.length !== 2 || !(q[0] >= 0 && q[1] > 0) || !q.every(v => Number.isFinite(v) && Number.isFinite(Math.fround(v))) || !(Math.fround(q[1]) > 0) || (q[0] > 0 && Math.fround(q[0]) === 0)) throw new Error('Invalid initial SST state');
      values.set(q, c.globalIndex * 4);
    }
    d.queue.writeBuffer(b.state, 0, values);
    this.faceBuffer = p.buffers.faceFlux;
    d.pushErrorScope('validation'); this.rebuildGroups();
    const bindingError = await d.popErrorScope();
    if (bindingError) throw new Error('Cut-cell SST bindings: ' + bindingError.message);
    this.initialized = true;
    await this.refresh();
    return this;
    } catch (error) { this.dispose(); throw error; }
  }

  rebuildGroups() {
    const p = this.projector.buffers, b = this.buffers, wall = this.boundary.buffers;
    const common = [[0, b.params], [1, p.cells], [2, p.edges], [3, p.pressurePositions], [4, b.weights],
      [6, b.gradients], [7, b.closures], [8, this.boundary.bulkViscosity.buffers.gradient], [9, b.metrics],
      [10, this.faceBuffer], [11, b.faces], [12, b.rates], [13, b.control], [14, wall.offsets], [15, b.walls],
      [16, wall.stencil], [17, b.wallRates], [19, b.old], [20, b.eddyViscosity], [21, p.velocity], [22, b.wallFunctionData]];
    const used = { gradient: [0, 1, 2, 3, 4, 5, 6, 14, 15], evaluate: [0, 5, 6, 7, 8, 9, 13, 20, 22],
      faceTransport: [0, 1, 2, 3, 5, 6, 7, 10, 11], wallBoundary: [0, 5, 14, 15, 16, 17],
      derivative: [0, 1, 5, 7, 11, 12, 13, 17, 22], euler: [0, 5, 12, 13, 18], heun: [0, 5, 12, 13, 18, 19, 22],
      wallFunction: [0, 5, 13, 14, 15, 18, 21, 22] };
    const bind = (name, state, output) => this.device.createBindGroup({ layout: this.pipelines[name].getBindGroupLayout(0),
      entries: [...common, [5, state], ...(output ? [[18, output]] : [])].filter(([i]) => used[name].includes(i))
        .map(([binding, buffer]) => ({ binding, resource: { buffer } })) });
    for (const [suffix, state] of [['Current', b.state], ['Stage', b.stage]]) {
      for (const name of ['gradient', 'evaluate', 'faceTransport', 'wallBoundary', 'derivative']) this.groups[name + suffix] = bind(name, state);
      this.groups['wallFunction' + suffix] = bind('wallFunction', state, b.conditioned);
    }
    this.groups.euler = bind('euler', b.state, b.stage);
    this.groups.heun = bind('heun', b.stage, b.state);
  }

  parameters(dt) {
    const data = new ArrayBuffer(48), f = new Float32Array(data), t = this.projector.topology;
    new Uint32Array(data).set([t.cellCount, t.edgeCount, Number(this.wallModel === 'equilibrium'), 0]);
    f.set([dt, this.boundary.options.viscosity, 0, 0], 4);
    f.set([this.options.inflowK, this.options.inflowOmega, 0, 0], 8);
    this.device.queue.writeBuffer(this.buffers.params, 0, data);
  }
  dispatch(e, name, group = name) {
    const pass = e.beginComputePass({ label: 'experimental SST ' + name });
    pass.setPipeline(this.pipelines[name]); pass.setBindGroup(0, this.groups[group]);
    pass.dispatchWorkgroups(Math.ceil(this.projector.topology.cellCount / 256)); pass.end();
  }
  encodeClosure(e, suffix = 'Current') {
    if (this.wallModel === 'equilibrium') {
      this.dispatch(e, 'wallFunction', 'wallFunction' + suffix);
      e.copyBufferToBuffer(this.buffers.conditioned, 0, this.buffers[suffix === 'Current' ? 'state' : 'stage'], 0, this.projector.topology.cellCount * 16);
    }
    this.dispatch(e, 'gradient', 'gradient' + suffix);
    this.dispatch(e, 'evaluate', 'evaluate' + suffix);
  }
  encodeRates(e, suffix) {
    this.encodeClosure(e, suffix);
    for (const name of ['faceTransport', 'wallBoundary', 'derivative']) this.dispatch(e, name, name + suffix);
  }
  async control(e) {
    const b = this.buffers;
    e.copyBufferToBuffer(b.control, 0, b.read, 0, 16); this.device.queue.submit([e.finish()]);
    await b.read.mapAsync(GPUMapMode.READ);
    const data = b.read.getMappedRange().slice(0); b.read.unmap();
    return { bad: new Uint32Array(data)[1], courant: new Float32Array(data)[0] };
  }
  async refresh() {
    this.boundary.validate(); this.parameters(0);
    if (this.boundary.options.wallModel !== this.wallModel) throw new Error('SST wall treatment changed; rebuild transport');
    const e = this.device.createCommandEncoder(); e.clearBuffer(this.buffers.control);
    this.boundary.bulkViscosity.encodeEvaluate(e); this.encodeClosure(e);
    const control = await this.control(e);
    if (control.bad) throw new Error('Non-finite Cut-cell SST closure');
  }
  async advance(dt, { faceFlux = this.projector.buffers.faceFlux } = {}) {
    if (!this.initialized || !(dt > 0 && Number.isFinite(dt) && Number.isFinite(Math.fround(dt)) && Math.fround(dt) > 0)) throw new Error('Invalid SST advance');
    this.boundary.validate();
    if (!this.projector.faceFluxHistoryValid || !this.projector.solveCount) throw new Error('SST transport requires projected conservative face flux');
    if (this.faceBuffer !== faceFlux) { this.faceBuffer = faceFlux; this.rebuildGroups(); }
    const d = this.device, b = this.buffers, bytes = this.projector.topology.cellCount * 16;
    this.parameters(dt);
    let e = d.createCommandEncoder(); e.clearBuffer(b.control);
    this.boundary.bulkViscosity.encodeEvaluate(e); this.encodeRates(e, 'Current');
    let status = await this.control(e);
    if (status.bad) throw new Error('Invalid Cut-cell SST transport/source rate');
    let substeps = Math.max(1, Math.ceil(status.courant / this.options.cfl)), retries = 0;
    e = d.createCommandEncoder(); e.copyBufferToBuffer(b.state, 0, b.checkpoint, 0, bytes); d.queue.submit([e.finish()]);
    while (substeps <= this.options.maximumSubsteps) {
      this.parameters(dt / substeps); e = d.createCommandEncoder(); e.clearBuffer(b.control);
      if (retries) e.copyBufferToBuffer(b.checkpoint, 0, b.state, 0, bytes);
      for (let i = 0; i < substeps; i++) {
        e.copyBufferToBuffer(b.state, 0, b.old, 0, bytes);
        this.encodeRates(e, 'Current'); this.dispatch(e, 'euler');
        this.encodeRates(e, 'Stage'); this.dispatch(e, 'heun');
      }
      this.encodeRates(e, 'Current'); status = await this.control(e);
      if (!status.bad && status.courant <= this.options.cfl * (1 + 1e-5)) {
        return { model: 'SST-2003m', substeps, retries, maximumCourant: status.courant,
          transport: 'conservative MUSCL + corrected open-face diffusion + SSPRK2',
          wallTreatment: this.wallModel === 'no-slip' ? 'resolved k=0, omega=60*nu/(beta1*y1^2)' : 'zero wall k flux; internal omega viscous/log constraint; shear-consistent limited production', clipping: false,
          exteriorProbeWalls: this.wallData.exteriorProbeWalls,
          distances: this.distances.diagnostics, gpuBytes: this.gpuBytes() };
      }
      substeps *= 2; retries++;
    }
    e = d.createCommandEncoder(); e.copyBufferToBuffer(b.checkpoint, 0, b.state, 0, bytes); d.queue.submit([e.finish()]);
    await this.refresh();
    throw new Error('Cut-cell SST positivity/stability budget exceeded; entire scalar state restored without clipping');
  }
  gpuBytes() { return Object.values(this.buffers).reduce((s, b) => s + (b===this.sharedStage?0:b.size), 0); }
  dispose() { for (const b of Object.values(this.buffers)) if(b!==this.sharedStage)b.destroy(); this.buffers = {}; this.initialized = false; }
}
