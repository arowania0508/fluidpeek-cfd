(function registerGpuResources(root) {
  if (root.FluidPeekGpuResources) return;
  const states = new WeakMap();
  const regions = new WeakMap();
  let shared = null, pending = null;
  const align = size => Math.max(4, Math.ceil(size / 4) * 4);
  function adapterRequestOptions(navigatorInfo = root.navigator) {
    const platform = navigatorInfo?.userAgentData?.platform || navigatorInfo?.platform || navigatorInfo?.userAgent || '';
    // Chromium ignores this hint on Windows; retain GPU preference elsewhere.
    return /Windows|Win32|Win64|WinCE/i.test(platform) ? {} : {powerPreference:'high-performance'};
  }
  class GpuMemoryError extends Error {
    constructor(message) {
      super(message + ' Reduce Maximum Cells, close other GPU-heavy applications, and retry.');
      this.name = 'GpuMemoryError';
      this.gpuMemoryFailure = true;
    }
  }
  function memorySnapshot(device) {
    const state = states.get(device);
    if (!state) return null;
    const categories = {};
    for (const item of state.records.values()) categories[item.category] = (categories[item.category] || 0) + item.bytes;
    return { currentBytes:state.current, peakBytes:state.peak, bufferCount:state.records.size,
      categories, buffers:[...state.records.values()].map(item => ({...item})),
      scope:'Logical requested buffer bytes on the shared CFD device, not measured physical VRAM; renderer, deferred destruction and driver allocations excluded.' };
  }
  function deviceDiagnostics(device) {
    const state = states.get(device);
    if (!state) return null;
    const {buffers, ...memory} = memorySnapshot(device);
    return {loss:state.loss ? {...state.loss} : null,
      uncapturedErrors:state.uncapturedErrors.map(item=>({...item})),memory:{...memory,peakScope:'shared-device-lifetime'}};
  }
  function isUnrecoverableGpuError(error, device) {
    if (states.get(device)?.loss) return true;
    const seen = new Set(), pending = [error];
    while (pending.length && seen.size < 12) {
      const item = pending.pop();
      if (!item || seen.has(item)) continue;
      seen.add(item);
      if (item.gpuMemoryFailure || item.amrBufferLayoutFailure || /(?:\[Device\]|GPU\s+device|device)\s+(?:is\s+|was\s+)?lost|MakeResident.*failed|excessive video memory usage/i.test(String(item.message || ''))) return true;
      pending.push(item.cause, item.recoveryError);
    }
    return false;
  }
  function category(label) {
    if (/readback|read buffer/i.test(label)) return 'readback';
    if (/multigrid/i.test(label)) return 'multigrid';
    if (/cut SST/i.test(label)) return 'cut-cell-sst';
    if (/cut-wall|cut-cell/i.test(label)) return 'cut-cell';
    if (/composite/i.test(label)) return 'composite';
    if (/SST|turbulence/i.test(label)) return 'block-sst';
    return 'block-and-other';
  }
  function createBufferRegion(buffer, offset, size, label = buffer.label) {
    if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(size) || offset < 0 || size <= 0 || offset + size > buffer.size) {
      throw new RangeError('Invalid AMR buffer region');
    }
    const record = {buffer, offset, size, released:false};
    const region = Object.freeze({size, usage:buffer.usage, label,
      destroy() { record.released = true; }});
    regions.set(region, record);
    return region;
  }
  function regionError(message) {
    const error = new RangeError(message);
    error.amrBufferLayoutFailure = true;
    return error;
  }
  function underlyingBuffer(buffer) { return regions.get(buffer)?.buffer || buffer; }
  function bufferRange(buffer, offset = 0, size = undefined) {
    const region = regions.get(buffer);
    if (!region) return {buffer, offset, size};
    const bytes = size === undefined ? region.size - offset : size;
    if (region.released || !Number.isSafeInteger(offset) || !Number.isSafeInteger(bytes) || offset < 0 || bytes < 0 || offset + bytes > region.size) {
      throw regionError('Access outside AMR buffer region: ' + buffer.label);
    }
    return {buffer:region.buffer, offset:region.offset + offset, size:bytes};
  }
  function regionBinding(resource) {
    if (!resource || !regions.has(resource.buffer)) return resource;
    return bufferRange(resource.buffer, resource.offset || 0, resource.size);
  }
  function regionEncoder(encoder) {
    const methods = new Map();
    return new Proxy(encoder, {get(target, key) {
      if (key === 'copyBufferToBuffer') return (...args) => {
        if (!args.some(value => regions.has(value))) return target.copyBufferToBuffer(...args);
        const [source, sourceOffset, destination, destinationOffset, requested] = typeof args[1] === 'number'
          ? args : [args[0], 0, args[1], 0, args[2]];
        const size = requested === undefined ? source.size - sourceOffset : requested;
        const a = bufferRange(source, sourceOffset, size), b = bufferRange(destination, destinationOffset, size);
        return target.copyBufferToBuffer(a.buffer, a.offset, b.buffer, b.offset, size);
      };
      if (key === 'clearBuffer') return (buffer, ...args) => {
        if (!regions.has(buffer)) return target.clearBuffer(buffer, ...args);
        const [offset = 0, size = undefined] = args;
        const r = bufferRange(buffer, offset, size);
        return target.clearBuffer(r.buffer, r.offset, r.size);
      };
      const value = Reflect.get(target, key, target);
      if (typeof value !== 'function') return value;
      if (!methods.has(key)) methods.set(key, value.bind(target));
      return methods.get(key);
    }});
  }
  function trackDevice(raw) {
    if (states.has(raw)) return states.get(raw).device;
    const state = {records:new Map(),current:0,peak:0,serial:0,loss:null,uncapturedErrors:[]};
    const methods = new Map();
    const queueMethods = new Map();
    const queue = raw.queue && new Proxy(raw.queue, {get(target, key) {
      if (key === 'writeBuffer') return (buffer, offset, data, dataOffset = 0, size = undefined) => {
        if (!regions.has(buffer)) return target.writeBuffer(buffer, offset, data, dataOffset, size);
        const elementBytes = data.BYTES_PER_ELEMENT || 1;
        const bytes = size === undefined ? data.byteLength - dataOffset * elementBytes : size * elementBytes;
        const r = bufferRange(buffer, offset, bytes);
        return target.writeBuffer(r.buffer, r.offset, data, dataOffset, size);
      };
      const value = Reflect.get(target, key, target);
      if (typeof value !== 'function') return value;
      if (!queueMethods.has(key)) queueMethods.set(key, value.bind(target));
      return queueMethods.get(key);
    }});
    const device = new Proxy(raw, {get(target,key) {
      if (key === 'queue') return queue;
      if (key === 'createBindGroup') return descriptor => raw.createBindGroup({...descriptor,
        entries:Array.from(descriptor.entries, entry => ({...entry, resource:regionBinding(entry.resource)}))});
      if (key === 'createCommandEncoder') return descriptor => regionEncoder(raw.createCommandEncoder(descriptor));
      if (key === 'createBuffer') return descriptor => {
        const size = Number(descriptor.size), storage = !!(descriptor.usage & 128);
        if (!Number.isSafeInteger(size) || size < 0) throw new Error('Invalid GPU buffer byte length');
        if (size > raw.limits.maxBufferSize || (storage && size > raw.limits.maxStorageBufferBindingSize))
          throw new GpuMemoryError(`${descriptor.label || 'GPU buffer'} needs ${size} bytes, above the device buffer/binding limit.`);
        const buffer = raw.createBuffer(descriptor), id = ++state.serial;
        state.records.set(id,{id,label:descriptor.label || 'unlabelled buffer',bytes:size,category:category(descriptor.label || '')});
        state.current += size; state.peak = Math.max(state.peak,state.current);
        const destroy = buffer.destroy.bind(buffer); let destroyed = false;
        // Return the native GPUBuffer, not a proxy, so WebIDL bindings remain valid.
        Object.defineProperty(buffer,'destroy',{value(){
          if (!destroyed) { destroyed = true; state.records.delete(id); state.current -= size; }
          destroy();
        }});
        return buffer;
      };
      const value = Reflect.get(target,key,target);
      if (typeof value !== 'function') return value;
      if (!methods.has(key)) methods.set(key,value.bind(target));
      return methods.get(key);
    }});
    state.device=device;
    states.set(raw,state); states.set(device,state);
    raw.lost?.then(info=>{
      state.loss={reason:String(info?.reason||'unknown'),message:String(info?.message||'').slice(0,4096),atUtc:new Date().toISOString()};
    }).catch(()=>{});
    raw.addEventListener?.('uncapturederror',event=>{
      state.uncapturedErrors.push({name:String(event.error?.name||event.error?.constructor?.name||'GPUError'),
        message:String(event.error?.message||'').slice(0,4096),atUtc:new Date().toISOString()});
      if(state.uncapturedErrors.length>12)state.uncapturedErrors.shift();
    });
    return device;
  }
  async function getContext({gpu=root.navigator?.gpu}={}) {
    if (shared) return shared;
    if (pending) return pending;
    pending = (async()=>{
      if (!gpu) throw new Error('WebGPU is unavailable');
      let adapter = await gpu.requestAdapter(adapterRequestOptions());
      if (!adapter) throw new Error('No WebGPU adapter was found');
      const requiredLimits = {};
      for (const name of ['maxBufferSize','maxStorageBufferBindingSize']) {
        const value = Number(adapter.limits[name]);
        if (value > 0) requiredLimits[name] = value;
      }
      let raw, limitFallback = null;
      try { raw = await adapter.requestDevice({requiredLimits}); }
      catch (error) {
        // A consumed adapter cannot be used for a second device request.
        adapter = await gpu.requestAdapter(adapterRequestOptions());
        if (!adapter) throw error;
        raw = await adapter.requestDevice();
        limitFallback = error?.message || String(error);
      }
      const context = {adapter,device:trackDevice(raw),pipelines:null,requestedLimits:requiredLimits,limitFallback};
      shared = context;
      raw.lost.then(()=>{ if (shared === context) shared = null; });
      return context;
    })();
    try { return await pending; } finally { pending = null; }
  }
  async function allocationScope(device, allocate) {
    const created = [], original = device.createBuffer;
    // A per-scope facade captures partially allocated object literals as well.
    const scoped = new Proxy(device,{get(target,key){
      if (key === 'createBuffer') return descriptor => {const b=original(descriptor);created.push(b);return b;};
      const value=Reflect.get(target,key,target);return typeof value==='function'?value.bind(target):value;
    }});
    device.pushErrorScope('out-of-memory'); device.pushErrorScope('validation');
    let result, failure;
    try { result = allocate(scoped); } catch (error) { failure = error; }
    const validationPromise = device.popErrorScope(), memoryPromise = device.popErrorScope();
    let validation, memory;
    try { [validation,memory] = await Promise.all([validationPromise,memoryPromise]); }
    catch (error) { failure ||= error; }
    if (failure || validation || memory) {
      for (const buffer of created) buffer.destroy();
      if (memory) throw new GpuMemoryError(memory.message || 'GPU buffer allocation failed.');
      throw failure || new Error('GPU buffer validation failed: ' + validation.message);
    }
    return result;
  }
  function estimateMemory({allocatedCells=0,leafCells=allocatedCells,edgeCount=Math.ceil(leafCells*8),
    wallFaces=Math.ceil(leafCells*.02),wallStencilEntries=wallFaces*32,boundaryMethod='ibm',
    pressurePreconditioner='auto',conservativeTransport=true,affineVelocity=false,
    multigridBytes=null,reuseWorkspaces=true,sparseWallMoments=true,zeroExteriorTraction=true}={}) {
    const a=Math.ceil(allocatedCells),n=Math.ceil(leafCells),e=Math.ceil(edgeCount),w=Math.ceil(wallFaces),s=Math.ceil(wallStencilEntries);
    if (![a,n,e,w,s].every(v=>Number.isSafeInteger(v)&&v>=0)) throw new Error('Invalid memory-estimate counts');
    const cut=boundaryMethod==='cut-cell',buffers=[];
    const add=(category,label,size,count=1)=>{buffers.push({category,label,bytes:align(size),count});};
    add('blocks','block velocity / BFECC / SST',16*a,5);
    add('blocks','block scalar workspaces / mask / SDF',4*a,10);
    add('blocks','block reductions',16*Math.ceil(a/256),2);
    add('mapping','gather and scatter maps',4*a,2);
    add('pressure','cell topology',32*n); add('pressure','directed face topology',16*e);
    add('pressure','current and previous velocity',16*n,2);
    add('pressure','compensated pressure high/low',8*n);
    add('pressure','RHS, base RHS, operator residual and four PCG fields',4*n,7);
    const momentRows=sparseWallMoments?Math.min(n,w+1):n;
    add('pressure','pressure geometry positions',cut?16*n+16*e+48*momentRows:16*n);
    add('pressure','pressure gradient weights',12*e);add('pressure','pressure gradient',16*n);
    add('pressure','face flux and nonorthogonal face correction',4*e,2);
    add('pressure','PCG reductions',16*Math.ceil(n/256)*256/255);
    if (affineVelocity) add('pressure','affine velocity gradient',48*n);
    if (conservativeTransport) {
      if(!cut||!reuseWorkspaces)add('transport','SSPRK2 stage',16*n);
      add('transport','MUSCL velocity gradients',48*n);
      add('transport','advecting face state',4*e,2);
    }
    if(cut){
      add('wall','wall offsets',4*(n+1));add('wall','wall geometry and results',144*w+16);
      add('wall','wall stencils',16*s);add('wall','wall velocity / rollback / bulk force',16*n,3);
      if(!conservativeTransport)add('viscosity','velocity gradients',48*n);
      add('viscosity','exterior viscous traction',zeroExteriorTraction?16:16*e);
      add('viscosity','paired viscous forces',16*e);add('viscosity','zero eddy viscosity',4*n);
      add('sst','SST vector states / metrics / rates',16*n,reuseWorkspaces?8:9);
      add('sst','SST wall table',80*w);add('sst','SST gradient weights',12*(e+w));
      add('sst','SST gradients',32*n);add('sst','SST closures',64*n);add('sst','eddy viscosity',4*n);
      add('sst','paired scalar face fluxes',16*e);
      add('rollback','coupled field checkpoints',72*n+8*e);
      add('diagnostics','reduction and surface partials',48*Math.ceil(n/256)+96*Math.ceil(w/256));
    }
    if(pressurePreconditioner!=='jacobi'){
      add('multigrid','multigrid hierarchy estimate',multigridBytes??(40*n+8*e)*1.3);
      buffers.at(-1).largestBufferBytes=Math.min(buffers.at(-1).bytes,Math.max(16*n,8*e,4096));
    }
    add('controls','uniforms and scalar controls allowance',65536);
    const persistentBytes=buffers.reduce((sum,b)=>sum+b.bytes*b.count,0);
    const readbackBytes=(cut?48:40)*Math.max(n,a);
    const largestBufferBytes=Math.max(...buffers.map(b=>b.largestBufferBytes??b.bytes),(cut?48:16)*Math.max(n,a));
    return {persistentBytes,readbackBytes,peakBytes:persistentBytes+readbackBytes,largestBufferBytes,buffers,
      counts:{allocatedCells:a,leafCells:n,edgeCount:e,wallFaces:w,wallStencilEntries:s},
      cpuTypedArrayLowerBoundBytes:16*a+44*n+28*e+(cut?16*n+16*e+48*momentRows:16*n),
      estimate:true,scope:'CFD GPU buffers only; excludes renderer, driver, CPU objects and upload staging.',
      assumptions:'Before topology generation: up to one leaf per allocated cell, eight directed faces per leaf, 2% wall faces, 32 wall-stencil entries; exact counts can be supplied.'};
  }
  root.FluidPeekGpuResources=Object.freeze({GpuMemoryError,getContext,trackDevice,allocationScope,memorySnapshot,deviceDiagnostics,estimateMemory,adapterRequestOptions,isUnrecoverableGpuError,createBufferRegion,underlyingBuffer});
})(typeof globalThis!=='undefined'?globalThis:window);
