import { CompositeGpuMultigrid } from './CompositeGpuMultigrid.js';
import { MultigridMemoryError } from './CompositeMultigridHierarchy.js';

export function resolveCompositePreconditioner(options = {}) {
  // Keep diagnostic API aliases and the low-level Jacobi default compatible.
  const requested = options.compositePreconditioner ?? options.experimentalCompositePreconditioner ?? 'jacobi';
  if (!['auto', 'jacobi', 'aggregation-mg'].includes(requested)) {
    throw new Error('Unknown composite pressure preconditioner: ' + requested);
  }
  return {
    requested,
    multigrid: { ...(options.compositeMultigrid ?? options.experimentalCompositeMultigrid ?? {}) },
  };
}

export async function initializeCompositePreconditioner(projector, selection, Factory = CompositeGpuMultigrid) {
  if (selection.requested === 'jacobi') return { preconditioner: null, warnings: [] };
  let candidate;
  try {
    const options = { ...selection.multigrid };
    const maximum = projector.options?.compositeMaximumGpuBytes || 0;
    if (maximum > 0) {
      const remaining = Math.floor(maximum - projector.getDiagnostics().totalRequestedGpuBufferBytes);
      if (remaining <= 0) throw new MultigridMemoryError('No GPU memory budget remains for multigrid');
      const additional = options.maximumGpuBytes ?? 0;
      if (!(Number.isFinite(additional) && additional >= 0)) throw new Error('Invalid multigrid GPU memory budget');
      options.maximumGpuBytes = additional === 0 ? remaining : Math.min(additional, remaining);
    }
    candidate = new Factory(projector, options);
    await candidate.initialize();
    return { preconditioner: candidate, warnings: [] };
  } catch (error) {
    candidate?.dispose();
    // Only memory capacity may select Jacobi. Unsupported physics and bugs stop.
    if (selection.requested !== 'auto' || !(error instanceof MultigridMemoryError)) {
      error.compositePressureFailure = true;
      throw error;
    }
    return {
      preconditioner: null,
      warnings: ['MG-PCG memory limit; using Jacobi-PCG: ' + error.message],
    };
  }
}

export function enforceCompositeGpuBudget(projector, maximum = 0, reservedBytes = 0) {
  if (!(Number.isFinite(maximum) && maximum >= 0 && Number.isFinite(reservedBytes) && reservedBytes >= 0)) {
    throw new Error('Invalid simulation GPU buffer budget');
  }
  const requested = projector.getDiagnostics().totalRequestedGpuBufferBytes + reservedBytes;
  if (!maximum || requested <= maximum) return requested;
  const mgBytes = projector.preconditioner?.gpuBytes() || 0;
  if (projector.preconditionerSelection?.requested === 'auto' && mgBytes > 0 &&
      requested - mgBytes <= maximum && projector.solveCount === 0) {
    projector.preconditioner.dispose();
    projector.preconditioner = null;
    projector.preconditionerWarnings.push('MG-PCG memory limit; using Jacobi-PCG: total simulation GPU buffer budget would be exceeded');
    return requested - mgBytes;
  }
  throw new MultigridMemoryError(`Simulation needs ${Math.ceil(requested / 1048576)} MiB of GPU buffers, above the configured ${Math.floor(maximum / 1048576)} MiB budget. Reduce Maximum Cells.`);
}
