import { CompositeGpuPressureSolver } from "./CompositeGpuPressureSolver.js?v=20261022-momentum1";
import { CompositeMomentumTransport } from './CompositeMomentumTransport.js?v=20261022-momentum1';
import { createAmrPredictorBatch } from './AmrPredictorBatch.js';
import {resolveExplicitTimeStep} from './ExplicitDiffusionPolicy.js';

export function resolveCompositeMomentumTransport(options = {}) {
  if (options.compositeMomentumTransport != null) return options.compositeMomentumTransport;
  // Local composite transport must trace the projected face field, not the
  // independently reconstructed cell velocity. Keep distributed policy intact.
  if (options.computeMode === 'distributed') return undefined;
  if (options.groundEnabled === true && options.groundFaceNoSlip === false) return 'bfecc';
  return 'muscl';
}

export function usesConservativeCompositeTransport(options = {}) {
  if (options.compositeMomentumTransport != null) return options.compositeMomentumTransport === 'muscl';
  // The face-wall path keeps its adjacent fluid centres as unknowns. They are
  // not a divergence-free advecting field: transport must use projected faces.
  return options.groundEnabled === true && options.groundFaceNoSlip === true;
}

export function resolveCompositeTimeStep(plan, solverOptions = {}) {
  const requestedDt = Number(solverOptions.dt ?? .01);
  const inletSpeed = Math.abs(Number(solverOptions.inletSpeed ?? 1));
  const cflTarget = Number(solverOptions.cflTarget ?? 1);
  const patchDx = Array.isArray(plan?.patches)
    ? plan.patches.reduce(
        (minimum, patch) => Math.min(minimum, Number(patch?.dx) || Infinity),
        Infinity,
      )
    : Infinity;
  const finestDx = Math.max(
    1e-12,
    Math.min(
      Number(plan?.finestDx) || Infinity,
      patchDx,
      Number(plan?.base?.dx || plan?.base?.domain?.cellSize) || Infinity,
    ),
  );
  return resolveExplicitTimeStep({...solverOptions, dt:requestedDt, dx:finestDx,
    inletSpeed, cflTarget, autoTimeStep:true, minDt:0,
    maxDt:Math.min(requestedDt, Number(solverOptions.maxDt ?? requestedDt))}).dt;
}

// One common time increment, after read-only halo/rate preparation and before
// ANY physical transport/predictor stage. Never
// let an individual block shorten its dt after its neighbours have advanced.
export function synchronizeExplicitCompositeTimeStep(solvers, {faceAdvectionRate}={}) {
  if (!solvers.length) throw new Error('Explicit AMR requires block solvers.');
  const decisions=solvers.map(solver=>resolveExplicitTimeStep({...solver.options,autoTimeStep:true,
    maxDt:solver.options.maxDt??solver.options.dt}, {maxSpeed:solver.lastDiagnostics?.maxSpeed??0,
      ...(solver.autoTimeStepEvidence?.step===solver.stepCount && solver.autoTimeStepEvidence?.generation===(solver.fieldGeneration||0)?solver.autoTimeStepEvidence:{}),
      ...(faceAdvectionRate===undefined?{}:{authoritativeFaceRate:faceAdvectionRate})}));
  const common=decisions.reduce((minimum,d)=>Math.min(minimum,d.dt),Infinity);
  for (const [index,solver] of solvers.entries()) {
    solver.options.dt = common;
    solver.options.autoTimeStep = false;
    solver.compositeTimeStepDecision={...decisions[index],dt:common,maximumDt:common,step:solver.stepCount};
  }
  return common;
}

export function orderCompositePatches(patches) {
  const remaining = [...patches];
  const ordered = [];
  const completedIds = new Set(["adaptive-base"]);
  while (remaining.length) {
    const ready = remaining
      .filter((patch) => completedIds.has(patch.parentId || "adaptive-base"))
      .sort((left, right) => (
        Number(left.level || 0) - Number(right.level || 0) ||
        Number(left.surfaceCoverage !== false) - Number(right.surfaceCoverage !== false) ||
        String(left.id).localeCompare(String(right.id))
      ));
    if (!ready.length) {
      remaining.sort((left, right) => Number(left.level || 0) - Number(right.level || 0));
      ordered.push(...remaining);
      break;
    }
    for (const patch of ready) {
      ordered.push(patch);
      completedIds.add(patch.id);
      remaining.splice(remaining.indexOf(patch), 1);
    }
  }
  return ordered;
}

function coreBoundsForSolver(patch, solver) {
  const dx = Math.max(
    1e-12,
    Number(patch?.dx ?? solver?.domain?.cellSize ?? solver?.options?.dx) || 0,
  );
  const halo = patch
    ? Math.max(0, Math.floor(Number(patch.haloCells ?? solver?.options?.fixedHaloCells) || 0))
    : 0;
  const storageOrigin = solver?.domain?.origin || { x: 0, y: 0, z: 0 };
  const storageGrid = solver?.grid || { x: 0, y: 0, z: 0 };
  const coreGrid = patch?.grid || {
    x: Math.max(0, Number(storageGrid.x) - halo * 2),
    y: Math.max(0, Number(storageGrid.y) - halo * 2),
    z: Math.max(0, Number(storageGrid.z) - halo * 2),
  };
  const origin = patch?.domain?.origin || {
    x: Number(storageOrigin.x) + halo * dx,
    y: Number(storageOrigin.y) + halo * dx,
    z: Number(storageOrigin.z) + halo * dx,
  };
  return {
    min: { ...origin },
    max: {
      x: Number(origin.x) + Number(coreGrid.x) * dx,
      y: Number(origin.y) + Number(coreGrid.y) * dx,
      z: Number(origin.z) + Number(coreGrid.z) * dx,
    },
    dx,
  };
}

function boundsOverlapWithVolume(left, right) {
  const tolerance = Math.max(left.dx, right.dx) * 1e-5;
  return ["x", "y", "z"].every((axis) => (
    Math.min(left.max[axis], right.max[axis]) -
      Math.max(left.min[axis], right.min[axis]) > tolerance
  ));
}

export async function advanceCompositeAmrGpuResident({
  plan,
  runtimeCache,
  baseSolver,
  steps = 1,
  correctionCycles = 1,
  advanceBaseResident = null,
  completedGlobalSteps = 0,
  targetGlobalSteps = null,
  onProgress = null,
  onStepStart = null,
} = {}) {
  if (!plan?.adaptive || !Array.isArray(plan.patches) || !plan.patches.length) return null;
  if (!runtimeCache?.solvers ||
      !baseSolver?.restrictFieldsFromSolverGpu ||
      !baseSolver?.refluxFieldsFromSolverGpu ||
      typeof advanceBaseResident !== "function") {
    throw new Error("GPU-resident AMR advance requires prepared block solvers and a GPU base solver.");
  }

  const stepCount = Math.max(1, Math.floor(Number(steps) || 1));
  const workingPatches = orderCompositePatches(plan.patches);
  const deepestFirst = [...workingPatches].sort((left, right) => (
    Number(right.level || 0) - Number(left.level || 0) ||
    String(right.id).localeCompare(String(left.id))
  ));
  const solverByPatchId = new Map();
  for (const patch of workingPatches) {
    const entry = runtimeCache.solvers.get(patch.id);
    if (!entry?.solver) throw new Error(`Prepared AMR solver is missing for ${patch.id}.`);
    solverByPatchId.set(patch.id, entry.solver);
  }
  const allSolvers = [baseSolver, ...solverByPatchId.values()];
  const singleCompositeSupported = allSolvers.every((solver) => (
    typeof solver?.advancePredictorAsync === "function" &&
    typeof solver?.completeExternalProjectionAsync === "function"
  ));
  let compositePressure = null;
  if (singleCompositeSupported) {
    compositePressure = runtimeCache.compositePressureProjector;
    if (!compositePressure) {
      compositePressure = new CompositeGpuPressureSolver({
        plan,
        runtimeCache,
        baseSolver,
        options: baseSolver.options,
      });
      await compositePressure.initialize();
      runtimeCache.compositePressureProjector = compositePressure;
    } else {
      compositePressure.setOptions(baseSolver.options);
    }
  }
  const incompatibleCleanupEnabled = [baseSolver, ...solverByPatchId.values()].some((solver) => (
    solver?.options && solver.options.massConservationEnabled !== false
  ));
  if (compositePressure?.topology?.cutCell) {
    throw new Error('Static Cut-cell is an isolated prototype; the block IBM/RANS predictor is not yet cut-cell compatible. Use the experimental validation driver, not the standard AMR stepper.');
  }
  if (incompatibleCleanupEnabled) {
    throw new Error(
      "Coupled AMR must disable the redundant block-local mass cleanup; the primary PCG projection and conservative reflux remain enabled.",
    );
  }

  const parentSolverFor = (patch) => (
    patch.parentId && solverByPatchId.has(patch.parentId)
      ? solverByPatchId.get(patch.parentId)
      : baseSolver
  );
  const restrictionTargetsByPatchId = new Map();
  for (const patch of workingPatches) {
    const nominalParent = parentSolverFor(patch);
    const level = Math.max(1, Math.floor(Number(patch.level) || 1));
    if (level === 1) {
      restrictionTargetsByPatchId.set(patch.id, [baseSolver]);
      continue;
    }
    const childBounds = coreBoundsForSolver(patch, solverByPatchId.get(patch.id));
    const targets = [];
    for (const candidate of workingPatches) {
      if (Math.floor(Number(candidate.level) || 0) !== level - 1) continue;
      const candidateSolver = solverByPatchId.get(candidate.id);
      if (!candidateSolver) continue;
      const candidateBounds = coreBoundsForSolver(candidate, candidateSolver);
      if (boundsOverlapWithVolume(childBounds, candidateBounds)) targets.push(candidateSolver);
    }
    if (!targets.includes(nominalParent)) targets.push(nominalParent);
    restrictionTargetsByPatchId.set(patch.id, [...new Set(targets)]);
  }
  const restrictionTargetCount = [...restrictionTargetsByPatchId.values()].reduce(
    (total, targets) => total + targets.length,
    0,
  );
  const exchangeParentHalos = async () => {
    let completedLevel = null;
    let encoder = runtimeCache.bufferArena ? baseSolver.device.createCommandEncoder({label:'AMR batched halo prolongation'}) : null;
    let encoded = 0;
    const flush = () => {
      if (!encoder || !encoded) return;
      baseSolver.device.queue.submit([encoder.finish()]);
      encoder = baseSolver.device.createCommandEncoder({label:'AMR batched halo prolongation'});
      encoded = 0;
    };
    for (const patch of workingPatches) {
      const level = Math.max(1, Math.floor(Number(patch.level) || 1));
      if (completedLevel !== null && level !== completedLevel && compositePressure?.solveCount > 0) {
        flush();
        // Restore true same-level parent neighbors before a finer child samples
        // their halos. Synchronizing only after all levels is too late.
        const synchronization = await compositePressure.synchronizeLocalCopies({ wait: false });
        if (synchronization.applied) {
          sameLevelHaloSynchronizationPasses += 1;
          sameLevelHaloCopies += synchronization.sameLevelHaloCopies;
        }
      }
      const childSolver = solverByPatchId.get(patch.id);
      childSolver.copyFieldsFromSolverGpu(parentSolverFor(patch), {
        haloOnly: true,
        haloCells: patch.haloCells,
        encoder,
      });
      encoded += 1;
      completedLevel = level;
    }
    flush();
  };
  const restrictCoveredParents = () => {
    for (const patch of deepestFirst) {
      const childSolver = solverByPatchId.get(patch.id);
      for (const parentSolver of restrictionTargetsByPatchId.get(patch.id)) {
        parentSolver.restrictFieldsFromSolverGpu(childSolver, { haloCells: patch.haloCells });
        // Composite faceFlux owns the conservative shared subface fluxes.
        // Keep restricted covered-cell averages for prolongation/diffusion;
        // legacy cell-velocity face matching corrupts those stencil values.
      }
    }
  };
  // The leaf graph performs one global pressure projection. The optional
  // post-boundary wide-stencil cleanup is intentionally disabled for AMR:
  // its correction pressure has a zero Dirichlet value in fixed halos, which
  // creates an incompatible second pressure boundary at every nested level.
  const requestedCycles = Math.max(1, Math.floor(Number(correctionCycles) || 1));
  const cycles = 1;
  let latestCompositeSolve = null;
  let innerScalarChecks = 0;
  let sameLevelHaloSynchronizationPasses = 0;
  let sameLevelHaloCopies = 0;
  const conservativeTransportRequested = usesConservativeCompositeTransport(baseSolver.options);
  let transportSteps = 0, transportSubsteps = 0, transportBootstrapSteps = 0, lastTransport = null;
  const windowStarted = globalThis.performance?.now?.() ?? Date.now();
  if (completedGlobalSteps === 0) onStepStart?.();
  for (let globalStep = 0; globalStep < stepCount; globalStep += 1) {
    // Sample every child halo from the common t^n state before any block advances.
    await exchangeParentHalos();
    // Parent prolongation is still required where a child borders a coarser
    // leaf. At overlapping face/edge blocks, however, the true neighbor is a
    // same-level leaf. Restore those halo values from the persistent global
    // composite field so a coarse parent interpolation cannot enter transport.
    if (compositePressure?.solveCount > 0) {
      const synchronization = await compositePressure.synchronizeLocalCopies({ wait: false });
      if (synchronization.applied) {
        sameLevelHaloSynchronizationPasses += 1;
        sameLevelHaloCopies += synchronization.sameLevelHaloCopies;
      }
    }
    const absoluteStep = completedGlobalSteps + globalStep + 1;
    // Read-only rates after halo synchronization, before ANY physical stage.
    await Promise.all(allSolvers.map(s=>s.measureTimeStepRatesAsync?.()));
    let faceAdvectionRate;
    const faceReady=compositePressure?.faceFluxHistoryValid && compositePressure.solveCount>0 &&
      compositePressure.topology.sources.every(source=>compositePressure.sourceFieldGenerations.get(source.id)===(Number(source.solver.fieldGeneration)||0));
    if(conservativeTransportRequested && faceReady){
      runtimeCache.compositeMomentumTransport ||= await new CompositeMomentumTransport(compositePressure).initialize();
      faceAdvectionRate=await runtimeCache.compositeMomentumTransport.measureCurrentFaceRate();
    }
    synchronizeExplicitCompositeTimeStep(allSolvers,{faceAdvectionRate});
    if (compositePressure) {
      const projectedFaceReady = compositePressure.faceFluxHistoryValid && compositePressure.solveCount > 0 &&
        compositePressure.topology.sources.every(source => compositePressure.sourceFieldGenerations.get(source.id) ===
          (Number(source.solver.fieldGeneration) || 0));
      const externalAdvection = conservativeTransportRequested && projectedFaceReady;
      if (externalAdvection) {
        if (!runtimeCache.compositeMomentumTransport) {
          runtimeCache.compositeMomentumTransport = await new CompositeMomentumTransport(compositePressure).initialize();
        }
        lastTransport = await runtimeCache.compositeMomentumTransport.advance({onTimeStepLimit:dt=>{
          if(allSolvers.some(s=>dt<Number(s.options.minDt??0)))throw new Error('Face CFL requires common dt below minDt.');
          for(const solver of allSolvers)solver.options.dt=dt;
        }});
        transportSteps++; transportSubsteps += lastTransport.substeps;
        await compositePressure.synchronizeLocalCopies({ wait: false });
        // Diffusion/IBM must see one advected stage on both sides of every
        // block interface. Reuse the existing covered-parent and halo paths.
        restrictCoveredParents(); await exchangeParentHalos();
        await compositePressure.synchronizeLocalCopies({ wait: false });
      } else if (conservativeTransportRequested) transportBootstrapSteps++;
      const predictorBatch = runtimeCache.bufferArena ? createAmrPredictorBatch(baseSolver.device) : null;
      await baseSolver.advancePredictorAsync({ wait: false, skipAdvection: externalAdvection, encoder:predictorBatch?.encoderForBlock() });
      for (const patch of workingPatches) {
        await solverByPatchId.get(patch.id).advancePredictorAsync({ wait: false, skipAdvection: externalAdvection, encoder:predictorBatch?.encoderForBlock() });
      }
      predictorBatch?.submit();
      latestCompositeSolve = await compositePressure.project({ wait: false });
      innerScalarChecks += latestCompositeSolve.cpuConvergenceChecks || 0;
      for (const solver of allSolvers) solver.lastPressureSolve = latestCompositeSolve;
      const preserveProjectedVelocity = baseSolver.options.compositePreserveProjectedVelocity !== false;
      await baseSolver.completeExternalProjectionAsync({ wait: false, applyIbm: false, preserveProjectedVelocity });
      for (const patch of workingPatches) {
        await solverByPatchId.get(patch.id).completeExternalProjectionAsync({
          wait: false,
          applyIbm: false,
          preserveProjectedVelocity,
        });
      }
      // Covered parent cells are not pressure unknowns. Populate them only for
      // downstream visualization and the next parent-halo interpolation.
      restrictCoveredParents();
    } else {
      await advanceBaseResident(1, {
        completedSteps: absoluteStep - 1,
        targetSteps: targetGlobalSteps,
        compositeStep: globalStep + 1,
        compositeStepCount: stepCount,
        reportProgress: globalStep + 1 === stepCount,
      });
      for (const patch of workingPatches) {
        await solverByPatchId.get(patch.id).advanceAsync(1);
      }

      // Legacy fallback for test doubles and older GPU implementations.
      for (const patch of deepestFirst) {
        const childSolver = solverByPatchId.get(patch.id);
        for (const parentSolver of restrictionTargetsByPatchId.get(patch.id)) {
          parentSolver.restrictFieldsFromSolverGpu(childSolver, {
            haloCells: patch.haloCells,
          });
          parentSolver.refluxFieldsFromSolverGpu(childSolver, {
            haloCells: patch.haloCells,
          });
        }
      }
    }

    if (globalStep + 1 === stepCount) {
      onProgress?.({
        stage: "composite-resident-solve",
        completedBlocks: workingPatches.length,
        totalBlocks: workingPatches.length,
        completedGlobalSteps: absoluteStep,
        targetSteps: targetGlobalSteps,
      });
    }
  }

  await baseSolver.device.queue.onSubmittedWorkDone();
  const windowCompleted = globalThis.performance?.now?.() ?? Date.now();
  const gpuResidentWindowWallTimeMs = Math.max(0, windowCompleted - windowStarted);
  if (compositePressure && latestCompositeSolve) {
    latestCompositeSolve = {
      ...latestCompositeSolve,
      ...await compositePressure.readPcgState(),
    };
    compositePressure.lastSolve = { ...latestCompositeSolve };
    for (const solver of allSolvers) solver.lastPressureSolve = latestCompositeSolve;
  }
  return {
    gpuResident: true,
    method: compositePressure
      ? "gpu-single-composite-leaf-fvm-poisson"
      : "gpu-coupled-amr-primary-pcg-with-face-flux-reflux",
    steps: stepCount,
    blockCount: workingPatches.length,
    correctionCycles: cycles,
    requestedCorrectionCycles: requestedCycles,
    synchronizedTimeIntegration: true,
    haloExchangeIntervalSteps: 1,
    fluxRefluxIntervalSteps: 1,
    pressureCoupling: compositePressure
      ? "single-global-leaf-poisson"
      : "per-block-primary-pcg+post-projection-face-flux-match",
    haloPasses: (stepCount + transportSteps) * workingPatches.length,
    restrictionPasses: (stepCount + transportSteps) * restrictionTargetCount,
    refluxPasses: compositePressure ? 0 : (stepCount + transportSteps) * restrictionTargetCount,
    overlapParentSynchronizationPasses:
      (stepCount + transportSteps) * Math.max(0, restrictionTargetCount - workingPatches.length),
    sameLevelHaloSynchronizationPasses,
    sameLevelHaloCopies,
    primaryPressureProjectionPasses: compositePressure
      ? stepCount
      : stepCount * (workingPatches.length + 1),
    redundantMassCleanupPasses: 0,
    fullFieldReadbacks: 0,
    scalarDiagnosticReadbacks: (compositePressure ? 1 : 0) + innerScalarChecks + transportSteps,
    gpuSynchronizationPoints: 1 + innerScalarChecks + transportSteps,
    momentumTransport: { method: transportSteps ? 'composite-muscl-ssprk2' : 'block-bfecc',
      steps: transportSteps, substeps: transportSubsteps, bootstrapSteps: transportBootstrapSteps, last: lastTransport },
    gpuResidentWindowWallTimeMs,
    gpuResidentMillisecondsPerStep: gpuResidentWindowWallTimeMs / stepCount,
    compositeTopology: compositePressure?.getDiagnostics?.() || null,
    pressureSolve: latestCompositeSolve,
  };
}
