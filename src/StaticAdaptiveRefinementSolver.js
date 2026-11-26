import {
  buildMaskFromObject,
  collectExactGeometryTriangles,
} from "./GeometryMaskBuilder.js?v=20261023-geometry-bvh1";
import {
  computeCompositeSurfaceForceCoefficients,
  computeGridConvergenceReport,
} from "./SurfaceForceIntegrator.js?v=20261022-momentum1";
import { finalizeAutomaticCartesianPlan } from "./AutomaticCartesianMesher.js?v=20261022-momentum1";
import { flowAxisIndex, flowSignPositive, flowToVector } from "./config.js?v=20261018-boundary1";
import { WebGPUFluidSolver } from "./WebGPUFluidSolver.js?v=20261022-momentum1";
import { projectCompositeGrid } from "./CompositeGridSolver.js?v=20261013-amr-interface1";
import { computeConservationDiagnostics, sdfFluidFraction } from "./ConservationDiagnostics.js?v=20261009-conservative1";
import {
  advanceCompositeAmrGpuResident,
  orderCompositePatches,
} from "./CompositeAmrStepper.js?v=20261022-momentum1";

export const advanceStaticAdaptiveGpuResident = advanceCompositeAmrGpuResident;
import { createAmrBufferArena } from './AmrBufferArena.js';
import {validateDiffusionIterations, resolveExplicitTimeStep, EXPLICIT_DIFFUSION_SCHEME, AUTO_DT_POLICY} from './ExplicitDiffusionPolicy.js';
import { prepareFixedAmrGpuGeometry } from './FixedAmrGpuGeometry.js';

export async function prepareStaticAdaptiveRefinement({
  plan,
  geometryObject,
  solverOptions = {},
  maxTriangles = 90000,
  gpuContext = null,
  runtimeCache = null,
  baseSolver = null,
  pendingBaseMaskStats = null,
  signal = null,
  onProgress = null,
} = {}) {
  if (!plan?.adaptive || !Array.isArray(plan.patches) || plan.patches.length === 0) {
    return null;
  }
  if (!geometryObject) throw new Error("Static adaptive preparation needs geometry.");

  solverOptions = { ...solverOptions, groundDomain: solverOptions.groundDomain || plan.base.domain };

  const runtime = runtimeCache || createPatchRuntimeCache();
  const ownsRuntime = !runtimeCache;
  const workingPatches = orderCompositePatches(plan.patches);
  let completedBlocks = 0;
  const usesBufferArena = solverOptions.synchronizedCompositeAmr === true &&
    solverOptions.boundaryMethod !== 'cut-cell' && solverOptions.amrBufferLayout !== 'individual';
  const useGpuGeometry = usesBufferArena && solverOptions.amrGeometryBackend !== "cpu";
  const notify = (stage, patch) => onProgress?.({
    stage, level: patch.level, completedBlocks, totalBlocks: workingPatches.length, patch,
  });

  try {
    if (pendingBaseMaskStats && (!useGpuGeometry || !baseSolver)) {
      throw new Error("Deferred base geometry requires the fixed AMR GPU geometry backend.");
    }
    ensureTriangleRecords(runtime, geometryObject, maxTriangles);
    if (usesBufferArena && !runtime.bufferArena) {
      const context = gpuContext?.device ? gpuContext : await globalThis.FluidPeekGpuResources.getContext();
      runtime.bufferArena = await createAmrBufferArena(context.device, workingPatches, solverOptions.amrBufferChunkBytes);
    }
    if (useGpuGeometry) {
      const jobs = [];
      if (pendingBaseMaskStats) jobs.push({ level: 0, solver: baseSolver });
      notify("mask", workingPatches[0]);
      for (const patch of workingPatches) {
        if (signal?.aborted) throw new DOMException("Geometry preparation cancelled", "AbortError");
        const dt = patchExplicitTimeStep(patch, solverOptions);
        const entry = await getPatchSolver(runtime, patch, solverOptions, dt, gpuContext);
        jobs.push({ level: patch.level, solver: entry.solver, patch, entry });
      }
      await prepareFixedAmrGpuGeometry({
        records: runtime.triangleRecords, base: plan.base, jobs, device: jobs[0].solver.device, signal,
        onBlock({ solver, patch, entry }) {
          const mask = solver.currentMask, sdf = solver.currentSdf;
          let solidCells = 0, boundaryCells = 0;
          const boundaryDistance = 1.5 * solver.domain.cellSize;
          for (let i = 0; i < mask.length; i++) {
            if (mask[i] < 0.5) solidCells++;
            if (Math.abs(sdf[i]) <= boundaryDistance) boundaryCells++;
          }
          const stats = { mode: "gpu-ray-parity", solidCells, boundaryCells,
            triangles: runtime.triangleRecords.length, sdf: "gpu-bvh-nearest" };
          if (!patch) {
            Object.assign(pendingBaseMaskStats, stats);
            solver.resetFields({ preserveGpuGeometry: true });
          } else {
            const key = patchGeometryKey(patch, maxTriangles, maximumFeatureIntensity(patch.featureGuide), solverOptions);
            runtime.geometry.set(patch.id, { key, mask, sdf, stats });
            entry.geometryKey = key;
            entry.residentInitialized = false;
            completedBlocks++;
            notify("prepared", patch);
          }
        },
      });
    } else for (const patch of workingPatches) {
      onProgress?.({
        stage: "mask",
        level: patch.level,
        completedBlocks,
        totalBlocks: workingPatches.length,
        patch,
      });
      const geometry = await ensurePatchGeometry(
        runtime,
        patch,
        geometryObject,
        solverOptions,
        maxTriangles,
        runtime.triangleRecords,
      );
      const dt = patchExplicitTimeStep(patch, solverOptions);
      const patchSolver = await getPatchSolver(runtime, patch, solverOptions, dt, gpuContext);
      if (patchSolver.geometryKey !== geometry.key) {
        patchSolver.solver.setMask(geometry.mask);
        patchSolver.solver.setSignedDistance(geometry.sdf);
        patchSolver.geometryKey = geometry.key;
        patchSolver.residentInitialized = false;
      }
      completedBlocks += 1;
      // Bound upload staging and driver command retention without changing any
      // field values or the order of block initialization.
      if (completedBlocks % 32 === 0 || completedBlocks === workingPatches.length) {
        await patchSolver.solver.device.queue.onSubmittedWorkDone();
      }
      onProgress?.({
        stage: "prepared",
        level: patch.level,
        completedBlocks,
        totalBlocks: workingPatches.length,
        patch,
      });
    }
  } catch (error) {
    if (usesBufferArena) error.amrBufferLayoutFailure = true;
    if (ownsRuntime) disposePatchRuntimeCache(runtime);
    throw error;
  }

  return {
    runtimeCache: runtime,
    ownsRuntime,
    patches: workingPatches,
    topology: finalizeAutomaticCartesianPlan(plan, {
      ghostCells: plan.patches[0]?.haloCells || 2,
    }).topology,
    meshBuiltBeforeSolve: true,
  };
}

export async function initializeStaticAdaptiveGpuResident({
  plan,
  runtimeCache,
  baseSolver,
  onProgress = null,
} = {}) {
  if (!plan?.adaptive || !Array.isArray(plan.patches) || !plan.patches.length) return null;
  if (!runtimeCache?.solvers || !baseSolver?.copyFieldsFromSolverGpu) {
    throw new Error("GPU-resident AMR initialization requires prepared block solvers and a GPU base solver.");
  }
  const workingPatches = orderCompositePatches(plan.patches);
  const solverByPatchId = new Map();
  let initialized = 0;
  let encoder = runtimeCache.bufferArena
    ? baseSolver.device.createCommandEncoder({label:'AMR batched parent initialization'}) : null;
  const pending = [];
  for (const patch of workingPatches) {
    const entry = runtimeCache.solvers.get(patch.id);
    if (!entry?.solver) throw new Error(`Prepared AMR solver is missing for ${patch.id}.`);
    const parentSolver = patch.parentId && solverByPatchId.has(patch.parentId)
      ? solverByPatchId.get(patch.parentId)
      : baseSolver;
    entry.solver.setOptions?.({
      groundDomain: baseSolver.options?.groundDomain || baseSolver.domain,
      groundFaceNoSlip: baseSolver.options?.groundFaceNoSlip === true,
    });
    if (!entry.residentInitialized) {
      entry.solver.copyFieldsFromSolverGpu(parentSolver, {
        haloOnly: false,
        haloCells: patch.haloCells,
        encoder,
      });
      if (encoder) pending.push(entry);
      else entry.residentInitialized = true;
      initialized += 1;
    }
    solverByPatchId.set(patch.id, entry.solver);
    if (solverByPatchId.size % 32 === 0 || solverByPatchId.size === workingPatches.length) {
      if (encoder) {
        baseSolver.device.queue.submit([encoder.finish()]);
        encoder = solverByPatchId.size < workingPatches.length
          ? baseSolver.device.createCommandEncoder({label:'AMR batched parent initialization'}) : null;
      }
      await baseSolver.device.queue.onSubmittedWorkDone();
      for (const entry of pending) entry.residentInitialized = true;
      pending.length = 0;
    }
    onProgress?.({
      stage: "resident-initialize",
      level: patch.level,
      completedBlocks: solverByPatchId.size,
      totalBlocks: workingPatches.length,
      patch,
    });
  }
  return {
    gpuResident: true,
    initializedBlocks: initialized,
    blockCount: workingPatches.length,
    fullFieldReadbacks: 0,
  };
}

export async function runStaticAdaptiveRefinement({
  plan,
  coarseFields,
  geometryObject,
  geometryStats = null,
  solverOptions = {},
  analysisMode = "steady",
  maxTriangles = 90000,
  previousPatches = [],
  stepsPerPatch = null,
  stepOffset = 0,
  computeGridConvergence = true,
  gpuContext = null,
  runtimeCache = null,
  collectResidentOnly = false,
  onProgress = null,
} = {}) {
  if (!plan?.adaptive || !Array.isArray(plan.patches) || plan.patches.length === 0) {
    return null;
  }
  if (!coarseFields?.velocity || !coarseFields?.pressure || !geometryObject) {
    throw new Error("Adaptive refinement needs coarse velocity, pressure, and geometry fields.");
  }

  solverOptions = { ...solverOptions, groundDomain: solverOptions.groundDomain || plan.base.domain };

  // The topology is geometry-driven and immutable during the solve. Do not add
  // a result-dependent flow patch here: all cells must be known before step 1.
  const workingPatches = orderCompositePatches(plan.patches);
  const runtimePlan = finalizeAutomaticCartesianPlan(plan, {
    ghostCells: plan.patches[0]?.haloCells || 2,
  });
  const runtime = runtimeCache || createPatchRuntimeCache();
  const ownsRuntime = !runtimeCache;
  ensureTriangleRecords(runtime, geometryObject, maxTriangles);
  const triangleRecords = runtime.triangleRecords;
  const completedPatches = [];
  const rejectedPatches = [];
  const coefficientHistory = [];
  const totalPatchSteps = collectResidentOnly
    ? 0
    : workingPatches.reduce(
        (sum, patch) => sum + refinementStepCount(patch, analysisMode, stepsPerPatch),
        0,
      );
  let completedSteps = 0;

  for (const patch of workingPatches) {
    const steps = collectResidentOnly ? 0 : refinementStepCount(patch, analysisMode, stepsPerPatch);
    onProgress?.({
      stage: "mask",
      level: patch.level,
      completedSteps,
      totalSteps: totalPatchSteps,
      patch,
    });
    const geometry = collectResidentOnly
      ? runtime.geometry.get(patch.id)
      : await ensurePatchGeometry(runtime, patch, geometryObject, solverOptions, maxTriangles, triangleRecords);
    if (!geometry) throw new Error(`Prepared AMR geometry is missing for ${patch.id}.`);
    const geometryKey = geometry.key;
    const { mask, sdf, stats: maskStats } = geometry;
    if (patch.surfaceBlock === true && Number(maskStats?.boundaryCells || 0) === 0) {
      completedSteps += steps;
      const stability = {
        accepted: false,
        reason: "surface-block-without-geometry",
        divergenceL2: null,
      };
      rejectedPatches.push({
        id: patch.id,
        level: patch.level,
        parentId: patch.parentId || "adaptive-base",
        focus: patch.focus,
        maskStats,
        stability,
      });
      onProgress?.({
        stage: "solve",
        level: patch.level,
        completedSteps,
        totalSteps: totalPatchSteps,
        patch,
        divergenceL2: null,
        rejected: true,
      });
      continue;
    }
    const parentSource = selectParentSource(patch, coarseFields, completedPatches);
    const parentFields = parentSource.fields;
    const seed = interpolateParentFields(parentFields, patch.storageGrid, patch.storageDomain);
    const fieldMigration = collectResidentOnly
      ? { transferredCells: 0, method: "gpu-resident-state" }
      : seedFromPreviousPatches(
          seed,
          patch.storageGrid,
          patch.storageDomain,
          previousPatches,
        );
    const coreMask = extractCore(mask, patch.storageGrid, patch.grid, patch.haloCells, 1);
    const coreSdf = extractCore(sdf, patch.storageGrid, patch.grid, patch.haloCells, 1);
    const dt = patchExplicitTimeStep(patch, solverOptions);

    const patchSolver = await getPatchSolver(runtime, patch, solverOptions, dt, gpuContext);
    if (patchSolver.geometryKey !== geometryKey) {
      patchSolver.solver.setMask(mask);
      patchSolver.solver.setSignedDistance(sdf);
      patchSolver.geometryKey = geometryKey;
    }
    if (!collectResidentOnly) {
      patchSolver.solver.writeFields({ velocity: seed.velocity, pressure: seed.pressure });
      await patchSolver.solver.advanceAsync(steps);
    }
    const solved = await patchSolver.solver.readFields({
      velocity: true,
      pressure: true,
      mask: false,
      sdf: false,
    });
    const pressureGauge = collectResidentOnly
      ? { applied: false, reason: "gpu-resident-state-preserved", offset: 0, sampleCount: 0 }
      : alignPatchPressureGauge(
          solved,
          seed,
          mask,
          patch.storageGrid,
          patch.haloCells,
          Math.min(6, Math.max(3, patch.haloCells + 2)),
        );
    const interfaceCoupling = collectResidentOnly
      ? { applied: false, reason: "gpu-resident-state-preserved", blendedCells: 0 }
      : stabilizePatchInterface(
          solved,
          seed,
          mask,
          patch.storageGrid,
          patch.haloCells,
          Math.min(5, Math.max(3, patch.haloCells + 1)),
        );
    const stability = validateAdaptivePatch(
      solved,
      seed,
      mask,
      patch.storageGrid,
      patch.haloCells,
      {
        inletSpeed: Number(solverOptions.inletSpeed) || 1,
        dx: patch.dx,
        divergenceL2: null,
      },
    );
    const coreVelocity = extractCore(solved.velocity, patch.storageGrid, patch.grid, patch.haloCells, 4);
    const corePressure = extractCore(solved.pressure, patch.storageGrid, patch.grid, patch.haloCells, 1);
    completedSteps += steps;
    onProgress?.({
      stage: "solve",
      level: patch.level,
      completedSteps,
      totalSteps: totalPatchSteps,
      patch,
      divergenceL2: stability.divergenceL2,
      rejected: !stability.accepted,
    });

    if (!stability.accepted) {
      rejectedPatches.push({
        id: patch.id,
        level: patch.level,
        parentId: parentSource.id,
        focus: patch.focus,
        pressureGauge,
        interfaceCoupling,
        stability,
      });
      continue;
    }

    const fields = createCoreFields(
      patch,
      coreVelocity,
      corePressure,
      coreMask,
      coreSdf,
      collectResidentOnly
        ? Math.max(0, Number(solved.step) || patchSolver.solver.stepCount || 0)
        : Math.max(0, Math.floor(Number(stepOffset) || 0)) + steps,
      dt,
    );
    fields.boundaryConditions = solved.boundaryConditions;
    completedPatches.push({
      id: patch.id,
      level: patch.level,
      parentId: parentSource.id,
      coreCellCount: patch.coreCellCount,
      storageCellCount: patch.storageCellCount,
      fields,
      maskStats,
      coupling: "parent-dirichlet-halo+overlap-relaxation+two-way-volume-restriction",
      interfaceCoupling,
      pressureGauge,
      stability,
      restriction: null,
      surfaceCoverage: patch.surfaceCoverage !== false,
      surfaceBlock: patch.surfaceBlock === true,
      wholeObjectCoverage: patch.wholeObjectCoverage === true,
      wakeBlock: patch.wakeBlock === true,
      regionId: patch.regionId || null,
      wakeStartC: Number.isFinite(Number(patch.wakeStartC)) ? Number(patch.wakeStartC) : null,
      wakeEndC: Number.isFinite(Number(patch.wakeEndC)) ? Number(patch.wakeEndC) : null,
      focus: patch.focus,
      flowIndicators: patch.flowIndicators || null,
      fieldMigration,
      gpuStats: {
        ...patchSolver.solver.getReadbackStats(),
        amrTransfer: patchSolver.solver.getAmrTransferStats?.() || null,
        pressureSolver: patchSolver.solver.lastPressureSolve?.solver || "pcg",
        gpuResident: patchSolver.solver.lastPressureSolve?.gpuResident === true,
        massConservation: patchSolver.solver.lastMassConservation || null,
      },
    });
  }

  // Restrict from the finest leaves back to the far field. Restricting a
  // parent before its children have finished loses the deepest correction.
  if (collectResidentOnly) {
    for (const child of completedPatches) {
      child.restriction = {
        applied: false,
        reason: "already-restricted-on-gpu-during-time-integration",
        coveredParentCells: 0,
      };
    }
  } else {
    for (const child of [...completedPatches].sort((left, right) => (
      Number(right.level || 0) - Number(left.level || 0)
    ))) {
      const parent = completedPatches.find((candidate) => candidate.id === child.parentId);
      child.restriction = restrictChildFieldsToParent(
        child.fields,
        parent?.fields || coarseFields,
      );
    }
  }

  const compositeLevels = [
    { id: "adaptive-base", parentId: null, level: 0, fields: coarseFields },
    ...completedPatches.map((patch) => ({
      id: patch.id,
      parentId: patch.parentId || "adaptive-base",
      level: patch.level,
      fields: patch.fields,
    })),
  ];
  const compositeProjection = collectResidentOnly
    ? {
        applied: false,
        method: "gpu-resident-per-step-pressure-and-face-flux-coupling",
        reason: "final-cpu-reprojection-would-overwrite-the-converged-gpu-state",
        cycles: 0,
        reflux: [],
        interfaceSynchronization: [],
        gpuResidentStatePreserved: true,
      }
    : projectCompositeGrid(compositeLevels, {
        dt: Math.max(1e-8, Number(solverOptions.dt) || 0.01),
        cycles: Math.max(1, Number(solverOptions.compositePressureCycles) || 1),
        smoothingIterations: Math.max(4, Number(solverOptions.compositePressureSmoothingIterations) || 10),
        minimumVolumeFraction: Math.max(0.05, Number(solverOptions.minimumCutCellVolumeFraction) || 0.125),
      });
  const conservation = computeConservationDiagnostics(coarseFields, solverOptions);
  const surfaceLevels = [
    { level: 0, fields: coarseFields },
    ...completedPatches.filter((patch) => patch.surfaceCoverage),
  ];
  const surfaceForces = computeCompositeSurfaceForceCoefficients(
    surfaceLevels,
    solverOptions,
    geometryObject,
    geometryStats,
    { maxTriangles },
  );
  const convergenceLevels = [...new Set(surfaceLevels.map((entry) => Number(entry.level) || 0))]
    .sort((left, right) => left - right);
  const maximumConvergenceLevel = convergenceLevels.at(-1) ?? 0;
  const levelForces = computeGridConvergence
    ? convergenceLevels.map((level) => {
        const included = surfaceLevels.filter((entry) => (Number(entry.level) || 0) <= level);
        const cellSize = included.reduce(
          (minimum, entry) => Math.min(minimum, Number(entry.fields.domain.cellSize) || Infinity),
          Infinity,
        );
        return {
          level,
          cellSize,
          surfaceForces: level === maximumConvergenceLevel
            ? surfaceForces
            : computeCompositeSurfaceForceCoefficients(
                included,
                { ...solverOptions, dx: cellSize },
                geometryObject,
                geometryStats,
                { maxTriangles: Math.min(maxTriangles, 90000) },
              ),
        };
      })
    : [];
  const gridConvergence = computeGridConvergence && levelForces.length > 1
    ? computeGridConvergenceReport(levelForces)
    : null;
  const finestSurfaceLevel = surfaceLevels.reduce((finest, entry) => (
    !finest || entry.fields.domain.cellSize < finest.fields.domain.cellSize ? entry : finest
  ), null);
  const finest = completedPatches.reduce((selected, patch) => (
    !selected || patch.fields.domain.cellSize < selected.fields.domain.cellSize ? patch : selected
  ), null);
  if (surfaceForces.valid) coefficientHistory.push({
    level: finestSurfaceLevel?.level || 0,
    step: Math.max(
      0,
      ...completedPatches.map((patch) => Number(patch.fields?.step) || 0),
    ),
    time: completedPatches.reduce((maximum, patch) => Math.max(maximum, Number(patch.fields.time) || 0), 0),
    composite: true,
    ...surfaceForces.coefficients,
  });
  const validHistory = coefficientHistory.filter((sample) => (
    sample.composite === true && Number.isFinite(sample.cd) && Number.isFinite(sample.cl)
  ));
  const coefficientAverages = averageCoefficients(validHistory.slice(-4));
  const allocatedCells = Number(plan.base?.cellCount || 0) + completedPatches.reduce(
    (sum, patch) => sum + Number(patch.storageCellCount || 0),
    0,
  );
  const effectiveLeafCells = estimateAcceptedLeafCells(plan.base, completedPatches);
  const readback = completedPatches.reduce((summary, patch) => {
    summary.fieldCalls += Number(patch.gpuStats?.fieldCalls) || 0;
    summary.fieldBytes += Number(patch.gpuStats?.fieldBytes) || 0;
    summary.reductionCalls += Number(patch.gpuStats?.reductionCalls) || 0;
    summary.reductionBytes += Number(patch.gpuStats?.reductionBytes) || 0;
    return summary;
  }, { fieldCalls: 0, fieldBytes: 0, reductionCalls: 0, reductionBytes: 0 });
  readback.synchronizationPoints = readback.fieldCalls + readback.reductionCalls;

  const result = {
    method: collectResidentOnly
      ? "automatic-budgeted-multiblock-amr-gpu-final-state"
      : "automatic-budgeted-multiblock-amr-conservative-composite-projection",
    conservativeCompositeProjection: !collectResidentOnly,
    gpuResidentFinalStatePreserved: collectResidentOnly,
    gpuResidentBlockMassConservation: true,
    bidirectionalVolumeRestriction: true,
    fluxReflux: compositeProjection.reflux,
    compositeProjection,
    conservation,
    patches: completedPatches,
    rejectedPatches,
    qualityGate: {
      accepted: completedPatches.length,
      rejected: rejectedPatches.length,
      method: "finite-bounded-interface-validation-with-parent-fallback",
    },
    finestFields: finest?.fields || coarseFields,
    surfaceForces,
    coefficients: surfaceForces.valid ? surfaceForces.coefficients : null,
    coefficientHistory: validHistory,
    coefficientAverages,
    gridConvergence,
    coarseFields,
    dynamic: false,
    regridCount: 0,
    regridIntervalSteps: 0,
    regridHistory: [],
    flowRefinement: {
      method: "disabled-static-geometry-topology",
      valid: false,
      patchCreated: false,
      patchId: null,
      reservedCells: 0,
      allocatedCells: 0,
    },
    topology: runtimePlan.topology,
    automaticMeshing: runtimePlan.automaticMeshing,
    allocatedCells,
    effectiveLeafCells,
    readback,
    completedSteps,
    totalPatchSteps,
  };
  if (ownsRuntime) disposePatchRuntimeCache(runtime);
  return result;
}

export function alignPatchPressureGauge(
  solved,
  parentSeed,
  mask,
  storageGrid,
  haloCells,
  transitionCells = 4,
) {
  if (!solved?.pressure || !parentSeed?.pressure) {
    return { applied: false, reason: "pressure-unavailable", offset: 0, sampleCount: 0 };
  }
  const halo = Math.max(0, Math.floor(Number(haloCells) || 0));
  const band = Math.max(1, Math.floor(Number(transitionCells) || 1));
  const core = {
    x: storageGrid.x - halo * 2,
    y: storageGrid.y - halo * 2,
    z: storageGrid.z - halo * 2,
  };
  let differenceSum = 0;
  let differenceSquared = 0;
  let sampleCount = 0;
  for (let k = 0; k < core.z; k += 1) for (let j = 0; j < core.y; j += 1) for (let i = 0; i < core.x; i += 1) {
    const distance = Math.min(i, j, k, core.x - 1 - i, core.y - 1 - j, core.z - 1 - k);
    if (distance >= band) continue;
    const cell = (i + halo) + storageGrid.x * ((j + halo) + storageGrid.y * (k + halo));
    if (mask && mask[cell] < 0.5) continue;
    const difference = Number(solved.pressure[cell]) - Number(parentSeed.pressure[cell]);
    if (!Number.isFinite(difference)) continue;
    differenceSum += difference;
    differenceSquared += difference * difference;
    sampleCount += 1;
  }
  if (sampleCount < 8) {
    return { applied: false, reason: "insufficient-fluid-interface", offset: 0, sampleCount };
  }
  const offset = differenceSum / sampleCount;
  for (let cell = 0; cell < solved.pressure.length; cell += 1) {
    if (Number.isFinite(solved.pressure[cell])) solved.pressure[cell] -= offset;
  }
  return {
    applied: Math.abs(offset) > 1e-12,
    method: "parent-overlap-pressure-gauge",
    offset,
    sampleCount,
    mismatchBeforeL2: Math.sqrt(differenceSquared / sampleCount),
  };
}

export function validateAdaptivePatch(
  solved,
  parentSeed,
  mask,
  storageGrid,
  haloCells,
  { inletSpeed = 1, dx = 1, divergenceL2 = null } = {},
) {
  if (!solved?.velocity || !solved?.pressure || !parentSeed?.velocity || !parentSeed?.pressure) {
    return { accepted: false, reasons: ["fields-unavailable"] };
  }
  const halo = Math.max(0, Math.floor(Number(haloCells) || 0));
  const core = {
    x: storageGrid.x - halo * 2,
    y: storageGrid.y - halo * 2,
    z: storageGrid.z - halo * 2,
  };
  let fluidCells = 0;
  let nonFiniteCells = 0;
  let speedSquaredSum = 0;
  let seedSpeedSquaredSum = 0;
  let maximumSpeed = 0;
  let pressureMin = Infinity;
  let pressureMax = -Infinity;
  let seedPressureMin = Infinity;
  let seedPressureMax = -Infinity;
  let divergenceSquaredSum = 0;
  let divergenceCells = 0;
  const inverseTwoDx = 0.5 / Math.max(Number(dx) || 1, 1e-12);
  for (let k = 0; k < core.z; k += 1) for (let j = 0; j < core.y; j += 1) for (let i = 0; i < core.x; i += 1) {
    const cell = (i + halo) + storageGrid.x * ((j + halo) + storageGrid.y * (k + halo));
    if (mask && mask[cell] < 0.5) continue;
    const pressure = Number(solved.pressure[cell]);
    const seedPressure = Number(parentSeed.pressure[cell]);
    const velocityOffset = cell * 4;
    const u = Number(solved.velocity[velocityOffset]);
    const v = Number(solved.velocity[velocityOffset + 1]);
    const w = Number(solved.velocity[velocityOffset + 2]);
    const seedU = Number(parentSeed.velocity[velocityOffset]);
    const seedV = Number(parentSeed.velocity[velocityOffset + 1]);
    const seedW = Number(parentSeed.velocity[velocityOffset + 2]);
    fluidCells += 1;
    if (!Number.isFinite(pressure) || !Number.isFinite(seedPressure) ||
        !Number.isFinite(u) || !Number.isFinite(v) || !Number.isFinite(w) ||
        !Number.isFinite(seedU) || !Number.isFinite(seedV) || !Number.isFinite(seedW)) {
      nonFiniteCells += 1;
      continue;
    }
    const speedSquared = u * u + v * v + w * w;
    const seedSpeedSquared = seedU * seedU + seedV * seedV + seedW * seedW;
    speedSquaredSum += speedSquared;
    seedSpeedSquaredSum += seedSpeedSquared;
    maximumSpeed = Math.max(maximumSpeed, Math.sqrt(speedSquared));
    pressureMin = Math.min(pressureMin, pressure);
    pressureMax = Math.max(pressureMax, pressure);
    seedPressureMin = Math.min(seedPressureMin, seedPressure);
    seedPressureMax = Math.max(seedPressureMax, seedPressure);
    if (divergenceL2 === null && i > 0 && i + 1 < core.x && j > 0 && j + 1 < core.y && k > 0 && k + 1 < core.z) {
      const left = cell - 1;
      const right = cell + 1;
      const bottom = cell - storageGrid.x;
      const top = cell + storageGrid.x;
      const back = cell - storageGrid.x * storageGrid.y;
      const front = cell + storageGrid.x * storageGrid.y;
      if (!mask || (mask[left] >= 0.5 && mask[right] >= 0.5 && mask[bottom] >= 0.5 &&
          mask[top] >= 0.5 && mask[back] >= 0.5 && mask[front] >= 0.5)) {
        const divergence = (
          solved.velocity[right * 4] - solved.velocity[left * 4] +
          solved.velocity[top * 4 + 1] - solved.velocity[bottom * 4 + 1] +
          solved.velocity[front * 4 + 2] - solved.velocity[back * 4 + 2]
        ) * inverseTwoDx;
        if (Number.isFinite(divergence)) {
          divergenceSquaredSum += divergence * divergence;
          divergenceCells += 1;
        }
      }
    }
  }
  const resolvedDivergenceL2 = divergenceL2 === null
    ? Math.sqrt(divergenceSquaredSum / Math.max(1, divergenceCells))
    : Number(divergenceL2);
  const finiteCells = Math.max(0, fluidCells - nonFiniteCells);
  const rmsSpeed = Math.sqrt(speedSquaredSum / Math.max(1, finiteCells));
  const seedRmsSpeed = Math.sqrt(seedSpeedSquaredSum / Math.max(1, finiteCells));
  const referenceSpeed = Math.max(Math.abs(Number(inletSpeed) || 0), seedRmsSpeed, 1e-4);
  const pressureSpan = Number.isFinite(pressureMin) ? pressureMax - pressureMin : Infinity;
  const seedPressureSpan = Number.isFinite(seedPressureMin) ? seedPressureMax - seedPressureMin : 0;
  const maximumAllowedSpeed = Math.max(referenceSpeed * 20, seedRmsSpeed * 8, 1);
  const maximumAllowedPressureSpan = Math.max(referenceSpeed * referenceSpeed * 400, seedPressureSpan * 40, 1);
  const maximumAllowedDivergence = 50 * referenceSpeed / Math.max(Number(dx) || 1, 1e-9);
  const reasons = [];
  if (fluidCells < 8) reasons.push("insufficient-fluid-cells");
  if (nonFiniteCells > 0) reasons.push("non-finite-field");
  if (!(maximumSpeed <= maximumAllowedSpeed)) reasons.push("velocity-outlier");
  if (!(pressureSpan <= maximumAllowedPressureSpan)) reasons.push("pressure-outlier");
  if (!Number.isFinite(resolvedDivergenceL2) || resolvedDivergenceL2 > maximumAllowedDivergence) {
    reasons.push("divergence-outlier");
  }
  return {
    accepted: reasons.length === 0,
    reasons,
    fluidCells,
    nonFiniteCells,
    rmsSpeed,
    maximumSpeed,
    maximumAllowedSpeed,
    pressureSpan,
    maximumAllowedPressureSpan,
    divergenceL2: Number.isFinite(resolvedDivergenceL2) ? resolvedDivergenceL2 : null,
    divergenceCells,
    maximumAllowedDivergence,
  };
}

export function stabilizePatchInterface(
  solved,
  parentSeed,
  mask,
  storageGrid,
  haloCells,
  transitionCells = 4,
) {
  if (!solved?.velocity || !solved?.pressure || !parentSeed?.velocity || !parentSeed?.pressure) {
    return { applied: false, reason: "fields-unavailable" };
  }
  const halo = Math.max(0, Math.floor(Number(haloCells) || 0));
  const band = Math.max(1, Math.floor(Number(transitionCells) || 1));
  const core = {
    x: storageGrid.x - halo * 2,
    y: storageGrid.y - halo * 2,
    z: storageGrid.z - halo * 2,
  };
  if (core.x <= 0 || core.y <= 0 || core.z <= 0) {
    return { applied: false, reason: "invalid-core" };
  }
  let blendedCells = 0;
  let mismatchBefore = 0;
  let mismatchAfter = 0;
  for (let k = 0; k < core.z; k += 1) {
    for (let j = 0; j < core.y; j += 1) {
      for (let i = 0; i < core.x; i += 1) {
        const distance = Math.min(i, j, k, core.x - 1 - i, core.y - 1 - j, core.z - 1 - k);
        if (distance >= band) continue;
        const cell = (i + halo) + storageGrid.x * ((j + halo) + storageGrid.y * (k + halo));
        if (mask && mask[cell] < 0.5) continue;
        const t = Math.max(0, Math.min(1, distance / band));
        const fineWeight = t * t * (3 - 2 * t);
        for (let component = 0; component < 3; component += 1) {
          const offset = cell * 4 + component;
          const parentValue = Number(parentSeed.velocity[offset]) || 0;
          const fineValue = Number(solved.velocity[offset]) || 0;
          const before = fineValue - parentValue;
          const blended = parentValue + before * fineWeight;
          solved.velocity[offset] = blended;
          mismatchBefore += before * before;
          mismatchAfter += (blended - parentValue) ** 2;
        }
        const parentPressure = Number(parentSeed.pressure[cell]) || 0;
        const finePressure = Number(solved.pressure[cell]) || 0;
        solved.pressure[cell] = parentPressure + (finePressure - parentPressure) * fineWeight;
        blendedCells += 1;
      }
    }
  }
  return {
    applied: blendedCells > 0,
    method: "cubic-overlap-parent-child-interface-relaxation",
    transitionCells: band,
    blendedCells,
    velocityMismatchBeforeL2: Math.sqrt(mismatchBefore / Math.max(1, blendedCells * 3)),
    velocityMismatchAfterL2: Math.sqrt(mismatchAfter / Math.max(1, blendedCells * 3)),
  };
}

export function createPatchRuntimeCache() {
  return {
    solvers: new Map(),
    geometry: new Map(),
    compositePressureProjector: null,
    bufferArena: null,
    triangleObject: null,
    triangleMax: 0,
    triangleRecords: null,
  };
}

function ensureTriangleRecords(runtime, geometryObject, maxTriangles) {
  if (runtime.triangleObject === geometryObject && runtime.triangleMax === maxTriangles) return;
  runtime.triangleRecords = collectExactGeometryTriangles(geometryObject);
  runtime.triangleObject = geometryObject;
  runtime.triangleMax = maxTriangles;
  runtime.geometry.clear();
}

async function ensurePatchGeometry(
  runtime,
  patch,
  geometryObject,
  solverOptions,
  maxTriangles,
  triangleRecords,
) {
  const featureIntensity = maximumFeatureIntensity(patch.featureGuide);
  const geometryKey = patchGeometryKey(patch, maxTriangles, featureIntensity, solverOptions);
  let geometry = runtime.geometry.get(patch.id);
  if (geometry?.key === geometryKey) return geometry;

  const built = await buildMaskFromObject(
    geometryObject,
    patch.storageGrid,
    {
      origin: patch.storageDomain.origin,
      cellSize: patch.dx,
      maxTriangles,
      surfaceThicknessCells: patch.level > 1 ? 0.52 : 0.58,
      sdfBandCells: patch.surfaceCoverage === false
        ? 2.25
        : (patch.level > 1 ? 3.0 : 2.75) + featureIntensity * 1.25,
      fillInterior: true,
      minimumFluidFraction: Math.max(
        0.05,
        Number(solverOptions.minimumCutCellVolumeFraction) || 0.125,
      ),
      triangleRecords,
    },
  );
  geometry = { key: geometryKey, ...built };
  runtime.geometry.set(patch.id, geometry);
  return geometry;
}

export function disposePatchRuntimeCache(runtime) {
  runtime?.compositeMomentumTransport?.dispose?.();
  runtime?.compositePressureProjector?.dispose?.();
  for (const entry of runtime?.solvers?.values?.() || []) entry.solver?.disposeBuffers?.();
  runtime?.solvers?.clear?.();
  runtime?.geometry?.clear?.();
  runtime?.bufferArena?.dispose();
  if (runtime) {
    runtime.compositeMomentumTransport = null;
    runtime.compositePressureProjector = null;
    runtime.bufferArena = null;
    runtime.triangleObject = null;
    runtime.triangleMax = 0;
    runtime.triangleRecords = null;
  }
}

async function getPatchSolver(runtime, patch, options, dt, gpuContext) {
  const signature = `${patch.storageGrid.x}x${patch.storageGrid.y}x${patch.storageGrid.z}`;
  let entry = runtime.solvers.get(patch.id);
  if (!entry || entry.signature !== signature) {
    entry?.solver?.disposeBuffers?.();
    const solver = new WebGPUFluidSolver({
      grid: patch.storageGrid,
      domain: patch.storageDomain,
      gpuContext,
      bufferArena: runtime.bufferArena,
      blockId: patch.id,
      options: patchSolverOptions(patch, options, dt),
    });
    await solver.initialize();
    entry = { signature, solver, geometryKey: null, residentInitialized: false };
    runtime.solvers.set(patch.id, entry);
  } else {
    entry.solver.setOptions(patchSolverOptions(patch, options, dt));
  }
  return entry;
}

function patchSolverOptions(patch, options, dt) {
  return {
    ...options,
    domain: patch.storageDomain,
    dx: patch.dx,
    dt,
    autoTimeStep: false,
    pressureSolver: "pcg",
    fixedHaloCells: patch.haloCells,
    pressureIterations: Math.max(32, Number(options.pressureIterations) || 32),
    pressureMaxIterationMultiplier: Math.min(1.25, Math.max(1, Number(options.pressureMaxIterationMultiplier) || 1.25)),
  };
}

function patchExplicitTimeStep(patch, options) {
  const requested = Number(options.dt ?? .01);
  return resolveExplicitTimeStep({...options, dx:patch.dx, dt:requested,
    autoTimeStep:true, minDt:0, maxDt:requested}).dt;
}

function patchGeometryKey(patch, maxTriangles, featureIntensity, options) {
  const origin = patch.storageDomain.origin;
  return [
    patch.storageGrid.x, patch.storageGrid.y, patch.storageGrid.z,
    origin.x, origin.y, origin.z, patch.dx, patch.level,
    maxTriangles, featureIntensity.toFixed(5),
    Number(options.minimumCutCellVolumeFraction) || 0.125,
  ].join(":");
}

function seedFromPreviousPatches(seed, targetGrid, targetDomain, previousPatches) {
  const sources = [...(previousPatches || [])]
    .filter((patch) => patch?.fields?.velocity && patch?.fields?.pressure && patch?.fields?.domain)
    .sort((left, right) => Number(right.level || 0) - Number(left.level || 0));
  if (!sources.length) return { transferredCells: 0 };
  const dx = targetDomain.cellSize;
  let transferredCells = 0;
  let id = 0;
  for (let k = 0; k < targetGrid.z; k += 1) {
    const z = targetDomain.origin.z + (k + 0.5) * dx;
    for (let j = 0; j < targetGrid.y; j += 1) {
      const y = targetDomain.origin.y + (j + 0.5) * dx;
      for (let i = 0; i < targetGrid.x; i += 1, id += 1) {
        const x = targetDomain.origin.x + (i + 0.5) * dx;
        const source = sources.find((candidate) => pointInsideFields(candidate.fields, x, y, z));
        if (!source) continue;
        sampleTrilinear(source.fields.velocity, source.fields, x, y, z, 4, seed.velocity, id * 4);
        sampleTrilinear(source.fields.pressure, source.fields, x, y, z, 1, seed.pressure, id);
        transferredCells += 1;
      }
    }
  }
  return { transferredCells };
}

function pointInsideFields(fields, x, y, z) {
  const domain = fields?.domain;
  if (!domain?.origin || !domain?.size) return false;
  const epsilon = Math.max(Number(domain.cellSize) || 0, 1e-12) * 0.5;
  return x >= domain.origin.x - epsilon && x <= domain.origin.x + domain.size.x + epsilon &&
    y >= domain.origin.y - epsilon && y <= domain.origin.y + domain.size.y + epsilon &&
    z >= domain.origin.z - epsilon && z <= domain.origin.z + domain.size.z + epsilon;
}

function selectParentSource(patch, coarseFields, completedPatches) {
  const matchingParent = completedPatches.find((candidate) => candidate.id === patch.parentId);
  if (matchingParent?.fields) return { id: matchingParent.id, fields: matchingParent.fields };

  const containing = completedPatches
    .filter((candidate) => domainContainsDomain(candidate.fields?.domain, patch.domain))
    .sort((a, b) => a.fields.domain.cellSize - b.fields.domain.cellSize);
  return containing[0]?.fields
    ? { id: containing[0].id, fields: containing[0].fields }
    : { id: "adaptive-base", fields: coarseFields };
}

function domainContainsDomain(outer, inner) {
  if (!outer?.origin || !outer?.size || !inner?.origin || !inner?.size) return false;
  const tolerance = Math.max(Number(outer.cellSize) || 0, 1e-12) * 0.25;
  return ["x", "y", "z"].every((axis) => (
    inner.origin[axis] >= outer.origin[axis] - tolerance &&
    inner.origin[axis] + inner.size[axis] <= outer.origin[axis] + outer.size[axis] + tolerance
  ));
}

function maximumFeatureIntensity(featureGuide) {
  if (!featureGuide) return 0;
  return Math.max(
    Number(featureGuide.meanCurvature) || 0,
    Number(featureGuide.maxCurvature) || 0,
    Math.min(1, (Number(featureGuide.sharpEdgeRatio) || 0) * 3),
    Math.min(1, Math.max(0, 1 - (Number(featureGuide.thinness) || 1))),
    Math.min(1, (Number(featureGuide.leadingEdgeRatio) || 0) * 2),
    Math.min(1, (Number(featureGuide.trailingEdgeRatio) || 0) * 2),
  );
}

export function interpolateParentFields(parentFields, targetGrid, targetDomain) {
  const count = targetGrid.x * targetGrid.y * targetGrid.z;
  const velocity = new Float32Array(count * 4);
  const pressure = new Float32Array(count);
  const dx = targetDomain.cellSize;
  let id = 0;
  for (let k = 0; k < targetGrid.z; k += 1) {
    const z = targetDomain.origin.z + (k + 0.5) * dx;
    for (let j = 0; j < targetGrid.y; j += 1) {
      const y = targetDomain.origin.y + (j + 0.5) * dx;
      for (let i = 0; i < targetGrid.x; i += 1, id += 1) {
        const x = targetDomain.origin.x + (i + 0.5) * dx;
        sampleTrilinear(parentFields.velocity, parentFields, x, y, z, 4, velocity, id * 4);
        sampleTrilinear(parentFields.pressure, parentFields, x, y, z, 1, pressure, id);
      }
    }
  }
  return { velocity, pressure };
}

function createPatchTaskMetadata(patch, options, dt, step) {
  const storageGrid = patch.storageGrid;
  const offset = { x: 1, y: 1, z: 1 };
  return {
    blockId: patch.id,
    step,
    dt,
    dx: patch.dx,
    viscosity: Number(options.viscosity ?? 1.5e-5),
    lesModel: options.lesModel || "none",
    smagorinskyConstant: Number(options.smagorinskyConstant) || 0.17,
    waleConstant: Number(options.waleConstant) || 0.325,
    lesMaxViscosityRatio: Number(options.lesMaxViscosityRatio) || 100,
    ibmRelaxation: Number(options.ibmRelaxation) || 0.82,
    wallModel: options.wallModel || "equilibrium",
    inflow: flowToVector(options.flow || "+x", Number(options.inletSpeed) || 1),
    bodyVelocity: Array.isArray(options.bodyVelocity) ? options.bodyVelocity : [0, 0, 0],
    flowAxis: flowAxisIndex(options.flow || "+x"),
    flowPositive: flowSignPositive(options.flow || "+x"),
    diffusionIterations: validateDiffusionIterations(options),
    allowZeroDiffusion: options.allowZeroDiffusion === true,
    diffusionScheme: EXPLICIT_DIFFUSION_SCHEME,
    autoDtPolicy:AUTO_DT_POLICY,
    timeAccuracyDt:options.timeAccuracyDt,
    coupledStabilityDt:options.coupledStabilityDt,
    timeStepComposition:options.timeStepComposition,
    diffusionSafety: options.diffusionSafety,
    diffusionAccuracyDt: options.diffusionAccuracyDt,
    cflTarget: options.cflTarget,
    turbulenceModel: options.turbulenceModel,
    analysisMode: options.analysisMode,
    sstMaxViscosityRatio: options.sstMaxViscosityRatio,
    pressureIterations: Math.max(48, Number(options.pressureIterations) || 48),
    pressureOmega: 0.88,
    pressureTolerance: Math.min(5e-5, Number(options.pressureTolerance) || 5e-5),
    pressureRelativeTolerance: Math.min(5e-4, Number(options.pressureRelativeTolerance) || 5e-4),
    globalGrid: {
      x: storageGrid.x + 2,
      y: storageGrid.y + 2,
      z: storageGrid.z + 2,
    },
    storage: {
      min: offset,
      max: {
        x: offset.x + storageGrid.x,
        y: offset.y + storageGrid.y,
        z: offset.z + storageGrid.z,
      },
    },
    core: {
      min: {
        x: offset.x + patch.haloCells,
        y: offset.y + patch.haloCells,
        z: offset.z + patch.haloCells,
      },
      max: {
        x: offset.x + patch.haloCells + patch.grid.x,
        y: offset.y + patch.haloCells + patch.grid.y,
        z: offset.z + patch.haloCells + patch.grid.z,
      },
    },
  };
}

export function restrictChildFieldsToParent(child, parent) {
  if (!child?.velocity || !child?.pressure || !child?.domain ||
      !parent?.velocity || !parent?.pressure || !parent?.domain) {
    return { applied: false, coveredParentCells: 0, reason: "fields-unavailable" };
  }
  const ratio = Number(parent.domain.cellSize) / Math.max(Number(child.domain.cellSize), 1e-12);
  if (ratio < 1.5 || ratio > 2.5) {
    return { applied: false, coveredParentCells: 0, reason: "non-2-to-1-level" };
  }
  const parentDx = parent.domain.cellSize;
  const childDx = child.domain.cellSize;
  const childMax = {
    x: child.domain.origin.x + child.domain.size.x,
    y: child.domain.origin.y + child.domain.size.y,
    z: child.domain.origin.z + child.domain.size.z,
  };
  let coveredParentCells = 0;
  let restrictedFineCells = 0;

  for (let pk = 0; pk < parent.grid.z; pk += 1) {
    const z0 = parent.domain.origin.z + pk * parentDx;
    const z1 = z0 + parentDx;
    if (z0 < child.domain.origin.z - 1e-9 || z1 > childMax.z + 1e-9) continue;
    for (let pj = 0; pj < parent.grid.y; pj += 1) {
      const y0 = parent.domain.origin.y + pj * parentDx;
      const y1 = y0 + parentDx;
      if (y0 < child.domain.origin.y - 1e-9 || y1 > childMax.y + 1e-9) continue;
      for (let pi = 0; pi < parent.grid.x; pi += 1) {
        const x0 = parent.domain.origin.x + pi * parentDx;
        const x1 = x0 + parentDx;
        if (x0 < child.domain.origin.x - 1e-9 || x1 > childMax.x + 1e-9) continue;

        const ranges = [
          indexRange(x0, x1, child.domain.origin.x, childDx, child.grid.x),
          indexRange(y0, y1, child.domain.origin.y, childDx, child.grid.y),
          indexRange(z0, z1, child.domain.origin.z, childDx, child.grid.z),
        ];
        let samples = 0;
        let fluidWeight = 0;
        let pressure = 0;
        const velocity = [0, 0, 0];
        for (let ck = ranges[2][0]; ck < ranges[2][1]; ck += 1) {
          for (let cj = ranges[1][0]; cj < ranges[1][1]; cj += 1) {
            for (let ci = ranges[0][0]; ci < ranges[0][1]; ci += 1) {
              const childId = ci + child.grid.x * (cj + child.grid.y * ck);
              if (child.mask && child.mask[childId] < 0.5) continue;
              const weight = sdfFluidFraction(child.sdf?.[childId], childDx);
              if (!(weight > 1e-8)) continue;
              pressure += child.pressure[childId] * weight;
              velocity[0] += child.velocity[childId * 4] * weight;
              velocity[1] += child.velocity[childId * 4 + 1] * weight;
              velocity[2] += child.velocity[childId * 4 + 2] * weight;
              fluidWeight += weight;
              samples += 1;
            }
          }
        }
        if (!samples || fluidWeight <= 1e-8) continue;
        const parentId = pi + parent.grid.x * (pj + parent.grid.y * pk);
        parent.pressure[parentId] = pressure / fluidWeight;
        parent.velocity[parentId * 4] = velocity[0] / fluidWeight;
        parent.velocity[parentId * 4 + 1] = velocity[1] / fluidWeight;
        parent.velocity[parentId * 4 + 2] = velocity[2] / fluidWeight;
        coveredParentCells += 1;
        restrictedFineCells += samples;
      }
    }
  }
  return {
    applied: coveredParentCells > 0,
    method: "fluid-volume-weighted-2-to-1-restriction",
    ratio,
    coveredParentCells,
    restrictedFineCells,
    persistentBytesPerCell: 0,
  };
}

function indexRange(minimum, maximum, origin, dx, count) {
  const start = Math.max(0, Math.min(count, Math.round((minimum - origin) / dx)));
  const end = Math.max(start, Math.min(count, Math.round((maximum - origin) / dx)));
  return [start, end];
}

function createCoreFields(patch, velocity, pressure, mask, sdf, step, dt) {
  return {
    grid: { ...patch.grid },
    domain: {
      origin: { ...patch.domain.origin },
      center: { ...patch.domain.center },
      size: { ...patch.domain.size },
      cellSize: patch.dx,
      unit: "m",
    },
    velocity,
    pressure,
    mask,
    sdf,
    step,
    time: step * dt,
  };
}

function refinementStepCount(patch, analysisMode, override = null) {
  if (Number.isFinite(Number(override))) {
    return Math.max(8, Math.floor(Number(override)));
  }
  const base = analysisMode === "unsteady" ? 96 : 80;
  return Math.max(48, base - Math.max(0, patch.level - 1) * 16);
}

function averageCoefficients(samples) {
  if (!samples.length) return null;
  const keys = ["cd", "cl", "pressureCd", "viscousCd", "pressureCl", "viscousCl"];
  const result = { samples: samples.length, method: "adaptive-finest-level-window" };
  for (const key of keys) {
    const values = samples.map((sample) => Number(sample[key])).filter(Number.isFinite);
    result[key] = values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
  }
  result.referenceArea = samples[samples.length - 1]?.referenceArea ?? null;
  return result;
}

function estimateAcceptedLeafCells(base, patches) {
  let cells = Number(base?.cellCount || 0);
  const sources = new Map([["adaptive-base", {
    dx: Number(base?.dx || base?.domain?.cellSize) || 1,
  }]]);
  for (const patch of patches) {
    const parentDx = Number(sources.get(patch.parentId)?.dx) || patch.fields.domain.cellSize * 2;
    const volume = patch.fields.domain.size.x * patch.fields.domain.size.y * patch.fields.domain.size.z;
    const replaced = Math.max(1, Math.round(volume / Math.max(parentDx ** 3, 1e-30)));
    const coreCells = Number(patch.coreCellCount) ||
      patch.fields.grid.x * patch.fields.grid.y * patch.fields.grid.z;
    cells += coreCells - replaced;
    sources.set(patch.id, { dx: patch.fields.domain.cellSize });
  }
  return Math.max(Number(base?.cellCount || 0), cells);
}

function extractCore(source, storageGrid, coreGrid, halo, components) {
  const output = new Float32Array(coreGrid.x * coreGrid.y * coreGrid.z * components);
  let destination = 0;
  for (let k = 0; k < coreGrid.z; k += 1) {
    for (let j = 0; j < coreGrid.y; j += 1) {
      const sourceCell = halo + storageGrid.x * ((j + halo) + storageGrid.y * (k + halo));
      const length = coreGrid.x * components;
      output.set(source.subarray(sourceCell * components, sourceCell * components + length), destination);
      destination += length;
    }
  }
  return output;
}

function overlayCore(target, core, storageGrid, coreGrid, halo, components) {
  let source = 0;
  for (let k = 0; k < coreGrid.z; k += 1) {
    for (let j = 0; j < coreGrid.y; j += 1) {
      const targetCell = halo + storageGrid.x * ((j + halo) + storageGrid.y * (k + halo));
      const length = coreGrid.x * components;
      target.set(core.subarray(source, source + length), targetCell * components);
      source += length;
    }
  }
}

function sampleTrilinear(source, fields, x, y, z, components, output, outputOffset) {
  if (!source) {
    for (let component = 0; component < components; component += 1) output[outputOffset + component] = 0;
    return;
  }
  const { grid, domain } = fields;
  const dx = domain.cellSize;
  const gx = clamp((x - domain.origin.x) / dx - 0.5, 0, grid.x - 1);
  const gy = clamp((y - domain.origin.y) / dx - 0.5, 0, grid.y - 1);
  const gz = clamp((z - domain.origin.z) / dx - 0.5, 0, grid.z - 1);
  const i0 = Math.floor(gx);
  const j0 = Math.floor(gy);
  const k0 = Math.floor(gz);
  const i1 = Math.min(i0 + 1, grid.x - 1);
  const j1 = Math.min(j0 + 1, grid.y - 1);
  const k1 = Math.min(k0 + 1, grid.z - 1);
  const fx = gx - i0;
  const fy = gy - j0;
  const fz = gz - k0;
  const index = (i, j, k) => i + grid.x * (j + grid.y * k);
  const corners = [
    [index(i0, j0, k0), (1 - fx) * (1 - fy) * (1 - fz)],
    [index(i1, j0, k0), fx * (1 - fy) * (1 - fz)],
    [index(i0, j1, k0), (1 - fx) * fy * (1 - fz)],
    [index(i1, j1, k0), fx * fy * (1 - fz)],
    [index(i0, j0, k1), (1 - fx) * (1 - fy) * fz],
    [index(i1, j0, k1), fx * (1 - fy) * fz],
    [index(i0, j1, k1), (1 - fx) * fy * fz],
    [index(i1, j1, k1), fx * fy * fz],
  ];
  for (let component = 0; component < components; component += 1) {
    let value = 0;
    for (const [cell, weight] of corners) value += (Number(source[cell * components + component]) || 0) * weight;
    output[outputOffset + component] = value;
  }
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

