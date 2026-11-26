import {
  createPatchRuntimeCache,
  disposePatchRuntimeCache,
  initializeStaticAdaptiveGpuResident,
  prepareStaticAdaptiveRefinement,
  runStaticAdaptiveRefinement,
} from "./StaticAdaptiveRefinementSolver.js?v=20261022-momentum1";
import {
  advanceCompositeAmrGpuResident,
  resolveCompositeTimeStep,
  resolveCompositeMomentumTransport,
} from "./CompositeAmrStepper.js?v=run-status1";

export { resolveCompositeTimeStep };

export async function runStaticCoupledAdaptiveSimulation({
  plan,
  initialCoarseFields,
  geometryObject,
  geometryStats = null,
  solverOptions = {},
  analysisMode = "steady",
  totalSteps = 500,
  couplingIntervalSteps = 20,
  maxTriangles = 90000,
  gpuContext = null,
  baseSolver = null,
  pendingBaseMaskStats = null,
  advanceBaseResident = null,
  advanceBase = null,
  commitBase = null,
  onProgress = null,
  onStepStart = null,
  signal = null,
  maximumGpuBytes = 0,
} = {}) {
  if (solverOptions.boundaryMethod === "cut-cell") {
    const { runStaticCutCellSimulation } = await import("./StaticCutCellSimulation.js?v=run-status1");
    return runStaticCutCellSimulation({ plan, geometryObject, baseSolver, solverOptions,
      totalSteps, couplingIntervalSteps, onProgress, onStepStart, signal, maximumGpuBytes });
  }
  if (!plan?.adaptive || !Array.isArray(plan.patches) || plan.patches.length === 0) {
    return null;
  }
  const gpuResident = !!baseSolver &&
    typeof baseSolver.copyFieldsFromSolverGpu === "function" &&
    typeof baseSolver.restrictFieldsFromSolverGpu === "function" &&
    typeof baseSolver.refluxFieldsFromSolverGpu === "function" &&
    typeof advanceBaseResident === "function";
  if (!gpuResident && (!initialCoarseFields?.velocity || !initialCoarseFields?.pressure)) {
    throw new Error("Static coupled AMR needs initialized far-field values.");
  }
  if (!gpuResident && typeof advanceBase !== "function") {
    throw new Error("Static coupled AMR needs a GPU base-block advance callback.");
  }

  const targetSteps = Math.max(1, Math.floor(Number(totalSteps) || 500));
  const interval = Math.max(8, Math.min(64, Math.floor(Number(couplingIntervalSteps) || 20)));
  const compositeDt = gpuResident ? resolveCompositeTimeStep(plan, solverOptions) : null;
  const originalMassConservationEnabled = baseSolver?.options?.massConservationEnabled !== false;
  const activeSolverOptions = gpuResident
    ? {
        ...solverOptions,
        dt: compositeDt,
        minDt: Number(solverOptions.minDt ?? 0),
        maxDt: Number(solverOptions.maxDt ?? solverOptions.dt ?? compositeDt),
        autoTimeStep: false,
        synchronizedCompositeAmr: true,
        compositeMomentumTransport: resolveCompositeMomentumTransport(solverOptions),
        // Activate the validated face-wall/retained-flux transport pair only
        // on this local composite path. Explicit false keeps legacy fixtures.
        groundFaceNoSlip: solverOptions.groundEnabled === true && solverOptions.groundFaceNoSlip !== false,
        // The primary PCG projection remains active. The optional second
        // wide-stencil cleanup assumes physical-domain pressure boundaries;
        // on fixed AMR halos it imposes zero correction pressure independently
        // at every level and destabilizes nested blocks.
        massConservationEnabled: false,
      }
    : solverOptions;
  if (gpuResident) baseSolver.setOptions(activeSolverOptions);
  const runtimeCache = createPatchRuntimeCache();
  const coefficientHistory = [];
  const couplingHistory = [];
  let completedSteps = 0;
  let currentCoarseFields = initialCoarseFields;
  let previousPatches = [];
  let latest = null;
  let latestResidentWindow = null;

  try {
    const prepared = await prepareStaticAdaptiveRefinement({
      plan,
      geometryObject,
      solverOptions: activeSolverOptions,
      maxTriangles,
      gpuContext,
      runtimeCache,
      baseSolver,
      pendingBaseMaskStats,
      signal,
      onProgress: (progress) => onProgress?.({
        ...progress,
        phase: "mesh",
        completedSteps: 0,
        targetSteps,
      }),
    });
    if (!prepared) return null;
    if (gpuResident) {
      await initializeStaticAdaptiveGpuResident({
        plan,
        runtimeCache,
        baseSolver,
        onProgress: (progress) => onProgress?.({
          ...progress,
          phase: "mesh",
          completedSteps: 0,
          targetSteps,
        }),
      });
    }

    while (completedSteps < targetSteps) {
      const stepCount = Math.min(interval, targetSteps - completedSteps);
      const windowIndex = Math.floor(completedSteps / interval) + 1;
      const windowCount = Math.ceil(targetSteps / interval);
      if (gpuResident) {
        const residentWindow = await advanceCompositeAmrGpuResident({
          plan,
          runtimeCache,
          baseSolver,
          steps: stepCount,
          correctionCycles: 1,
          advanceBaseResident,
          completedGlobalSteps: completedSteps,
          targetGlobalSteps: targetSteps,
          onStepStart,
          onProgress: (progress) => onProgress?.({
            ...progress,
            phase: "solve",
            completedGlobalSteps: completedSteps + stepCount,
            targetSteps,
            windowIndex,
            windowCount,
          }),
        });
        latestResidentWindow = residentWindow;
        completedSteps += stepCount;
        couplingHistory.push({
          window: windowIndex,
          step: completedSteps,
          patchCount: plan.patches.length,
          acceptedPatches: plan.patches.length,
          rejectedPatches: 0,
          gpuResident: true,
          fullFieldReadbacks: Number(residentWindow?.fullFieldReadbacks) || 0,
          synchronizedTimeIntegration: residentWindow?.synchronizedTimeIntegration === true,
          haloExchangeIntervalSteps: Number(residentWindow?.haloExchangeIntervalSteps) || 1,
          fluxRefluxIntervalSteps: Number(residentWindow?.fluxRefluxIntervalSteps) || 1,
          pressureCoupling: residentWindow?.pressureCoupling || null,
          pressureSolve: residentWindow?.pressureSolve || null,
        });
        onProgress?.({
          phase: "exchange",
          stage: "resident-exchange",
          completedGlobalSteps: completedSteps,
          targetSteps,
          windowIndex,
          windowCount,
          pressureSolve: residentWindow?.pressureSolve || null,
        });
        continue;
      }

      currentCoarseFields = await advanceBase(stepCount, {
        completedSteps,
        targetSteps,
        windowIndex,
        windowCount,
      });

      latest = await runStaticAdaptiveRefinement({
        plan,
        coarseFields: currentCoarseFields,
        geometryObject,
        geometryStats,
        solverOptions: activeSolverOptions,
        analysisMode,
        maxTriangles,
        previousPatches,
        stepsPerPatch: stepCount,
        stepOffset: completedSteps,
        computeGridConvergence: completedSteps + stepCount >= targetSteps,
        gpuContext,
        runtimeCache,
        onProgress: (progress) => onProgress?.({
          ...progress,
          phase: "solve",
          completedGlobalSteps: completedSteps + stepCount,
          targetSteps,
          windowIndex,
          windowCount,
        }),
      });
      if (!latest) break;

      currentCoarseFields = latest.coarseFields || currentCoarseFields;
      previousPatches = latest.patches || previousPatches;
      completedSteps += stepCount;
      coefficientHistory.push(...(latest.coefficientHistory || []).map((sample) => ({
        ...sample,
        step: completedSteps,
      })));
      couplingHistory.push({
        window: windowIndex,
        step: completedSteps,
        patchCount: previousPatches.length,
        acceptedPatches: Number(latest.qualityGate?.accepted) || 0,
        rejectedPatches: Number(latest.qualityGate?.rejected) || 0,
      });
      if (typeof commitBase === "function") {
        await commitBase(currentCoarseFields, {
          completedSteps,
          targetSteps,
          windowIndex,
          windowCount,
        });
      }
      onProgress?.({
        phase: "exchange",
        stage: "exchange",
        completedGlobalSteps: completedSteps,
        targetSteps,
        windowIndex,
        windowCount,
      });
    }

    if (gpuResident) {
      currentCoarseFields = await baseSolver.readFields({
        velocity: true,
        pressure: true,
        turbulence: false,
        mask: false,
        sdf: true,
      });
      latest = await runStaticAdaptiveRefinement({
        plan,
        coarseFields: currentCoarseFields,
        geometryObject,
        geometryStats,
        solverOptions: activeSolverOptions,
        analysisMode,
        maxTriangles,
        previousPatches: [],
        stepsPerPatch: 0,
        stepOffset: completedSteps,
        computeGridConvergence: true,
        gpuContext,
        runtimeCache,
        collectResidentOnly: true,
        onProgress: (progress) => onProgress?.({
          ...progress,
          phase: "finalize",
          completedGlobalSteps: completedSteps,
          targetSteps,
        }),
      });
      previousPatches = latest?.patches || [];
      coefficientHistory.push(...(latest?.coefficientHistory || []));
    }
  } finally {
    disposePatchRuntimeCache(runtimeCache);
    if (gpuResident) {
      baseSolver.setOptions({ massConservationEnabled: originalMassConservationEnabled });
    }
  }

  if (!latest) return null;
  return {
    ...latest,
    method: gpuResident
      ? "fixed-topology-fully-gpu-resident-coupled-amr"
      : "fixed-topology-gpu-multiblock-amr-coupled",
    dynamic: false,
    meshBuiltBeforeSolve: true,
    regridCount: 0,
    regridIntervalSteps: 0,
    regridHistory: [],
    completedGlobalSteps: completedSteps,
    targetGlobalSteps: targetSteps,
    fineBlockSteps: completedSteps,
    couplingIntervalSteps: gpuResident ? 1 : interval,
    progressIntervalSteps: interval,
    couplingExchanges: gpuResident ? completedSteps : couplingHistory.length,
    reportingWindows: couplingHistory.length,
    couplingHistory,
    compositePressure: latestResidentWindow?.pressureSolve || null,
    compositeTopology: latestResidentWindow?.compositeTopology || null,
    coupling: gpuResident
      ? "per-step-parent-halo+single-composite-leaf-poisson+two-way-volume-restriction"
      : "fixed-topology-parent-halo+two-way-volume-restriction",
    synchronizedTimeStep: gpuResident ? baseSolver.options.dt : compositeDt,
    execution: {
      physics: "gpu",
      massConservation: gpuResident
        ? "gpu-resident-single-composite-fvm-poisson+covered-ghost-flux-reconstruction"
        : "gpu-resident-per-block+batched-interface-reflux",
      meshTopology: "static-before-step-1",
      fieldResidence: gpuResident ? "gpu-throughout-time-integration" : "per-block-gpu",
      cpuGpuExchange: gpuResident ? "scalar-diagnostics-and-final-fields-only" : `every-${interval}-steps`,
      fullFieldReadbacksDuringSolve: gpuResident ? 0 : null,
      finalFieldReadbacks: gpuResident ? previousPatches.length + 1 : null,
      turbulenceStateResident: gpuResident,
      dynamicRegridding: false,
      synchronizedTimeIntegration: gpuResident,
      pressureDomain: gpuResident
        ? "all-leaf-cells-single-matrix-free-poisson"
        : "per-block-dirichlet-halo-with-conservative-coarse-fine-flux-coupling",
      pressurePreconditioner: latestResidentWindow?.pressureSolve?.preconditioner || null,
      requestedPreconditioner: latestResidentWindow?.pressureSolve?.requestedPreconditioner || null,
      pressurePreconditionerWarnings: latestResidentWindow?.pressureSolve?.warnings || [],
      fluxCouplingIntervalSteps: gpuResident ? 1 : interval,
    },
    coarseFields: currentCoarseFields,
    coefficientHistory,
    coefficientAverages: averageCoefficients(coefficientHistory.slice(-8)),
  };
}

function averageCoefficients(samples) {
  if (!samples.length) return null;
  const result = {
    sampleCount: samples.length,
    method: "fixed-static-amr-coupling-window",
  };
  for (const key of ["cd", "cl", "pressureCd", "viscousCd", "pressureCl", "viscousCl"]) {
    const values = samples.map((sample) => Number(sample[key])).filter(Number.isFinite);
    result[key] = values.length
      ? values.reduce((sum, value) => sum + value, 0) / values.length
      : null;
  }
  result.referenceArea = samples.at(-1)?.referenceArea ?? null;
  return result;
}
