const ONE_MILLION_CELLS = 1_000_000;

const MODEL_LABELS = Object.freeze({
  "sst-rans": "k-omega SST RANS",
  "sst-urans": "k-omega SST URANS",
  wale: "WALE LES",
});

function finiteNumber(value, fallback = 0) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function positiveNumber(value, fallback = 0) {
  return Math.max(0, finiteNumber(value, fallback));
}

export function flowModelDisplayName(model) {
  return MODEL_LABELS[String(model || "").toLowerCase()] || MODEL_LABELS["sst-rans"];
}

export function selectAutomaticFlowModel({
  boundaryMethod = "ibm",
  analysisMode = "steady",
  requestedCells = 0,
  allocatedCells = 0,
  wakeRefinement = false,
  wakeBlockCount = 0,
  wakeCells = 0,
  characteristicLength = 0,
  finestCellSize = 0,
  cflTarget = 0.65,
  estimatedGpuBytes = 0,
  availableGpuBytes = 0,
  lesMinimumCells = ONE_MILLION_CELLS,
  lesMinimumCellsAcrossLength = 48,
  lesMaximumCfl = 0.65,
  requiredMemoryHeadroom = 1.2,
} = {}) {
  const mode = analysisMode === "unsteady" ? "unsteady" : "steady";
  const allocated = positiveNumber(allocatedCells);
  const effectiveCells = allocated > 0 ? allocated : positiveNumber(requestedCells);
  const referenceLength = positiveNumber(characteristicLength);
  const dx = positiveNumber(finestCellSize);
  const cellsAcrossLength = referenceLength > 0 && dx > 0
    ? referenceLength / dx
    : 0;
  const hasWakeMesh = wakeRefinement === true && (
    positiveNumber(wakeBlockCount) > 0 || positiveNumber(wakeCells) > 0
  );
  const memoryEstimate = positiveNumber(estimatedGpuBytes);
  const memoryAvailable = positiveNumber(availableGpuBytes);
  const memoryEligible = memoryEstimate <= 0 || memoryAvailable <= 0 ||
    memoryAvailable >= memoryEstimate * Math.max(1, requiredMemoryHeadroom);

  if (boundaryMethod === "cut-cell" && mode === "unsteady") {
    return { policy: "automatic", analysisMode: mode, model: "sst-urans", turbulenceModel: "sst-urans", lesModel: "none",
      displayName: flowModelDisplayName("sst-urans"), lesEligible: false,
      reason: "Static Cut-cell currently supports SST RANS/URANS only; LES is not implemented.",
      unmetLesRequirements: ["cut-cell-les-not-implemented"], metrics: { effectiveCells, cellsAcrossLength, hasWakeMesh, memoryEligible } };
  }

  if (mode === "steady") {
    return {
      policy: "automatic",
      analysisMode: mode,
      model: "sst-rans",
      turbulenceModel: "sst-rans",
      lesModel: "none",
      displayName: flowModelDisplayName("sst-rans"),
      reason: "Steady analyses use SST RANS for mean forces and separated external flow.",
      lesEligible: false,
      metrics: {
        effectiveCells,
        cellsAcrossLength,
        hasWakeMesh,
        memoryEligible,
      },
      unmetLesRequirements: ["unsteady-analysis"],
    };
  }

  const lesChecks = {
    cellBudget: effectiveCells >= Math.max(1, positiveNumber(lesMinimumCells, ONE_MILLION_CELLS)),
    wakeMesh: hasWakeMesh,
    spatialResolution: cellsAcrossLength >= Math.max(1, positiveNumber(lesMinimumCellsAcrossLength, 48)),
    temporalResolution: positiveNumber(cflTarget, 0.65) <= Math.max(0.05, positiveNumber(lesMaximumCfl, 0.65)),
    memoryHeadroom: memoryEligible,
  };
  const unmetLesRequirements = Object.entries(lesChecks)
    .filter(([, passed]) => !passed)
    .map(([name]) => name);
  const lesEligible = unmetLesRequirements.length === 0;
  const model = lesEligible ? "wale" : "sst-urans";

  return {
    policy: "automatic",
    analysisMode: mode,
    model,
    turbulenceModel: model,
    lesModel: lesEligible ? "wale" : "none",
    displayName: flowModelDisplayName(model),
    reason: lesEligible
      ? "The unsteady case has enough cells, wake coverage, time resolution, and GPU headroom for WALE LES."
      : "The unsteady case uses SST URANS because one or more LES resolution gates are not satisfied.",
    lesEligible,
    lesChecks,
    unmetLesRequirements,
    metrics: {
      effectiveCells,
      cellsAcrossLength,
      hasWakeMesh,
      memoryEligible,
      cflTarget: positiveNumber(cflTarget, 0.65),
      estimatedGpuBytes: memoryEstimate,
      availableGpuBytes: memoryAvailable,
    },
  };
}

