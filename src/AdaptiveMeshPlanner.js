import { createPhysicalCartesianGrid } from "./PhysicalGrid.js";
import { collectSurfaceCoverageRegions, createSurfaceBudgetBaseCandidates, selectSurfaceBudgetCandidate, strictMeshBudget } from "./SurfaceBudgetReallocation.js";
import { completeMeshBudget } from "./MeshBudgetCompletion.js?v=20261025-wake-preview1";
import { createSurfaceIntersectionQuery, createSurfacePackingCache, buildSurfaceConformingHierarchy, compactSurfaceConformingHierarchy, resolveMeshReflection } from './SurfaceConformingMesh.js?v=auto-resolution1';
import { optimizeAutomaticMeshBudget } from './AutomaticMeshBudget.js';
import {
  automaticResolutionWarnings, improveAutomaticResolution, inspectAutomaticResolution, wallLayerRequirements,
} from './AutomaticResolutionChecks.js';
import { finalizeAutomaticCartesianPlan, validateTwoToOneBalance } from "./AutomaticCartesianMesher.js?v=20261022-momentum1";
import {
  createAdaptiveMeshControls,
  createNearBodyShellRegions,
  createProjectedWakeStations,
  evaluateSurfaceRegion,
  normalizeFlowDirection,
  resolveMaximumRefinementLevel,
} from "./AdaptiveMeshCriteria.js?v=20261016-coplanar-surface2";

const AXES = Object.freeze(["x", "y", "z"]);
const DEFAULT_WORKGROUP = Object.freeze({ x: 8, y: 4, z: 4 });

export function createBudgetedAdaptiveMesh(options = {}) {
  if (options.refinementLayout === "surface-conforming") return createSurfaceConformingMesh(options);
  if (options.refinementLayout === "wake-graded" && options.wakeRefinement !== false) return createWakeGradedMesh(options);
  const {
  domain,
  objectBounds,
  objectSize = null,
  targetCells = 250000,
  maxCells = targetCells,
  flow = "+x",
  complexity = null,
  workgroup = DEFAULT_WORKGROUP,
  haloCells = 2,
  hMin = null,
  maxLevels = null,
  characteristicLength = null,
  nearBodyRangeC = 0.5,
  wakeLengthC = 0.5,
  curvatureThreshold = 0.2,
  maxNeighborLevelDifference = 1,
  surfaceRefinement = true,
  wakeRefinement = true,
  wakeLevelOffset = 2,
  refinementTransition = 2,
  surfaceBudgetReallocation = false,
  maxFarFieldCellSize = null,
  minimumFarFieldCells = 8,
  geometryObject = null,
  geometryUnitScale = 1,
  fillRemainingBudget = true,
  automaticSurfaceDx = null,
  } = options;
  if(surfaceBudgetReallocation){
    const size=domain?.size;
    if(!size||!AXES.every((a,i)=>Number.isFinite(Number(Array.isArray(size)?size[i]:size[a]))&&Number(Array.isArray(size)?size[i]:size[a])>0))throw new Error('Surface-first AMR requires the specified positive finite domain dimensions.');
    if(hMin!=null&&!(Number(hMin)>0&&Number.isFinite(Number(hMin))))throw new Error('Specified minimum cell width must be positive and finite.');
    if(maxLevels!=null&&(!Number.isInteger(Number(maxLevels))||Number(maxLevels)<1||Number(maxLevels)>8))throw new Error('The existing AMR backend supports maximum refinement levels 1 through 8; the requested limit was not changed.');
  }
  const requestedDomain = normalizeDomain(surfaceBudgetReallocation && domain?.origin && !domain.center
    ? {...domain,center:Object.fromEntries(AXES.map(a=>[a,Number(domain.origin[a])+Number(domain.size[a])/2]))} : domain);
  if(surfaceBudgetReallocation && objectBounds && !containsBounds(boundsFromDomain(requestedDomain),objectBounds)){
    throw new Error('Object surface lies outside the specified analysis domain; surface-first AMR did not change the domain bounds.');
  }
  const boundedObject = normalizeBounds(objectBounds, requestedDomain);
  const budgetCells = surfaceBudgetReallocation
    ? strictMeshBudget(targetCells,maxCells)
    : clampInteger(Math.min(targetCells, maxCells), 8192, 100000000);
  // Keep the complete static budget for the geometry-following mesh. A
  // flow-indicator patch could otherwise place the finest spacing away from
  // the surface after the pilot solve.
  const flowReserveCells = 0;
  const staticBudgetCells = budgetCells - flowReserveCells;
  const halo = clampInteger(haloCells, 2, 6);
  const shape = normalizeComplexity(complexity);
  const coverageGeometry=surfaceBudgetReallocation && geometryObject ? collectSurfaceCoverageRegions(geometryObject,boundedObject,geometryUnitScale) : null;
  if(surfaceBudgetReallocation)shape.surfaceRegionsNormalized=coverageGeometry?.regions || [{
    id:'conservative-object-envelope',min:{x:0,y:0,z:0},max:{x:1,y:1,z:1},focus:{x:.5,y:.5,z:.5},
    surfaceKind:'curved-surface',weight:1,areaWeight:1,priority:1,
  }];
  const flowConfig = normalizeFlowDirection(flow);
  const controls = createAdaptiveMeshControls({
    domain: requestedDomain,
    objectBounds: boundedObject,
    characteristicLength: characteristicLength || maxBoundsSpan(boundedObject),
    hMin,
    maxLevels,
    nearBodyRangeC,
    wakeLengthC,
    curvatureThreshold,
    maxNeighborLevelDifference,
    surfaceRefinement,
    wakeRefinement,
    wakeLevelOffset,
    refinementTransition,
  });
  const geometryResolution = recommendFinestSpacing(boundedObject, shape, controls.maxLevels);
  const wakeReserveCells = 0;
  const nearBodyReserveCells = 0;
  const featureLevelReserveCells = surfaceBudgetReallocation?0:Math.floor(staticBudgetCells * 0.04);
  const surfaceRegions = tagDownstreamSurfaceRegion(
    resolveSurfaceRegions(shape, boundedObject,surfaceBudgetReallocation?Infinity:48).map((region) => ({
      ...region,
      meshCriteria: evaluateSurfaceRegion(region, shape, controls),
    })),
    flowConfig,
  );
  const selectedSurfaceRegions = surfaceBudgetReallocation ? surfaceRegions : deduplicateSurfaceRegions(
    selectSpatiallyDiverseRegions(surfaceRegions, 48),
  );
  const candidates = [];
  const surfaceEstimates=[];
  const reallocation = surfaceBudgetReallocation ? createSurfaceBudgetBaseCandidates({
    domain:requestedDomain,budgetCells,maxFarFieldCellSize,minimumFarFieldCells,
    minimumCellSize:controls.hMin || automaticSurfaceDx,recommendedCellSize:geometryResolution.dx,maxLevels:controls.maxLevels,
  }) : null;
  const legacyBases = reallocation ? [] : [0.012, 0.02, 0.03, 0.045, 0.06, 0.075, 0.09, 0.11, 0.14, 0.18, 0.22].map(baseFraction=>{
    const baseLimit = Math.max(8192, Math.floor(budgetCells * baseFraction));
    const base = createPhysicalCartesianGrid({
      domain: requestedDomain,
      objectSize,
      targetCells: baseLimit,
      maxCells: baseLimit,
      workgroup,
    });
    return base;
  });
  for (const base of reallocation?.bases || legacyBases) {
    const levelPolicy = resolveMaximumRefinementLevel(base.dx, reallocation
      ? {...controls,hMin:reallocation.targetMinimumDx} : controls, geometryResolution.dx);
    const levels = levelPolicy.level;
    if (levels < 1) continue;

    for (const scope of reallocation?[1]:[1, 0.86, 0.72, 0.58]) {
      const strictEnvelopeBounds={min:{},max:{}};
      for(const axis of AXES){strictEnvelopeBounds.min[axis]=boundedObject.min[axis]-base.dx*(1+controls.refinementTransition*.5);strictEnvelopeBounds.max[axis]=boundedObject.max[axis]+base.dx*(1+controls.refinementTransition*.5);}
      const surfaceEnvelope = reallocation ? createPatchFromBounds({
        id:'adaptive-surface-envelope-L1',level:1,parentId:'adaptive-base',parentDomain:base.domain,
        parentDx:base.dx,bounds:strictEnvelopeBounds,haloCells:halo,minimumCellSize:reallocation.targetMinimumDx,
      }) : createRefinementPatch({
        id: "adaptive-surface-envelope-L1",
        level: 1,
        parentId: "adaptive-base",
        parentDomain: base.domain,
        parentDx: base.dx,
        objectBounds: boundedObject,
        flow,
        complexity: shape,
        scope,
        haloCells: halo,
        includeWake: false,
        wakeScale: 0,
        transitionLayers: controls.refinementTransition,
      });
      if (!surfaceEnvelope) continue;
      surfaceEnvelope.focus = "surface-transition";
      surfaceEnvelope.surfaceCoverage = true;
      surfaceEnvelope.surfaceBlock = false;
      surfaceEnvelope.transitionBlock = true;
      surfaceEnvelope.wholeObjectCoverage = true;
      surfaceEnvelope.regionId = "surface-envelope";
      if(reallocation && levels===1)surfaceEnvelope.surfaceBlock=true;

      const patches = [surfaceEnvelope];
      let allocatedCells = base.cellCount + surfaceEnvelope.storageCellCount;
      if (!reallocation && allocatedCells > staticBudgetCells - featureLevelReserveCells) continue;

      const surfacePlanArgs = {
        regions: selectedSurfaceRegions,
        parent: surfaceEnvelope,
        maxLevels: levels,
        haloCells: halo,
        complexity: shape,
        flowConfig,
        controls,
        minimumCellSize: levelPolicy.targetHMin,
        fullSurfaceResolution: !!reallocation,
      };
      const disabledSurfacePlan = {
        patches: [], allocatedCells: 0, coveredRegions: 0, deepestLevel: 1,
        fullSurfaceAtTarget: true, estimatedFullSurfaceCells: 0, warnings: [],
      };
      const surfacePlan = controls.surfaceRefinement
        ? createSurfaceBranchPatches({
          ...surfacePlanArgs,
          budgetCells: Math.max(0, staticBudgetCells - allocatedCells),
        })
        : disabledSurfacePlan;
      if(reallocation)surfaceEstimates.push({base,requiredCells:surfacePlan.fullSurfaceEstimateComplete===false?null:
        allocatedCells+surfacePlan.estimatedFullSurfaceCells});
      if(allocatedCells>staticBudgetCells)continue;
      patches.push(...surfacePlan.patches);
      allocatedCells += surfacePlan.allocatedCells;

      const spacingSatisfied = !reallocation || Math.abs(base.dx/2**levels-reallocation.targetMinimumDx)<=reallocation.targetMinimumDx*1e-8;
      const completeSurface = surfacePlan.fullSurfaceAtTarget && spacingSatisfied;
      const separationPlan=reallocation && completeSurface && controls.wakeRefinement ? createPredictedSeparationPatches({
        base,patches,objectBounds:boundedObject,flowConfig,controls,haloCells:halo,
        targetLevel:surfacePlan.deepestLevel-1,budgetCells:Math.max(0,staticBudgetCells-allocatedCells),
      }) : {patches:[],allocatedCells:0};
      patches.push(...separationPlan.patches);allocatedCells+=separationPlan.allocatedCells;
      let wakePlan = controls.wakeRefinement && completeSurface
        ? createUniformSpareWakePatches({
        base,
        surfaceEnvelope,
        objectBounds: boundedObject,
        flowConfig,
        characteristicLength: controls.characteristicLength,
        wakeLengthC: controls.wakeLengthC,
        haloCells: halo,
        deepestSurfaceLevel: surfacePlan.deepestLevel,
        wakeLevelOffset: controls.wakeLevelOffset,
        minimumCellSize: levelPolicy.targetHMin,
        budgetCells: Math.max(0, staticBudgetCells - allocatedCells),
      }) : {
        patches: [], allocatedCells: 0, coverageLength: 0, connectorLevel: 0,
        connectedToSurface: false, warnings: [], uniformLevel: 0,
      };
      if(reallocation && !validateTwoToOneBalance([
        {id:'adaptive-base',level:0,dx:base.dx,domain:base.domain},...patches,...wakePlan.patches,
      ]).valid)wakePlan={patches:[],allocatedCells:0,coverageLength:0,connectorLevel:0,connectedToSurface:false,uniformLevel:0,
        warnings:['Optional wake was omitted because its transition blocks did not satisfy 2:1 balance. Surface allocation is preserved.']};
      patches.push(...wakePlan.patches);
      allocatedCells += wakePlan.allocatedCells;

      const nearBodyPlan = {
        patches: [],
        allocatedCells: 0,
        coverageRatio: 1,
        warnings: [],
      };

      const finestDx = patches.reduce((minimum, patch) => Math.min(minimum, patch.dx), base.dx);
      const finestSurfaceDx = patches
        .filter((patch) => patch.surfaceBlock)
        .reduce((minimum, patch) => Math.min(minimum, patch.dx), surfaceEnvelope.dx);
      const utilization = allocatedCells / Math.max(1, staticBudgetCells);
      const objectSpan = maxBoundsSpan(boundedObject);
      const characteristicCells = objectSpan / finestSurfaceDx;
      const wakePatches = patches.filter((patch) => patch.wakeBlock);
      const wakeCoverage = wakePlan.coverageLength / Math.max(objectSpan, 1e-12);
      const wakeResolutionCells = wakePatches.reduce(
        (maximum, patch) => Math.max(maximum, patch.wakeLength / Math.max(patch.dx, 1e-12)),
        0,
      );
      const effectiveLeafCells = estimateEffectiveLeafCells(base, patches);
      const leafUtilization = effectiveLeafCells / Math.max(1, budgetCells);
      const refinementLevelCount = 1 + patches.reduce((maximum, patch) => Math.max(maximum, patch.level), 0);
      const regionCoverage = controls.surfaceRefinement
        ? surfacePlan.coveredRegions / Math.max(1, selectedSurfaceRegions.length)
        : 1;
      const geometryResolutionRatio = geometryResolution.dx / Math.max(finestSurfaceDx, 1e-30);
      const score = (
        regionCoverage * 240 +
        Math.min(surfacePlan.coveredRegions, 12) * 14 +
        Math.min(characteristicCells, 1200) * 0.22 +
        Math.min(wakeResolutionCells, 180) * 0.28 +
        Math.min(wakeCoverage, 4.0) * 26 +
        refinementLevelCount * 34 +
        Math.min(geometryResolutionRatio, 2) * 24 +
        Math.min(leafUtilization, 1) * 42 +
        Math.min(utilization, 1) * 30 -
        Math.abs(0.95 - utilization) * 16 +
        (surfacePlan.fullSurfaceAtTarget ? 160 : 0) -
        estimatePatchOverlapPenalty(patches)
      );
      if(reallocation && !validateTwoToOneBalance([
        {id:'adaptive-base',level:0,dx:base.dx,domain:base.domain},...patches,
      ]).valid)continue;
      candidates.push({
        score,
        base,
        patches,
        allocatedCells,
        effectiveLeafCells,
        characteristicCells,
        wakeCoverage,
        wakeResolutionCells,
        wakeBlockCount: wakePatches.length,
        surfaceBlockCount: patches.filter((patch) => patch.surfaceBlock).length,
        surfaceRegionCount: selectedSurfaceRegions.length,
        detectedSurfaceRegionCount: surfaceRegions.length,
        surfaceRegionsCovered: surfacePlan.coveredRegions,
        deepestSurfaceLevel: surfacePlan.deepestLevel,
        wakeConnectorLevel: wakePlan.connectorLevel,
        uniformWakeLevel: wakePlan.uniformLevel || 0,
        wakeConnectedToSurface: wakePlan.connectedToSurface,
        fullSurfaceAtTarget: completeSurface,
        estimatedFullSurfaceCells: surfacePlan.estimatedFullSurfaceCells,
        requiredSurfaceAllocatedCells: surfacePlan.fullSurfaceEstimateComplete===false ? null : base.cellCount+surfaceEnvelope.storageCellCount+surfacePlan.estimatedFullSurfaceCells,
        spacingSatisfied,
        separationCells:separationPlan.allocatedCells,
        nearBodyBlockCount: nearBodyPlan.patches.length,
        nearBodyCoverageRatio: nearBodyPlan.coverageRatio,
        warnings: [...surfacePlan.warnings, ...wakePlan.warnings, ...nearBodyPlan.warnings],
        levelPolicy,
        geometryResolutionRatio,
        refinementLevelCount,
        finestDx,
        finestSurfaceDx,
      });
    }
  }

  const completeSurfaceCandidates = candidates.filter((candidate) => candidate.fullSurfaceAtTarget);
  const surfacePriorityCandidates = completeSurfaceCandidates.length ? completeSurfaceCandidates : candidates;
  const maximumRegionCoverage = surfacePriorityCandidates.reduce(
    (maximum, candidate) => Math.max(maximum, candidate.surfaceRegionsCovered),
    0,
  );
  const broadCoverageCandidates = surfacePriorityCandidates.filter((candidate) => (
    candidate.surfaceRegionsCovered >= Math.max(1, Math.ceil(maximumRegionCoverage * 0.75))
  ));
  const maximumRefinementLevels = broadCoverageCandidates.reduce(
    (maximum, candidate) => Math.max(maximum, candidate.refinementLevelCount),
    0,
  );
  const depthQualifiedCandidates = broadCoverageCandidates.filter((candidate) => (
    candidate.refinementLevelCount === maximumRefinementLevels
  ));
  const maximumWakeCoverage = depthQualifiedCandidates.reduce(
    (maximum, candidate) => Math.max(maximum, candidate.wakeCoverage),
    0,
  );
  const wakeQualifiedCandidates = depthQualifiedCandidates.filter((candidate) => (
    candidate.wakeCoverage >= maximumWakeCoverage * 0.82
  ));
  const maximumEffectiveLeafCells = wakeQualifiedCandidates.reduce(
    (maximum, candidate) => Math.max(maximum, candidate.effectiveLeafCells),
    0,
  );
  const nearMaximumCandidates = wakeQualifiedCandidates.filter((candidate) => (
    candidate.effectiveLeafCells >= maximumEffectiveLeafCells * 0.95
  ));
  nearMaximumCandidates.sort((a, b) => b.score - a.score);
  const selected = reallocation ? selectSurfaceBudgetCandidate(candidates) : nearMaximumCandidates[0] || null;
  if (!selected) {
    const uniformTarget=reallocation?.bases.find(b=>Math.abs(b.dx-reallocation.targetMinimumDx)<=reallocation.targetMinimumDx*1e-8);
    const fallback = reallocation ? {base:uniformTarget||reallocation.bases.at(-1),warnings:uniformTarget?[]:[
      'Surface-first AMR cannot construct the required surface bands and transition cells within the specified constraints.',
    ]} : createMinimumSpacingAwareBaseGrid({
      domain: requestedDomain,
      objectSize,
      budgetCells,
      minimumCellSize: controls.hMin,
      workgroup,
    });
    const base = fallback.base;
    const warnings = uniformTarget?[]:[
      "Adaptive surface patches do not fit inside the allocated-cell budget; using a uniform Cartesian fallback.",
      ...fallback.warnings,
    ];
    if (uniformTarget && fillRemainingBudget && budgetCells - base.cellCount > budgetCells * 0.02) {
      warnings.push(`${budgetCells - base.cellCount} cells remain unused: the entire fixed domain is already at the minimum permitted spacing.`);
    }
    const meshStatistics = buildMeshStatistics({
      base,
      patches: [],
      budgetCells,
      requestedHMin: controls.hMin,
      warnings,
    });
    return finalizeAutomaticCartesianPlan({
      version: 1,
      method: uniformTarget?"uniform-surface-target-cartesian":"uniform-cartesian-fallback",
      adaptive: false,
      reason: "cell budget or minimum-spacing constraint cannot accommodate a halo-backed refinement patch",
      budgetCells,
      allocatedCells: base.cellCount,
      effectiveLeafCells: base.cellCount,
      estimatedGpuBytes: base.estimatedGpuBytes,
      statistics: meshStatistics,
      base,
      patches: [],
      finestDx: base.dx,
      refinementRatio: 1,
      quality: {
        ...base.quality,
        requestedMinimumDx: controls.hMin,
        achievedMinimumDx: base.dx,
        fullSurfaceAtTarget: !!uniformTarget,
        budgetCompletion: { enabled: !!reallocation && fillRemainingBudget, initialAllocatedCells: base.cellCount,
          addedAllocatedCells: 0, targetCells: budgetCells, remainingCells: budgetCells - base.cellCount,
          budgetUtilization: base.cellCount / budgetCells,
          stopReason: uniformTarget ? "minimum-spacing-domain-capacity" : "surface-requirements-not-met" },
        ...(reallocation?{canSolve:!!uniformTarget,surfaceBudgetReallocation:{enabled:true,feasible:!!uniformTarget,
          maxFarFieldCellSize:reallocation.maxFarFieldCellSize,minimumFarFieldCells:reallocation.minimumFarFieldCells,
          failureReasons:uniformTarget?[]:['surface-and-transition-budget'],attemptedBaseGrids:reallocation.bases.map(b=>({dx:b.dx,cells:b.cellCount})),
          requestedDomain:requestedDomain}}:{}),
        warnings,
        levelCellCounts: meshStatistics.levelCellCounts,
        surfaceCells: 0,
        wakeCells: 0,
        nearBodyCells: 0,
        haloCells: 0,
      },
    }, { ghostCells: halo });
  }

  if (reallocation && fillRemainingBudget && controls.surfaceRefinement && !controls.hMin && !automaticSurfaceDx && selected.fullSurfaceAtTarget) {
    // With no user-specified width, spend the budget on a finer complete surface
    // first. Never accept a partial-surface trial or change an explicit h_min.
    let target = selected.finestSurfaceDx, finestCompleteTarget = null;
    for (let attempt = 0; attempt < controls.maxLevels; attempt++) {
      target *= 0.5;
      const trial = createBudgetedAdaptiveMesh({ ...options, fillRemainingBudget: false, automaticSurfaceDx: target });
      if (!trial.quality.canSolve || !trial.quality.fullSurfaceAtTarget) break;
      finestCompleteTarget = target;
    }
    if (finestCompleteTarget) return createBudgetedAdaptiveMesh({ ...options, automaticSurfaceDx: finestCompleteTarget });
  }

  if (reallocation && fillRemainingBudget && selected.fullSurfaceAtTarget) {
    const completed = completeMeshBudget({
      base: selected.base, patches: selected.patches, budgetCells, minimumDx: selected.finestSurfaceDx,
      objectBounds: boundedObject,
      resizePatch: (patch, bounds, parent) => {
        const geometry = createPatchFromBounds({ ...patch, bounds, parentDomain: parent.domain, parentDx: parent.dx,
          alignment: "partition", minimumCellSize: selected.finestSurfaceDx });
        if (!geometry) return null;
        return { ...patch, grid: geometry.grid, storageGrid: geometry.storageGrid,
          coreCellCount: geometry.coreCellCount, storageCellCount: geometry.storageCellCount,
          domain: geometry.domain, storageDomain: geometry.storageDomain, budgetExpanded: true };
      },
    });
    selected.patches = completed.patches; selected.allocatedCells = completed.allocatedCells;
    selected.effectiveLeafCells = estimateEffectiveLeafCells(selected.base, selected.patches);
    selected.budgetCompletion = completed.stats;
  }

  const selectedWarnings = [...selected.warnings];
  if (selected.budgetCompletion?.remainingCells > budgetCells * 0.02) {
    selectedWarnings.push(selected.budgetCompletion.stopReason === "iteration-limit"
      ? `${selected.budgetCompletion.remainingCells} cells remain unused: the bounded budget-completion iteration limit was reached.`
      : `${selected.budgetCompletion.remainingCells} cells remain unused: no additional coarse transition increment fits while preserving surface spacing, uniform wake and 2:1 constraints.`);
  }
  if(reallocation && !coverageGeometry)selectedWarnings.push('No triangle geometry was supplied; surface allocation conservatively covers the complete object bounds, including interior storage.');
  const requestedSurfaceDx = Number(controls.hMin);
  const selectedSurfaceAllocation = selected.patches
    .filter((patch) => patch.surfaceBlock)
    .reduce((total, patch) => total + Number(patch.storageCellCount || 0), 0);
  const estimatedMissingCells = reallocation ? (selected.requiredSurfaceAllocatedCells==null?null:Math.max(0,selected.requiredSurfaceAllocatedCells-budgetCells)) : controls.surfaceRefinement ? Math.max(
    0,
    Number(selected.estimatedFullSurfaceCells || 0) - selectedSurfaceAllocation,
  ) : 0;
  const surfaceBudgetLimited = (
    !selected.fullSurfaceAtTarget ||
    selected.surfaceRegionsCovered < selected.surfaceRegionCount
  );
  if(reallocation && surfaceBudgetLimited){
    selectedWarnings.push('Requested surface resolution is NOT satisfied. Analysis must not start with this preview mesh.');
    if(!selected.spacingSatisfied)selectedWarnings.push('The specified minimum cell width is not reachable on this fixed-domain dyadic Cartesian lattice or within the maximum refinement level; the requested width was not changed.');
    if(estimatedMissingCells>0)selectedWarnings.push(`Surface plus base, halo and transition allocation needs approximately ${selected.requiredSurfaceAllocatedCells} cells; ${estimatedMissingCells} exceed the specified budget.`);
    if(selected.requiredSurfaceAllocatedCells==null)selectedWarnings.push('A complete surface-band estimate could not be constructed with the required transition collars.');
  }
  if (
    !reallocation && controls.surfaceRefinement &&
    surfaceBudgetLimited &&
    requestedSurfaceDx > 0 &&
    selected.finestSurfaceDx > requestedSurfaceDx * (1 + 1e-9)
  ) {
    selectedWarnings.push(
      `Requested h_min=${requestedSurfaceDx.toExponential(3)} m cannot cover the selected surface regions within N_max; actual surface minimum is ${selected.finestSurfaceDx.toExponential(3)} m and approximately ${Math.round(estimatedMissingCells).toLocaleString()} additional allocated cells would be required.`,
    );
  }
  const meshStatistics = buildMeshStatistics({
    base: selected.base,
    patches: selected.patches,
    budgetCells,
    requestedHMin: controls.hMin,
    effectiveLeafCells: selected.effectiveLeafCells,
    warnings: selectedWarnings,
  });
  return finalizeAutomaticCartesianPlan({
    version: 6,
    method: "budgeted-surface-distance-graded-cartesian",
    adaptive: true,
    reason: "surface-first distance-graded bands with an optional uniform spare-budget wake",
    budgetCells,
    staticBudgetCells,
    flowReserveCells,
    wakeReserveCells,
    nearBodyReserveCells,
    featureLevelReserveCells,
    allocatedCells: selected.allocatedCells,
    effectiveLeafCells: selected.effectiveLeafCells,
    estimatedGpuBytes: selected.allocatedCells * 132,
    statistics: meshStatistics,
    base: selected.base,
    patches: selected.patches,
    finestDx: selected.finestDx,
    refinementRatio: selected.base.dx / Math.max(selected.finestDx, 1e-30),
    quality: {
      targetCells: budgetCells,
      maxCells: budgetCells,
      characteristicCells: selected.characteristicCells,
      recommendedFinestDx: geometryResolution.dx,
      minimumObjectCells: geometryResolution.minimumObjectCells,
      geometryResolutionSatisfied: selected.finestSurfaceDx <= geometryResolution.dx * 1.05,
      geometryResolutionRatio: selected.geometryResolutionRatio,
      isotropicPerLevel: true,
      levelCount: selected.refinementLevelCount,
      patchCount: selected.patches.length,
      surfaceBlockCount: selected.surfaceBlockCount,
      surfaceRegionCount: selected.surfaceRegionCount,
      detectedSurfaceRegionCount: selected.detectedSurfaceRegionCount,
      surfaceRegionsCovered: selected.surfaceRegionsCovered,
      surfaceCoverageRatio: selected.surfaceRegionsCovered / Math.max(1, selected.detectedSurfaceRegionCount),
      wakeBlockCount: selected.wakeBlockCount,
      budgetUtilization: selected.allocatedCells / budgetCells,
      budgetCompletion: selected.budgetCompletion || { enabled: false },
      staticBudgetUtilization: selected.allocatedCells / Math.max(1, staticBudgetCells),
      leafBudgetUtilization: selected.effectiveLeafCells / Math.max(1, budgetCells),
      flowReserveCells,
      wakeReserveCells,
      nearBodyReserveCells,
      featureLevelReserveCells,
      wakeCoverageLengths: selected.wakeCoverage,
      finestWakeCells: selected.wakeResolutionCells,
      deepestSurfaceLevel: selected.deepestSurfaceLevel,
      wakeConnectorLevel: selected.wakeConnectorLevel,
      uniformWakeLevel: selected.uniformWakeLevel,
      wakeConnectedToSurface: selected.wakeConnectedToSurface,
      nearBodyBlockCount: selected.nearBodyBlockCount,
      nearBodyCoverageRatio: selected.nearBodyCoverageRatio,
      requestedMinimumDx: controls.hMin,
      targetMinimumDx: selected.levelPolicy.targetHMin,
      achievedMinimumDx: selected.finestDx,
      baseDx: selected.base.dx,
      automaticLevelLimit: controls.automaticLevelLimit,
      maximumRefinementLevel: selected.levelPolicy.level,
      fullSurfaceAtTarget: selected.fullSurfaceAtTarget,
      estimatedFullSurfaceCells: selected.estimatedFullSurfaceCells,
      estimatedMissingCells,
      separationCells:selected.separationCells||0,
      ...(reallocation?{canSolve:!controls.surfaceRefinement||!surfaceBudgetLimited,surfaceBudgetReallocation:{
        enabled:true,feasible:!controls.surfaceRefinement||!surfaceBudgetLimited,
        referenceBaseDx:reallocation.referenceBaseDx,maxFarFieldCellSize:reallocation.maxFarFieldCellSize,
        targetMinimumDx:reallocation.targetMinimumDx,
        minimumFarFieldCells:reallocation.minimumFarFieldCells,
        addedCoarserBaseLevels:Math.max(0,Math.round(Math.log2(selected.base.dx/reallocation.referenceBaseDx))),
        requiredSurfaceAllocatedCells:selected.requiredSurfaceAllocatedCells,
        surfaceCoverageBasis:coverageGeometry?'all-triangle-bounds':'conservative-object-envelope',
        triangleCount:coverageGeometry?.triangleCount??null,
        separationPolicy:'geometry-projected-downstream-proximity-not-detected-flow-separation',
        failureReasons:surfaceBudgetLimited?[!selected.spacingSatisfied?'minimum-spacing-or-level-limit':estimatedMissingCells>0?'surface-and-transition-budget':'surface-coverage-or-collar']:[],
        attemptedBaseGrids:reallocation.bases.map(b=>({dx:b.dx,cells:b.cellCount,
          spacingCompatible:Math.abs(Math.log2(b.dx/reallocation.targetMinimumDx)-Math.round(Math.log2(b.dx/reallocation.targetMinimumDx)))<1e-8&&Math.log2(b.dx/reallocation.targetMinimumDx)<=controls.maxLevels+1e-8,
          requiredSurfaceAllocatedCells:surfaceEstimates.some(c=>c.base===b&&c.requiredCells!=null)?Math.min(...surfaceEstimates.filter(c=>c.base===b&&c.requiredCells!=null).map(c=>c.requiredCells)):null,
          surfaceSatisfied:candidates.some(c=>c.base===b&&c.fullSurfaceAtTarget)})),
        requestedDomain:requestedDomain,
      }}:{}),
      actualSurfaceMinimumDx: selected.finestSurfaceDx,
      wakeLengthC: controls.wakeLengthC,
      nearBodyRangeC: controls.nearBodyRangeC,
      curvatureThreshold: controls.curvatureThreshold,
      maxNeighborLevelDifference: controls.maxNeighborLevelDifference,
      surfaceRefinement: controls.surfaceRefinement,
      wakeRefinement: controls.wakeRefinement,
      wakeLevelOffset: controls.wakeLevelOffset,
      refinementTransition: controls.refinementTransition,
      flowDirection: { ...flowConfig.vector },
      flowDirectionNormalized: true,
      warnings: selectedWarnings,
      levelCellCounts: meshStatistics.levelCellCounts,
      surfaceCells: meshStatistics.surfaceCells,
      wakeCells: meshStatistics.wakeCells,
      nearBodyCells: meshStatistics.nearBodyCells,
      transitionCells: meshStatistics.transitionCells,
      balancingOverhead: meshStatistics.balancingOverhead,
      haloCells: meshStatistics.haloCells,
      criteria: {
        sdfWallDistance: true,
        meanCurvature: selected.patches.some((patch) => patch.featureGuide?.meanCurvature > 0),
        maxCurvature: selected.patches.some((patch) => patch.featureGuide?.maxCurvature > 0),
        sharpEdges: selected.patches.some((patch) => patch.featureGuide?.sharpEdgeRatio > 0),
        thinFeatures: selected.patches.some((patch) => patch.featureGuide?.thinness < 0.2),
        wake: selected.wakeBlockCount > 0,
        flowIndicators: flowReserveCells > 0,
        localizedFeatureLevel: selected.patches.some((patch) => !!patch.featureBounds),
        multiBlockSurface: selected.surfaceBlockCount > 2,
        dedicatedWakeCorridor: selected.wakeBlockCount > 0,
        uniformSpareBudgetWake: selected.wakeBlockCount > 0,
        projectedArbitraryDirectionWake: selected.wakeBlockCount > 0,
        minimumSpacingRestrictedToSurface: true,
        curvatureAwareSurfaceCoarsening: true,
        thinFeatureProtection: true,
        strictAllocatedCellBudget: true,
      },
    },
  }, { ghostCells: halo });
}

export function createFlowDrivenRefinementPatch(plan, report, {
  haloCells = 3,
  minimumStorageCells = 4096,
} = {}) {
  if (!plan?.adaptive || !report?.valid || !report.bounds || !report.weightedCenter) return null;
  const reservedCells = Math.max(0, Number(plan.flowReserveCells) || 0);
  const availableCells = Math.min(
    reservedCells,
    Math.max(0, Number(plan.budgetCells) - Number(plan.allocatedCells)),
  );
  if (availableCells < minimumStorageCells) return null;

  const parents = [...(plan.patches || [])].sort((left, right) => (
    Number(right.level || 0) - Number(left.level || 0) ||
    domainVolume(left.domain) - domainVolume(right.domain) ||
    String(left.id).localeCompare(String(right.id))
  ));
  if (plan.base) parents.push({
    id: "adaptive-base",
    level: 0,
    dx: plan.base.dx,
    domain: plan.base.domain,
  });
  const parent = parents.find((candidate) => pointInsideDomain(report.weightedCenter, candidate.domain));
  if (!parent?.domain || !(parent.dx > 0)) return null;

  const parentBounds = boundsFromDomain(parent.domain);
  const childDx = parent.dx * 0.5;
  const halo = clampInteger(haloCells, 2, 6);
  const center = {};
  const half = {};
  for (const axis of AXES) {
    center[axis] = clampNumber(
      finite(report.weightedCenter[axis], (parentBounds.min[axis] + parentBounds.max[axis]) * 0.5),
      parentBounds.min[axis] + childDx * 3,
      parentBounds.max[axis] - childDx * 3,
    );
    const reportSpan = Math.max(0, report.bounds.max[axis] - report.bounds.min[axis]);
    const parentSpan = parentBounds.max[axis] - parentBounds.min[axis];
    half[axis] = Math.max(childDx * 3, Math.min(reportSpan * 0.5, parentSpan * 0.26));
  }

  for (let attempt = 0; attempt < 18; attempt += 1) {
    const raw = { min: {}, max: {} };
    for (const axis of AXES) {
      raw.min[axis] = Math.max(parentBounds.min[axis], center[axis] - half[axis]);
      raw.max[axis] = Math.min(parentBounds.max[axis], center[axis] + half[axis]);
    }
    const aligned = alignBoundsToParent(raw, parentBounds, parent.dx);
    const grid = {};
    for (const axis of AXES) {
      grid[axis] = Math.max(4, Math.round((aligned.max[axis] - aligned.min[axis]) / childDx));
    }
    const storageGrid = {
      x: grid.x + halo * 2,
      y: grid.y + halo * 2,
      z: grid.z + halo * 2,
    };
    const storageCellCount = cellCount(storageGrid);
    if (storageCellCount <= availableCells) {
      const domain = domainFromBounds(aligned, childDx);
      const storageDomain = storageDomainForPatch(aligned, storageGrid, childDx, halo);
      return {
        id: `adaptive-flow-L${Number(parent.level || 0) + 1}-${String(parent.id || "base").replace(/[^a-zA-Z0-9_-]/g, "-").slice(-28)}`,
        level: Number(parent.level || 0) + 1,
        parentId: parent.id,
        ratioToParent: 2,
        parentDx: parent.dx,
        dx: childDx,
        grid,
        storageGrid,
        haloCells: halo,
        coreCellCount: cellCount(grid),
        storageCellCount,
        domain,
        storageDomain,
        focus: "pressure-gradient+vorticity+q",
        wakeAxis: null,
        wakeSign: 0,
        wakeLength: 0,
        wakeCells: 0,
        wakeCrossPad: 0,
        surfaceCoverage: false,
        surfaceBlock: false,
        wholeObjectCoverage: false,
        wakeBlock: true,
        flowIndicators: {
          method: report.method,
          sampledCells: report.sampledCells,
          selectedCells: report.selectedCells,
          selectedFraction: report.selectedFraction,
          thresholds: report.thresholds,
          maxima: report.maxima,
        },
      };
    }
    for (const axis of AXES) half[axis] *= 0.82;
  }
  return null;
}

export function adaptiveMeshSummary(plan) {
  if (!plan) return null;
  return {
    version: plan.version,
    method: plan.method,
    refinementLayout: plan.refinementLayout || null,
    adaptive: !!plan.adaptive,
    reason: plan.reason,
    budgetCells: plan.budgetCells,
    staticBudgetCells: plan.staticBudgetCells ?? plan.budgetCells,
    flowReserveCells: plan.flowReserveCells ?? 0,
    wakeReserveCells: plan.wakeReserveCells ?? 0,
    nearBodyReserveCells: plan.nearBodyReserveCells ?? 0,
    featureLevelReserveCells: plan.featureLevelReserveCells ?? 0,
    allocatedCells: plan.allocatedCells,
    effectiveLeafCells: plan.effectiveLeafCells,
    estimatedGpuBytes: plan.estimatedGpuBytes,
    statistics: plan.statistics || null,
    automaticMeshing: plan.automaticMeshing || null,
    topology: plan.topology ? {
      method: plan.topology.method,
      blockCells: plan.topology.blockCells,
      ghostCells: plan.topology.ghostCells,
      ordering: plan.topology.ordering,
      levelCount: plan.topology.levelCount,
      patchCount: plan.topology.patchCount,
      blockCount: plan.topology.blockCount,
      balance: plan.topology.balance,
      distributable: plan.topology.distributable,
    } : null,
    finestDx: plan.finestDx,
    refinementRatio: plan.refinementRatio,
    base: plan.base ? {
      grid: plan.base.grid,
      dx: plan.base.dx,
      cellCount: plan.base.cellCount,
      domain: plan.base.domain,
    } : null,
    patches: (plan.patches || []).map((patch) => ({
      id: patch.id,
      level: patch.level,
      parentId: patch.parentId,
      ratioToParent: patch.ratioToParent,
      grid: patch.grid,
      storageGrid: patch.storageGrid,
      dx: patch.dx,
      coreCellCount: patch.coreCellCount,
      storageCellCount: patch.storageCellCount,
      haloCells: patch.haloCells,
      domain: patch.domain,
      storageDomain: patch.storageDomain,
      focus: patch.focus,
      wakeAxis: patch.wakeAxis,
      wakeSign: patch.wakeSign,
      wakeLength: patch.wakeLength,
      wakeCells: patch.wakeCells,
      wakeCrossPad: patch.wakeCrossPad,
      wakeDirection: patch.wakeDirection || null,
      wakeBlock: patch.wakeBlock === true,
      gradedWakeBlock: patch.gradedWakeBlock === true,
      wakeConnection: patch.wakeConnection || null,
      uniformWakeBlock: patch.uniformWakeBlock === true,
      wakeTransitionBlock: patch.wakeTransitionBlock === true,
      wakeLevelOffset: patch.wakeLevelOffset ?? null,
      wakeStartC: patch.wakeStartC ?? null,
      wakeEndC: patch.wakeEndC ?? null,
      surfaceCoverage: patch.surfaceCoverage !== false,
      surfaceBlock: patch.surfaceBlock === true,
      transitionBlock: patch.transitionBlock === true,
      wholeObjectCoverage: patch.wholeObjectCoverage === true,
      regionId: patch.regionId || null,
      regionPriority: patch.regionPriority ?? null,
      surfaceNormalAxis: patch.surfaceNormalAxis || null,
      surfaceNormalSign: patch.surfaceNormalSign || 0,
      surfaceKind: patch.surfaceKind || null,
      featureAxis: patch.featureAxis || null,
      forceFinest: patch.forceFinest === true,
      wakeConnector: patch.wakeConnector === true,
      nearBodyBlock: patch.nearBodyBlock === true,
      surfaceCoverageMode: patch.surfaceCoverageMode || null,
      meshCriteria: patch.meshCriteria || null,
      featureGuide: patch.featureGuide || null,
      featureBounds: patch.featureBounds || null,
      flowIndicators: patch.flowIndicators || null,
    })),
    quality: plan.quality,
  };
}

function createRefinementPatch({
  id,
  level,
  parentId,
  parentDomain,
  parentDx,
  objectBounds,
  flow,
  complexity,
  scope,
  haloCells,
  includeWake,
  wakeScale = 1,
  localized = false,
  transitionLayers = 2,
}) {
  const parentBounds = boundsFromDomain(parentDomain);
  const objectSpan = maxBoundsSpan(objectBounds);
  const rawFeatureBounds = level > 1
    ? denormalizeFeatureBounds(complexity.featureBoundsNormalized, objectBounds)
    : null;
  const flowConfig = parseFlow(flow);
  const refinementBounds = localized
    ? (rawFeatureBounds
      ? shrinkBoundsAroundCenter(rawFeatureBounds, 0.56 ** Math.max(0, level - 2))
      : createLeadingSurfaceBounds(objectBounds, flowConfig, level))
    : objectBounds;
  const featureBounds = localized ? refinementBounds : rawFeatureBounds;
  const featureIntensity = Math.max(
    complexity.meanCurvature,
    complexity.maxCurvature,
    Math.min(1, complexity.sharpEdgeRatio * 3),
    Math.min(1, (1 - complexity.thinness) * 0.75),
  );
  const baseShapeFocus = complexity.className === "high" ? 0.10 : complexity.className === "medium" ? 0.14 : 0.17;
  const shapeFocus = baseShapeFocus * (1 - featureIntensity * 0.22);
  const paddingSpan = localized ? maxBoundsSpan(refinementBounds) : objectSpan;
  const transitionFactor = clampNumber(0.2 + Number(transitionLayers) * 0.18, 0.35, 0.92);
  const minimumPad = localized
    ? Math.max(parentDx * 0.6, paddingSpan * shapeFocus * scope * 0.5)
    : Math.max(parentDx * transitionFactor, paddingSpan * shapeFocus * scope * 0.32);
  const raw = {
    min: {},
    max: {},
  };
  for (const axis of AXES) {
    raw.min[axis] = refinementBounds.min[axis] - minimumPad;
    raw.max[axis] = refinementBounds.max[axis] + minimumPad;
  }

  let wakeLength = 0;
  let wakeCrossPad = 0;
  if (includeWake) {
    const wakeFactor = complexity.className === "high" ? 1.55 : complexity.className === "medium" ? 1.35 : 1.15;
    const featureBoost = 1 + complexity.score * 0.22 + (1 - complexity.thinness) * 0.20;
    wakeLength = Math.max(
      objectSpan * 1.25 * wakeScale,
      objectSpan * wakeFactor * featureBoost * scope * wakeScale,
    );
    if (flowConfig.sign > 0) raw.max[flowConfig.axis] += wakeLength;
    else raw.min[flowConfig.axis] -= wakeLength;

    const crossFactor = complexity.className === "high" ? 0.14 : complexity.className === "medium" ? 0.12 : 0.10;
    wakeCrossPad = objectSpan * crossFactor * scope * Math.sqrt(wakeScale);
    for (const axis of AXES) {
      if (axis === flowConfig.axis) continue;
      raw.min[axis] = Math.min(raw.min[axis], refinementBounds.min[axis] - wakeCrossPad);
      raw.max[axis] = Math.max(raw.max[axis], refinementBounds.max[axis] + wakeCrossPad);
    }
  }

  const aligned = alignBoundsToParent(raw, parentBounds, parentDx);
  if (!containsBounds(aligned, refinementBounds)) return null;
  if (includeWake) {
    wakeLength = flowConfig.sign > 0
      ? Math.max(0, aligned.max[flowConfig.axis] - refinementBounds.max[flowConfig.axis])
      : Math.max(0, refinementBounds.min[flowConfig.axis] - aligned.min[flowConfig.axis]);
  }
  const dx = parentDx * 0.5;
  const grid = {};
  for (const axis of AXES) {
    grid[axis] = Math.max(2, Math.round((aligned.max[axis] - aligned.min[axis]) / dx));
  }
  const storageGrid = {
    x: grid.x + haloCells * 2,
    y: grid.y + haloCells * 2,
    z: grid.z + haloCells * 2,
  };
  const domain = domainFromBounds(aligned, dx);
  const storageDomain = {
    origin: {
      x: aligned.min.x - haloCells * dx,
      y: aligned.min.y - haloCells * dx,
      z: aligned.min.z - haloCells * dx,
    },
    size: {
      x: storageGrid.x * dx,
      y: storageGrid.y * dx,
      z: storageGrid.z * dx,
    },
    center: {
      x: (aligned.min.x + aligned.max.x) * 0.5,
      y: (aligned.min.y + aligned.max.y) * 0.5,
      z: (aligned.min.z + aligned.max.z) * 0.5,
    },
    cellSize: dx,
    unit: "m",
  };

  return {
    id,
    level,
    parentId,
    ratioToParent: 2,
    parentDx,
    dx,
    grid,
    storageGrid,
    haloCells,
    coreCellCount: cellCount(grid),
    storageCellCount: cellCount(storageGrid),
    domain,
    storageDomain,
    focus: includeWake
      ? (featureBounds ? "curvature+feature+near-wake" : level > 1 ? "surface+near-wake" : "surface+extended-wake")
      : (featureBounds ? "curvature+feature" : "surface-detail"),
    wakeAxis: flowConfig.axis,
    wakeSign: flowConfig.sign,
    wakeLength,
    wakeCells: wakeLength / dx,
    wakeCrossPad,
    surfaceCoverage: containsBounds(aligned, objectBounds),
    featureBounds,
    featureGuide: {
      meanCurvature: complexity.meanCurvature,
      maxCurvature: complexity.maxCurvature,
      sharpEdgeRatio: complexity.sharpEdgeRatio,
      openEdgeRatio: complexity.openEdgeRatio,
      thinness: complexity.thinness,
      featureSizeRatio: complexity.featureSizeRatio,
      leadingEdgeRatio: complexity.leadingEdgeRatio,
      trailingEdgeRatio: complexity.trailingEdgeRatio,
    },
  };
}

function createSurfaceConformingMesh(options) {
  const rawSize=options.domain?.size;
  if (!rawSize || !AXES.every((a,i)=>Number.isFinite(Number(Array.isArray(rawSize)?rawSize[i]:rawSize[a])) && Number(Array.isArray(rawSize)?rawSize[i]:rawSize[a])>0)) throw new Error('A positive finite analysis domain is required.');
  const domain=normalizeDomain(options.domain?.origin && !options.domain.center
    ? {...options.domain,center:Object.fromEntries(AXES.map(a=>[a,options.domain.origin[a]+options.domain.size[a]/2]))} : options.domain);
  const rootBounds=boundsFromDomain(domain);
  if (options.objectBounds && !containsBounds(rootBounds,options.objectBounds)) throw new Error('Object surface lies outside the analysis domain.');
  if (options.hMin!=null && !(Number.isFinite(Number(options.hMin)) && Number(options.hMin)>0)) throw new Error('Minimum cell width must be positive and finite.');
  if (options.maxLevels!=null && (!Number.isInteger(Number(options.maxLevels)) || options.maxLevels<1 || options.maxLevels>8)) throw new Error('Maximum refinement level must be 1 through 8.');
  const object=normalizeBounds(options.objectBounds,domain),shape=normalizeComplexity(options.complexity);
  const budgetCells=strictMeshBudget(options.targetCells??250000,options.maxCells??options.targetCells??250000);
  const controls=createAdaptiveMeshControls({...options,domain,objectBounds:object,wakeLengthC:options.wakeLengthC??3}),flow=normalizeFlowDirection(options.flow??'+x');
  const policy=createSurfaceBudgetBaseCandidates({domain,budgetCells,minimumFarFieldCells:options.minimumFarFieldCells??4,
    maxFarFieldCellSize:options.maxFarFieldCellSize,minimumCellSize:controls.hMin,
    recommendedCellSize:recommendFinestSpacing(object,shape,controls.maxLevels).dx,maxLevels:controls.maxLevels});
  const query=createSurfaceIntersectionQuery(options.geometryObject,object,options.geometryUnitScale??1);
  const geometryProbes=query.resolutionFeatures();
  const layers=wallLayerRequirements(options.boundaryLayerSamples,query.acceptsWallLayerSample);
  const inspect=(base,patches)=>inspectAutomaticResolution({base,patches},geometryProbes,layers);
  const validate=(candidate,mesh)=>validateTwoToOneBalance(
    [{id:'adaptive-base',level:0,dx:candidate.dx,domain:candidate.domain},...mesh.patches]).valid;
  const groundFace=options.ground ? (options.ground.enabled ? options.ground.direction || '-Y' : null)
    : options.domain?.alignment?.groundFace;
  const reflection=resolveMeshReflection({domain,objectBounds:object,flow:flow.vector,groundFace,query,symmetryAxis:options.symmetryAxis});
  const halo=clampInteger(options.haloCells??2,2,6),attempted=[];
  const rejectedTrials=new Map(),packingCache=createSurfacePackingCache(),candidateTimings=[];
  const evaluate=(candidate,level)=>{
    const started=options.profileSetup===true?performance.now():0;
    const key=`${candidate.dx}|${level}`;
    if(rejectedTrials.has(key))return {mesh:rejectedTrials.get(key),cached:true};
    const mesh=level===0 ? {patches:[],allocatedCells:candidate.cellCount,surfaceAllocatedCells:candidate.cellCount,requiredCells:candidate.cellCount,feasible:true,wakeLevel:0,wakeLength:0}
      : buildSurfaceConformingHierarchy({packingCache,base:candidate,depth:level,query,objectBounds:object,budgetCells,haloCells:halo,
        transition:controls.refinementTransition,makePatch:createPatchFromBounds,flow:flow.vector,
        wakeLength:controls.wakeRefinement ? controls.wakeLengthC*controls.characteristicLength : 0,
        wakeLevelOffset:controls.wakeLevelOffset,fillRemainingBudget:options.fillRemainingBudget!==false,
        fillFixedSpacingBudget:options.redistributeFixedSpacing===true&&controls.hMin!=null,
        reflection,onMeshStage:options.onMeshStage,
        retainPackingInput:options.compactBlocks===true});
    if(options.profileSetup===true)candidateTimings.push({baseDx:candidate.dx,depth:level,ms:performance.now()-started,feasible:mesh.feasible,allocatedCells:mesh.allocatedCells??null});
    // Failed candidates retain only their small cost summary, not full meshes.
    if(!mesh.feasible)rejectedTrials.set(key,mesh);
    return {mesh,cached:false};
  };
  let selected=null,base=null,depth=0;
  for (const candidate of [...policy.bases].reverse()) {
    const requested=controls.hMin ? Math.log2(candidate.dx/controls.hMin) : null;
    if (requested!=null && (Math.abs(requested-Math.round(requested))>1e-8 ||
        Math.round(requested)<(options.redistributeFixedSpacing===true?1:0) || requested>controls.maxLevels)) continue;
    const depths=requested!=null ? [Math.round(requested)] : Array.from({length:controls.maxLevels},(_,i)=>controls.maxLevels-i);
    for (const level of depths) {
      const {mesh:trial}=evaluate(candidate,level);
      attempted.push({dx:candidate.dx,depth:level,cells:candidate.cellCount,requiredSurfaceAllocatedCells:trial.requiredCells,estimateComplete:trial.estimateComplete!==false});
      if (trial.feasible) {selected=trial;base=candidate;depth=level;break;}
    }
    if (selected) break;
  }
  let autoBudgetOptimization={enabled:false,stopReason:'surface-requirements-not-met',targetUtilization:.95,targetReached:false};
  if(selected){
    const optimized=optimizeAutomaticMeshBudget({initial:{base,depth,mesh:selected},allBases:policy.allBases,
      maxLevels:controls.maxLevels,budgetCells,explicitMinimum:controls.hMin,
      enabled:options.autoBudgetOptimization!==false&&options.fillRemainingBudget!==false&&
        (controls.hMin==null||options.redistributeFixedSpacing===true),evaluate,
      validate});
    ({base,depth,mesh:selected}=optimized.chosen);autoBudgetOptimization=optimized.diagnostics;
  }
  let resolutionCheck=selected ? inspect(base,selected.patches) : null;
  let resolutionSearch={applied:false,attempts:[]};
  const automaticWidth=controls.hMin==null&&options.autoBudgetOptimization!==false&&options.fillRemainingBudget!==false;
  if(automaticWidth&&resolutionCheck&&(resolutionCheck.geometryScore<1||resolutionCheck.boundaryScore<1)){
    const retry=improveAutomaticResolution({initial:{base,depth,mesh:selected,check:resolutionCheck},
      allBases:policy.allBases,maxLevels:controls.maxLevels,budgetCells,evaluate,validate,inspect});
    resolutionSearch={applied:retry.improved,attempts:retry.attempts,
      initialFinestDx:base.dx/2**depth,initialAllocatedCells:selected.allocatedCells,
      initialGeometryCellCount:resolutionCheck.geometry.minimumEffectiveCells,
      initialBoundaryLayerCellCount:resolutionCheck.boundaryLayer.minimumEffectiveCells};
    if(retry.improved){
      ({base,depth,mesh:selected,check:resolutionCheck}=retry.chosen);
      autoBudgetOptimization={...autoBudgetOptimization,finalAllocatedCells:selected.allocatedCells,
        finalUtilization:selected.allocatedCells/budgetCells,finalMinimumDx:base.dx/2**depth,
        targetReached:selected.allocatedCells>=Math.ceil(budgetCells*(autoBudgetOptimization.targetUtilization||.95))};
    }
  }
  let blockCompaction={enabled:false,applied:false};
  // Repartitioning is diagnostic-only until the block transport/SST path is
  // invariant to ownership changes, not merely to physical leaf coordinates.
  if(selected&&options.compactBlocks===true){
    const before=selected.allocatedCells;
    const compacted=compactSurfaceConformingHierarchy({base,selected,haloCells:halo,makePatch:createPatchFromBounds,flow:flow.vector});
    selected=compacted.selected;blockCompaction=compacted.diagnostics;
    if(blockCompaction.applied){
      if(selected.completion)selected.completion={...selected.completion,prePackingAllocatedCells:before,
        packingSavedCells:before-selected.allocatedCells,addedAllocatedCells:selected.allocatedCells-selected.completion.initialAllocatedCells,
        remainingCells:budgetCells-selected.allocatedCells,budgetUtilization:selected.allocatedCells/budgetCells};
      autoBudgetOptimization={...autoBudgetOptimization,prePackingAllocatedCells:before,
        finalAllocatedCells:selected.allocatedCells,finalUtilization:selected.allocatedCells/budgetCells,
        targetReached:selected.allocatedCells>=Math.ceil(budgetCells*(autoBudgetOptimization.targetUtilization||.95)),
        packingSavingsRetained:true};
    }
  }
  const feasible=!!selected;
  base ||= policy.bases.at(-1);
  selected ||= {patches:[],allocatedCells:base.cellCount,wakeLevel:0,wakeLength:0};
  if(!resolutionCheck||blockCompaction.applied)resolutionCheck=inspect(base,selected.patches);
  const autoResolution={geometry:resolutionCheck.geometry,boundaryLayer:resolutionCheck.boundaryLayer,
    search:resolutionSearch};
  const finestDx=base.dx/2**depth,warnings=[];
  if (!options.geometryObject) warnings.push('No triangle geometry supplied; surface refinement conservatively covers the complete object envelope, including interior storage.');
  if (!feasible) warnings.push('Requested surface resolution is NOT satisfied within the cell budget, lattice and maximum level constraints. Analysis must not start with this preview mesh.');
  if(feasible&&autoBudgetOptimization.enabled&&!autoBudgetOptimization.targetReached)warnings.push(blockCompaction.applied
    ? `Block packing recovered ${blockCompaction.savedCells} storage cells without changing any refinement level or physical cell; savings are retained rather than refining solely to consume memory.`
    : `Mesh reached ${(selected.allocatedCells/budgetCells*100).toFixed(1)}% of the allocated-cell budget; the 95% target was not reached within the compatible-grid search (${autoBudgetOptimization.stopReason}). The best valid mesh is retained.`);
  const remaining=budgetCells-selected.allocatedCells;
  if (feasible && remaining>budgetCells*.02 && controls.wakeRefinement && options.fillRemainingBudget!==false) warnings.push(
    selected.completion?.stopReason==='wake-growth-iteration-limit'
      ? `${remaining} cells remain: the bounded wake-growth iteration limit was reached; surface resolution is preserved.`
      : `${remaining} cells remain: surface resolution is preserved and no further connected wake extension fits the budget or domain limits.`);
  if(feasible)warnings.push(...automaticResolutionWarnings(autoResolution));
  const effectiveLeafCells=estimateEffectiveLeafCells(base,selected.patches);
  const statistics=buildMeshStatistics({base,patches:selected.patches,budgetCells,requestedHMin:controls.hMin,effectiveLeafCells,warnings});
  statistics.autoResolution=autoResolution;
  const plan=finalizeAutomaticCartesianPlan({version:9,refinementLayout:'surface-conforming',adaptive:selected.patches.length>0,
    method:'triangle-surface-conforming-cartesian',reason:'complete triangle-following surface bands, balanced distance transitions, then spare-budget connected wake',
    budgetCells,allocatedCells:selected.allocatedCells,effectiveLeafCells,base,patches:selected.patches,finestDx,refinementRatio:2**depth,statistics,
    quality:{...statistics,canSolve:feasible,fullSurfaceAtTarget:feasible,isotropicPerLevel:true,requestedMinimumDx:controls.hMin,
      achievedMinimumDx:finestDx,actualSurfaceMinimumDx:finestDx,maximumRefinementLevel:depth,deepestSurfaceLevel:depth,levelCount:depth+1,
      surfaceCoverageRatio:feasible?1:0,surfaceConforming:true,surfaceCoverageBasis:query.basis,geometryQuery:{...query.stats},...(options.profileSetup===true?{setupPerformance:{candidateTimings,packingCache:{...packingCache.stats}}}:{}),meshReflection:reflection,
      requiredSurfaceAllocatedCells:selected.surfaceAllocatedCells??null,flowDirection:{...flow.vector},flowDirectionNormalized:true,
      wakeConnection:'surface-band-extension',wakeConnectedToSurface:selected.wakeLevel>0,standaloneWakeBlocks:false,
      uniformWakeLevel:selected.wakeLevel,wakeLengthC:selected.wakeLength/controls.characteristicLength,
      budgetCompletion:selected.completion||{enabled:false,remainingCells:remaining},
      autoBudgetOptimization,blockCompaction,
      surfaceBudgetReallocation:{enabled:true,feasible,triangleCount:query.stats.triangleCount,surfaceCoverageBasis:query.basis,
        maxFarFieldCellSize:policy.maxFarFieldCellSize,attemptedBaseGrids:attempted,requestedDomain:domain},warnings}}, {ghostCells:halo});
  plan.automaticMeshing.budgetPolicy='complete-triangle-surface-first-then-connected-wake';
  if(!plan.topology.balance.valid){
    plan.quality.canSolve=false;
    plan.quality.warnings.push('Surface AMR balance validation failed; analysis must not start with this preview mesh.');
  }
  return plan;
}

// Nested body envelopes extend downstream; a wake never starts in a detached
// block. Build collars bottom-up, leaving h_min to the final surface branches.
function createWakeGradedMesh(options) {
  const rawSize=options.domain?.size;
  if (!rawSize || !AXES.every((a,i)=>Number.isFinite(Number(Array.isArray(rawSize)?rawSize[i]:rawSize[a])) && Number(Array.isArray(rawSize)?rawSize[i]:rawSize[a])>0)) throw new Error('A positive finite analysis domain is required.');
  const domain = normalizeDomain(options.domain?.origin && !options.domain.center
    ? {...options.domain, center:Object.fromEntries(AXES.map(a=>[a,options.domain.origin[a]+options.domain.size[a]/2]))} : options.domain);
  if (!options.domain?.size || !AXES.every(a=>Number.isFinite(domain.size[a]) && domain.size[a]>0)) throw new Error('A positive analysis domain is required.');
  const object = normalizeBounds(options.objectBounds, domain), rootBounds = boundsFromDomain(domain);
  if (!containsBounds(rootBounds, object)) throw new Error('Object surface lies outside the analysis domain.');
  if (options.hMin != null && !(Number(options.hMin)>0 && Number.isFinite(Number(options.hMin)))) throw new Error('Minimum cell width must be positive and finite.');
  if (options.maxLevels != null && (!Number.isInteger(Number(options.maxLevels)) || options.maxLevels<1 || options.maxLevels>8)) throw new Error('Maximum refinement level must be 1 through 8.');
  const budgetCells = strictMeshBudget(options.targetCells ?? 250000, options.maxCells ?? options.targetCells ?? 250000);
  const halo = clampInteger(options.haloCells ?? 2,2,6), shape = normalizeComplexity(options.complexity);
  const coverage = options.geometryObject ? collectSurfaceCoverageRegions(options.geometryObject,object,options.geometryUnitScale ?? 1) : null;
  shape.surfaceRegionsNormalized = coverage?.regions || [{id:'object-envelope',min:{x:0,y:0,z:0},max:{x:1,y:1,z:1},focus:{x:.5,y:.5,z:.5},surfaceKind:'curved-surface',weight:1,areaWeight:1,priority:1}];
  const flow = normalizeFlowDirection(options.flow ?? '+x');
  const controls = createAdaptiveMeshControls({...options,domain,objectBounds:object,characteristicLength:options.characteristicLength || maxBoundsSpan(object),wakeLengthC:options.wakeLengthC ?? 3});
  const regions = resolveSurfaceRegions(shape,object,Infinity).map(r=>({...r,meshCriteria:evaluateSurfaceRegion(r,shape,controls)}));
  const basePolicy = createSurfaceBudgetBaseCandidates({domain,budgetCells,minimumFarFieldCells:options.minimumFarFieldCells ?? 4,
    maxFarFieldCellSize:options.maxFarFieldCellSize,minimumCellSize:controls.hMin,recommendedCellSize:recommendFinestSpacing(object,shape,controls.maxLevels).dx,maxLevels:controls.maxLevels});
  const C = controls.characteristicLength, candidates = [];
  for (const base of [...basePolicy.bases].reverse()) {
    const requestedLevel = controls.hMin ? Math.log2(base.dx/controls.hMin) : null;
    if (requestedLevel != null && (Math.abs(requestedLevel-Math.round(requestedLevel))>1e-8 || requestedLevel<1 || requestedLevel>controls.maxLevels)) continue;
    const depths = requestedLevel != null ? [Math.round(requestedLevel)] : Array.from({length:controls.maxLevels},(_,i)=>controls.maxLevels-i);
    for (const depth of depths) {
      const minimumDx = base.dx/2**depth, spineDepth = Math.max(0,depth-1), boundsByLevel = new Map();
      let child = null;
      for (let level=spineDepth;level>=1;level--) {
        const dx=base.dx/2**level, parentDx=dx*2, raw={min:{},max:{}};
        const decay=0.6**(level-1);
        for (const a of AXES) {
          const lower=object.min[a]-rootBounds.min[a], upper=rootBounds.max[a]-object.max[a];
          const near=Math.max(dx*(2+controls.refinementTransition),C*.10*decay);
          raw.min[a]=object.min[a]-near-Math.max(0,-flow.vector[a])*(C*controls.wakeLengthC*decay+lower*.12*decay);
          raw.max[a]=object.max[a]+near+Math.max(0,flow.vector[a])*(C*controls.wakeLengthC*decay+upper*.12*decay);
          if (child) {raw.min[a]=Math.min(raw.min[a],child.min[a]-dx);raw.max[a]=Math.max(raw.max[a],child.max[a]+dx);}
          raw.min[a]=Math.max(rootBounds.min[a],rootBounds.min[a]+Math.floor((raw.min[a]-rootBounds.min[a])/parentDx+1e-9)*parentDx);
          raw.max[a]=Math.min(rootBounds.max[a],rootBounds.min[a]+Math.ceil((raw.max[a]-rootBounds.min[a])/parentDx-1e-9)*parentDx);
        }
        child=raw; boundsByLevel.set(level,raw);
      }
      let parent={id:'adaptive-base',level:0,dx:base.dx,domain:base.domain}, patches=[], allocated=base.cellCount;
      for (let level=1;level<=spineDepth;level++) {
        const p=createPatchFromBounds({id:`adaptive-wake-spine-L${level}`,level,parentId:parent.id,parentDomain:parent.domain,parentDx:parent.dx,
          bounds:boundsByLevel.get(level),haloCells:halo,minimumCellSize:minimumDx});
        if (!p) break;
        Object.assign(p,{focus:'graded-wake-transition',gradedWakeBlock:true,wakeBlock:true,transitionBlock:true,
          wholeObjectCoverage:true,surfaceCoverage:true,surfaceBlock:false,wakeAxis:flow.axis,wakeSign:flow.sign,
          wakeConnection:'nested-body-extension'});
        patches.push(p); allocated+=p.storageCellCount;parent=p;
      }
      if (parent.level!==spineDepth || allocated>budgetCells) continue;
      const surface=createSurfaceBranchPatches({regions,parent,maxLevels:depth,haloCells:halo,complexity:shape,flowConfig:flow,controls,
        minimumCellSize:minimumDx,budgetCells:budgetCells-allocated,fullSurfaceResolution:true});
      if (!surface.fullSurfaceAtTarget) continue;
      patches.push(...surface.patches); allocated+=surface.allocatedCells;
      if (!validateTwoToOneBalance([{id:'adaptive-base',level:0,dx:base.dx,domain:base.domain},...patches]).valid) continue;
      candidates.push({base,patches,allocated,depth,minimumDx});
      break;
    }
    // Prefer the coarsest admissible background, not a finer root consuming the wake budget.
    if (candidates.length) break;
  }
  if (!candidates.length) {
    const fallback=createBudgetedAdaptiveMesh({...options,refinementLayout:'surface-first',wakeRefinement:false,surfaceBudgetReallocation:true,minimumFarFieldCells:options.minimumFarFieldCells ?? 4});
    fallback.quality.warnings.push('A connected downstream-graded layout did not fit; surface refinement is retained without a separate wake block.');
    fallback.quality.wakeLayoutFallback=true;
    return fallback;
  }
  const selected=candidates[0];
  // Spare cells lengthen these same body envelopes and their ancestor collars;
  // they cannot create a separate fine region or extend the h_min footprint.
  let completion={enabled:false};
  if (options.fillRemainingBudget!==false) {
    const result=completeMeshBudget({base:selected.base,patches:selected.patches,budgetCells,minimumDx:selected.minimumDx,objectBounds:object,wakeFlow:flow.vector,
      resizePatch:(patch,bounds,parent)=>{
        const geometry=createPatchFromBounds({...patch,bounds,parentDomain:parent.domain,parentDx:parent.dx,alignment:'partition',minimumCellSize:selected.minimumDx});
        return geometry ? {...patch,...geometry} : null;
      }});
    selected.patches=result.patches;selected.allocated=result.allocatedCells;completion=result.stats;
  }
  const warnings=[];
  if (!coverage) warnings.push('No triangle geometry supplied; surface storage conservatively covers the object bounds.');
  if (budgetCells-selected.allocated>budgetCells*.02) warnings.push(`${budgetCells-selected.allocated} cells remain: no further balanced wake increment fits the allocated-cell budget.`);
  const effectiveLeafCells=estimateEffectiveLeafCells(selected.base,selected.patches);
  const statistics=buildMeshStatistics({base:selected.base,patches:selected.patches,budgetCells,requestedHMin:controls.hMin,effectiveLeafCells,warnings});
  const plan = finalizeAutomaticCartesianPlan({version:8,method:'wake-graded-cartesian',refinementLayout:'wake-graded',adaptive:true,
    reason:'nested body envelopes extended downstream with complete finest surface bands',budgetCells,allocatedCells:selected.allocated,effectiveLeafCells,
    estimatedGpuBytes:selected.allocated*132,base:selected.base,patches:selected.patches,finestDx:selected.minimumDx,refinementRatio:2**selected.depth,statistics,
    quality:{canSolve:true,fullSurfaceAtTarget:true,isotropicPerLevel:true,requestedMinimumDx:controls.hMin,achievedMinimumDx:selected.minimumDx,
      characteristicCells:C/selected.minimumDx,patchCount:selected.patches.length,
      wakeBlockCount:selected.patches.filter(p=>p.wakeBlock).length,surfaceBlockCount:selected.patches.filter(p=>p.surfaceBlock).length,
      actualSurfaceMinimumDx:selected.minimumDx,targetMinimumDx:selected.minimumDx,maximumRefinementLevel:selected.depth,levelCount:selected.depth+1,
      deepestSurfaceLevel:selected.depth,surfaceCoverageRatio:1,surfaceRegionsCovered:regions.length,detectedSurfaceRegionCount:regions.length,
      budgetCompletion:completion,budgetUtilization:selected.allocated/budgetCells,baseDx:selected.base.dx,flowDirection:{...flow.vector},
      flowDirectionNormalized:true,wakeLengthC:controls.wakeLengthC,wakeRefinement:true,refinementLayout:'wake-graded',
      wakeConnection:'nested-body-extension',wakeConnectedToSurface:selected.depth>1,standaloneWakeBlocks:false,
      surfaceBudgetReallocation:{enabled:true,feasible:true,maxFarFieldCellSize:basePolicy.maxFarFieldCellSize,minimumFarFieldCells:basePolicy.minimumFarFieldCells},
      criteria:{strictAllocatedCellBudget:true,minimumSpacingRestrictedToSurface:true,projectedArbitraryDirectionWake:true,gradedWake:true,connectedBodyWake:true},
      ...statistics,warnings}}, {ghostCells:halo});
  plan.automaticMeshing.budgetPolicy='complete-surface-first-nested-downstream-body-extensions';
  return plan;
}

function createSurfaceBranchPatches({
  regions,
  parent,
  maxLevels,
  haloCells,
  complexity,
  flowConfig,
  controls,
  minimumCellSize,
  budgetCells,
  fullSurfaceResolution = false,
}) {
  const firstLevel = parent.level + 1;
  const available = Math.max(0, Number(budgetCells) || 0);
  if(fullSurfaceResolution && maxLevels===parent.level)return {patches:[],allocatedCells:0,coveredRegions:regions.length,
    deepestLevel:parent.level,fullSurfaceAtTarget:true,estimatedFullSurfaceCells:0,fullSurfaceEstimateComplete:true,warnings:[]};
  if (maxLevels < firstLevel || (available <= 0 && !fullSurfaceResolution)) {
    return {
      patches: [],
      allocatedCells: 0,
      coveredRegions: 0,
      deepestLevel: parent.level,
      fullSurfaceAtTarget: false,
      estimatedFullSurfaceCells: 0,
      warnings: [`The cell budget does not leave room for level-${firstLevel} surface refinement.`],
    };
  }

  const orderedRegions = [...regions].sort((left, right) => (
    Number(right.wakeConnector === true) - Number(left.wakeConnector === true) ||
    Number(right.meshCriteria?.critical === true) - Number(left.meshCriteria?.critical === true) ||
    Number(right.meshCriteria?.importance || right.priority) - Number(left.meshCriteria?.importance || left.priority) ||
    String(left.id).localeCompare(String(right.id))
  ));

  const targetDepthForRegion = (region) => {
    if(fullSurfaceResolution)return maxLevels;
    const allowance = Math.max(0, Number(region.meshCriteria?.coarseningAllowance) || 0);
    if (region.forceFinest || region.surfaceKind === "sharp-edge" || region.surfaceKind === "corner") {
      return maxLevels;
    }
    return Math.min(maxLevels, Math.max(3, maxLevels - Math.max(1, allowance)));
  };

  const fullRegionBounds=new Map();
  if(fullSurfaceResolution)for(const region of orderedRegions){
    const levels=new Map();let child=region.bounds;
    for(let level=maxLevels;level>=firstLevel;level--){
      const dx=parent.dx/2**(level-parent.level),raw=cloneBounds(child);
      for(const axis of AXES){raw.min[axis]-=dx;raw.max[axis]+=dx;}
      child=alignBoundsToParent(raw,boundsFromDomain(parent.domain),dx*2);levels.set(level,child);
    }
    fullRegionBounds.set(region.id,levels);
  }
  const buildFullPlan = () => {
    const patches = [];
    const shared=new Map();
    let allocatedCells = 0;
    let complete = true;
    for (const region of orderedRegions) {
      let branchParent = parent;
      const targetDepth = targetDepthForRegion(region);
      for (let level = firstLevel; level <= targetDepth; level += 1) {
        const patch = createRegionRefinementPatch({
          id: `adaptive-surface-full-L${level}-${region.id}`,
          level,
          parent: branchParent,
          region,
          haloCells,
          complexity,
          flowConfig,
          coverageMode: fullSurfaceResolution ? "full-region" : level === 2 ? "surface-band" : "feature-focus",
          minimumCellSize,
          fullRegionBounds:fullRegionBounds.get(region.id)?.get(level),
        });
        if (!patch || (fullSurfaceResolution && !containsBounds(boundsFromDomain(patch.domain),region.bounds))) {
          complete = false;
          break;
        }
        const key=[level,patch.parentId,...AXES.map(a=>patch.domain.origin[a]),...AXES.map(a=>patch.grid[a])].join('|');
        const existing=fullSurfaceResolution?shared.get(key):null;
        if(existing){existing.surfaceRegionIds.push(region.id);branchParent=existing;}
        else{
          patch.surfaceRegionIds=[region.id];shared.set(key,patch);patches.push(patch);
          allocatedCells += patch.storageCellCount;branchParent = patch;
        }
      }
    }
    return { patches, allocatedCells, complete };
  };

  const fullPlan = buildFullPlan();
  if (fullPlan.complete && fullPlan.allocatedCells <= available) {
    return {
      patches: fullPlan.patches,
      allocatedCells: fullPlan.allocatedCells,
      coveredRegions: orderedRegions.length,
      deepestLevel: fullPlan.patches.reduce((maximum, patch) => Math.max(maximum, patch.level), parent.level),
      fullSurfaceAtTarget: true,
      estimatedFullSurfaceCells: fullPlan.allocatedCells,
      fullSurfaceEstimateComplete: fullPlan.complete,
      warnings: [],
    };
  }

  const patches = [];
  const branches = [];
  let allocatedCells = 0;
  const levelTwoCandidates = orderedRegions.map((region) => {
    const patch = createRegionRefinementPatch({
      id: `adaptive-surface-L${firstLevel}-${region.id}`,
      level: firstLevel,
      parent,
      region,
      haloCells,
      complexity,
      flowConfig,
        coverageMode: fullSurfaceResolution ? "full-region" : "surface-band",
      minimumCellSize,
        fullRegionBounds:fullRegionBounds.get(region.id)?.get(firstLevel),
    });
    const importance = Number(region.meshCriteria?.importance || region.priority || 1);
    return {
      region,
      patch,
      score: patch ? importance / Math.max(1, patch.storageCellCount ** 0.72) : -Infinity,
    };
  }).filter((candidate) => candidate.patch).sort((left, right) => (
    Number(right.region.meshCriteria?.critical === true) - Number(left.region.meshCriteria?.critical === true) ||
    right.score - left.score || left.region.id.localeCompare(right.region.id)
  ));

  for (const candidate of levelTwoCandidates) {
    if (allocatedCells + candidate.patch.storageCellCount > available) continue;
    if (createsTripleSharpEdgeOverlap(patches, candidate.patch)) continue;
    patches.push(candidate.patch);
    allocatedCells += candidate.patch.storageCellCount;
    const targetDepth = targetDepthForRegion(candidate.region);
    branches.push({
      region: candidate.region,
      parent: candidate.patch,
      depth: firstLevel,
      targetDepth,
    });
  }

  while (allocatedCells < available) {
    const frontier = [];
    for (const branch of branches) {
      const level = branch.depth + 1;
      if (level > branch.targetDepth) continue;
      const patch = createRegionRefinementPatch({
        id: `adaptive-surface-L${level}-${branch.region.id}`,
        level,
        parent: branch.parent,
        region: branch.region,
        haloCells,
        complexity,
        flowConfig,
        coverageMode: fullSurfaceResolution ? "full-region" : "feature-focus",
        minimumCellSize,
        fullRegionBounds:fullRegionBounds.get(branch.region.id)?.get(level),
      });
      if (!patch || allocatedCells + patch.storageCellCount > available) continue;
      if (createsTripleSharpEdgeOverlap(patches, patch)) continue;
      const importance = Number(branch.region.meshCriteria?.importance || branch.region.priority || 1);
      const levelBenefit = 1 + level * 0.32 + Number(branch.region.meshCriteria?.shapeError || 0) * 1.8;
      frontier.push({
        branch,
        patch,
        score: importance * levelBenefit / Math.max(1, patch.storageCellCount ** 0.74),
      });
    }
    if (!frontier.length) break;
    frontier.sort((left, right) => (
      Number(right.branch.region.meshCriteria?.critical === true) - Number(left.branch.region.meshCriteria?.critical === true) ||
      right.score - left.score || left.patch.id.localeCompare(right.patch.id)
    ));
    const selected = frontier[0];
    patches.push(selected.patch);
    allocatedCells += selected.patch.storageCellCount;
    selected.branch.parent = selected.patch;
    selected.branch.depth = selected.patch.level;
  }

  const warnings = [];
  if (branches.length < orderedRegions.length) {
    warnings.push(
      `Surface budget covers ${branches.length} of ${orderedRegions.length} detected regions; increase N_max or h_min.`,
    );
  }
  const unresolvedCritical = branches.filter((branch) => (
    branch.region.meshCriteria?.critical && branch.depth < branch.targetDepth
  ));
  if (unresolvedCritical.length) {
    warnings.push(
      `${unresolvedCritical.length} high-curvature or thin-feature region(s) stopped above the requested minimum spacing.`,
    );
  }
  if (fullPlan.allocatedCells > available) {
    warnings.push(
      `Full-surface target requires approximately ${Math.round(fullPlan.allocatedCells).toLocaleString()} refinement cells; flat, low-error regions were coarsened deterministically.`,
    );
  }
  return {
    patches,
    allocatedCells,
    coveredRegions: branches.length,
    deepestLevel: branches.reduce((maximum, branch) => Math.max(maximum, branch.depth), parent.level),
    fullSurfaceAtTarget: false,
    estimatedFullSurfaceCells: fullPlan.allocatedCells,
    fullSurfaceEstimateComplete: fullPlan.complete,
    warnings,
  };
}

function createRegionRefinementPatch({
  id,
  level,
  parent,
  region,
  haloCells,
  complexity,
  flowConfig,
  coverageMode = "feature-focus",
  minimumCellSize = 0,
  fullRegionBounds = null,
}) {
  const parentBounds = boundsFromDomain(parent.domain);
  const focus = region.focus || boundsCenter(region.bounds);
  const surfaceKind = region.surfaceKind || "curved-surface";
  let raw;
  if (fullRegionBounds) {
    raw=cloneBounds(fullRegionBounds);
  } else if (coverageMode === "full-region") {
    raw = cloneBounds(region.bounds);
    for (const axis of AXES) {
      const margin = axis === region.normalAxis ? parent.dx * 0.55 : parent.dx * 0.12;
      raw.min[axis] -= margin;
      raw.max[axis] += margin;
    }
  } else if (coverageMode === "surface-band" && level === 2) {
    raw = cloneBounds(region.bounds);
    for (const axis of AXES) {
      const margin = axis === region.normalAxis ? parent.dx * 0.55 : parent.dx * 0.12;
      raw.min[axis] -= margin;
      raw.max[axis] += margin;
    }
  } else if (level === 2) {
    raw = cloneBounds(region.bounds);
    for (const axis of AXES) {
      raw.min[axis] -= parent.dx * 1.05;
      raw.max[axis] += parent.dx * 1.05;
    }
  } else if (surfaceKind === "planar-face") {
    raw = cloneBounds(region.bounds);
    for (const axis of AXES) {
      if (axis === region.normalAxis) {
        const half = Math.max(parent.dx * 1.05, minimumCellSize * 0.55);
        raw.min[axis] = focus[axis] - half;
        raw.max[axis] = focus[axis] + half;
      } else {
        raw.min[axis] -= parent.dx * 0.12;
        raw.max[axis] += parent.dx * 0.12;
      }
    }
  } else if (surfaceKind === "sharp-edge") {
    const decay = 0.46 ** Math.max(1, level - 2);
    raw = { min: {}, max: {} };
    for (const axis of AXES) {
      const regionSpan = Math.max(region.bounds.max[axis] - region.bounds.min[axis], parent.dx * 2);
      if (axis === region.featureAxis) {
        raw.min[axis] = region.bounds.min[axis] - parent.dx * 0.12;
        raw.max[axis] = region.bounds.max[axis] + parent.dx * 0.12;
      } else {
        const half = Math.max(parent.dx * 1.05, regionSpan * decay * 0.5);
        raw.min[axis] = focus[axis] - half;
        raw.max[axis] = focus[axis] + half;
      }
    }
  } else {
    const decay = 0.46 ** Math.max(1, level - 2);
    raw = { min: {}, max: {} };
    for (const axis of AXES) {
      const regionSpan = Math.max(region.bounds.max[axis] - region.bounds.min[axis], parent.dx * 2);
      const half = Math.max(parent.dx * 1.05, regionSpan * decay * 0.5);
      raw.min[axis] = focus[axis] - half;
      raw.max[axis] = focus[axis] + half;
    }
  }
  // Recursive surface patches need enough room for both the surface band and
  // a one-parent-cell 2:1 transition collar. Slightly more than two parent
  // cells aligns outward to three parent cells (six child cells), so the next
  // nested block can keep a 1/2-cell collar without losing the surface.
  if(!fullRegionBounds){
  raw = ensureMinimumBoundsSpan(raw, parentBounds, parent.dx * 2.01, focus);
  raw = clampBoundsToParent(raw, parentBounds, parent.dx);
  // Every child block needs a one-parent-cell collar. Without that collar a
  // deeper surface/edge block can reach its parent's outer face and create a
  // direct L(n)-to-L(n+2) connection in the composite Poisson topology.
  if (level >= 2) {
    raw = insetBoundsFromParent(raw, parentBounds, parent.dx, focus);
  }
  }
  const patch = createPatchFromBounds({
    id,
    level,
    parentId: parent.id,
    parentDomain: parent.domain,
    parentDx: parent.dx,
    bounds: raw,
    haloCells,
    alignment: "outward",
    minimumCellSize,
  });
  if (!patch) return null;
  if (!patchStraddlesSurfaceFeature(patch, focus, region)) return null;
  return {
    ...patch,
    focus: surfaceKind === "planar-face"
      ? "coplanar-surface-band"
      : surfaceKind === "sharp-edge"
        ? "sharp-edge-block"
        : region.featureWeight > 0 ? "surface-feature-block" : "surface-occupancy-block",
    surfaceCoverage: true,
    wholeObjectCoverage: false,
    surfaceBlock: true,
    wakeBlock: false,
    regionId: region.id,
    regionPriority: region.priority,
    surfaceNormalAxis: region.normalAxis || null,
    surfaceNormalSign: region.normalSign || 0,
    wakeConnector: region.wakeConnector === true,
    surfaceCoverageMode: coverageMode,
    surfaceKind,
    featureAxis: region.featureAxis || null,
    forceFinest: region.forceFinest === true,
    meshCriteria: region.meshCriteria || null,
    featureBounds: cloneBounds(raw),
    featureGuide: {
      meanCurvature: complexity.meanCurvature,
      maxCurvature: complexity.maxCurvature,
      sharpEdgeRatio: complexity.sharpEdgeRatio,
      openEdgeRatio: complexity.openEdgeRatio,
      thinness: complexity.thinness,
      featureSizeRatio: complexity.featureSizeRatio,
      leadingEdgeRatio: complexity.leadingEdgeRatio,
      trailingEdgeRatio: complexity.trailingEdgeRatio,
    },
  };
}

function ensureMinimumBoundsSpan(bounds, parentBounds, minimumSpan, focus) {
  const result = cloneBounds(bounds);
  for (const axis of AXES) {
    const currentSpan = Math.max(0, result.max[axis] - result.min[axis]);
    const parentSpan = Math.max(0, parentBounds.max[axis] - parentBounds.min[axis]);
    const span = Math.min(parentSpan, Math.max(currentSpan, minimumSpan));
    if (span <= currentSpan + 1e-12) continue;
    const center = clampNumber(
      finite(focus?.[axis], (result.min[axis] + result.max[axis]) * 0.5),
      parentBounds.min[axis] + span * 0.5,
      parentBounds.max[axis] - span * 0.5,
    );
    result.min[axis] = center - span * 0.5;
    result.max[axis] = center + span * 0.5;
  }
  return result;
}

function patchStraddlesSurfaceFeature(patch, focus, region) {
  const bounds = boundsFromDomain(patch.domain);
  const kind = region.surfaceKind || "curved-surface";
  const localizedAxes = kind === "planar-face" && AXES.includes(region.normalAxis)
    ? [region.normalAxis]
    : kind === "sharp-edge" && AXES.includes(region.featureAxis)
      ? AXES.filter((axis) => axis !== region.featureAxis)
      : AXES;
  const clearance = patch.dx * 0.5 * (1 - 1e-6);
  return localizedAxes.every((axis) => {
    const coordinate = finite(focus?.[axis], NaN);
    return Number.isFinite(coordinate) &&
      coordinate - bounds.min[axis] >= clearance &&
      bounds.max[axis] - coordinate >= clearance;
  });
}

function createPredictedSeparationPatches({base,patches,objectBounds,flowConfig,controls,haloCells,targetLevel,budgetCells}){
  const empty={patches:[],allocatedCells:0};
  if(targetLevel<1||budgetCells<=0||controls.nearBodyRangeC<=0)return empty;
  const station=createProjectedWakeStations({objectBounds,domain:base.domain,flowDirection:flowConfig.vector,
    characteristicLength:controls.characteristicLength,wakeLengthC:Math.min(.5,controls.nearBodyRangeC),stationCount:1})[0];
  if(!station)return empty;
  const targetDx=base.dx/2**targetLevel;
  if(patches.some(p=>p.dx<=targetDx&&containsBounds(boundsFromDomain(p.domain),station.bounds)))return empty;
  const desired=new Map(),root=boundsFromDomain(base.domain);let child=station.bounds;
  for(let level=targetLevel;level>=1;level--){
    const dx=base.dx/2**level,raw=cloneBounds(child);
    for(const axis of AXES){raw.min[axis]-=dx;raw.max[axis]+=dx;}
    child=alignBoundsToParent(raw,root,dx*2);desired.set(level,child);
  }
  let parent={id:'adaptive-base',domain:base.domain,dx:base.dx},allocatedCells=0;
  const result=[];
  for(let level=1;level<=targetLevel;level++){
    const patch=createPatchFromBounds({id:`adaptive-separation-L${level}`,level,parentId:parent.id,parentDomain:parent.domain,
      parentDx:parent.dx,bounds:desired.get(level),haloCells,minimumCellSize:targetDx});
    if(!patch||allocatedCells+patch.storageCellCount>budgetCells)return empty;
    Object.assign(patch,{focus:level===targetLevel?'predicted-separation-proximity':'separation-transition',
      surfaceCoverage:false,surfaceBlock:false,separationBlock:level===targetLevel,transitionBlock:level!==targetLevel,
      separationDirection:{...flowConfig.vector},predictedSeparation:true});
    allocatedCells+=patch.storageCellCount;result.push(patch);parent=patch;
  }
  if(!validateTwoToOneBalance([{id:'adaptive-base',level:0,dx:base.dx,domain:base.domain},...patches,...result]).valid)return empty;
  return {patches:result,allocatedCells};
}

function createUniformSpareWakePatches({
  base,
  surfaceEnvelope,
  objectBounds,
  flowConfig,
  characteristicLength,
  wakeLengthC,
  haloCells,
  deepestSurfaceLevel,
  wakeLevelOffset = 2,
  minimumCellSize,
  budgetCells,
}) {
  const available = Math.max(0, Number(budgetCells) || 0);
  const empty = (warnings = []) => ({
    patches: [], allocatedCells: 0, coverageLength: 0, connectorLevel: 0,
    connectedToSurface: false, warnings, uniformLevel: 0,
  });
  if (available <= 0 || Number(deepestSurfaceLevel) < 3) return empty();

  const stations = createProjectedWakeStations({
    objectBounds,
    wakeStartBounds: boundsFromDomain(surfaceEnvelope.domain),
    domain: base.domain,
    flowDirection: flowConfig.vector,
    characteristicLength,
    wakeLengthC,
    stationCount: 1,
  });
  const station = stations[0];
  if (!station) return empty();

  const preferredOffset = clampInteger(wakeLevelOffset, 2, 3);
  const offsets = [...new Set([preferredOffset, 3])];
  const surfaceEnvelopeBounds = boundsFromDomain(surfaceEnvelope.domain);
  for (const offset of offsets) {
    const targetLevel = Math.max(0, Number(deepestSurfaceLevel) - offset);
    if (targetLevel < 1) continue;
    const patches = [];
    let parent = {
      id: "adaptive-base",
      level: 0,
      dx: base.dx,
      domain: base.domain,
    };
    let allocatedCells = 0;
    let valid = true;
    for (let level = 1; level <= targetLevel; level += 1) {
      const remainingLevels = targetLevel - level;
      const raw = cloneBounds(station.bounds);
      const transitionPad = level === targetLevel
        ? 0
        : parent.dx * (0.75 + remainingLevels * 0.5);
      for (const axis of AXES) {
        raw.min[axis] -= transitionPad;
        raw.max[axis] += transitionPad;
      }
      if (level === targetLevel && targetLevel >= 3) {
        const axis = flowConfig.axis;
        // Leave at least one complete parent cell for the transition. The
        // outward alignment step may otherwise snap the leaf back onto the
        // surface-envelope face and create an apparent level jump.
        const connectorLength = parent.dx * 1.05;
        if (flowConfig.sign > 0) {
          raw.min[axis] = Math.max(
            raw.min[axis],
            surfaceEnvelopeBounds.max[axis] + connectorLength,
          );
        } else {
          raw.max[axis] = Math.min(
            raw.max[axis],
            surfaceEnvelopeBounds.min[axis] - connectorLength,
          );
        }
      }
      const bounds = clampBoundsToParent(raw, boundsFromDomain(parent.domain), parent.dx);
      const patch = createPatchFromBounds({
        id: level === targetLevel
          ? `adaptive-uniform-wake-L${level}`
          : `adaptive-wake-transition-L${level}`,
        level,
        parentId: parent.id,
        parentDomain: parent.domain,
        parentDx: parent.dx,
        bounds,
        haloCells,
        minimumCellSize,
      });
      if (!patch || allocatedCells + patch.storageCellCount > available) {
        valid = false;
        break;
      }
      const uniformLeaf = level === targetLevel;
      patch.focus = uniformLeaf ? "uniform-spare-budget-wake" : "wake-transition";
      patch.surfaceCoverage = false;
      patch.wholeObjectCoverage = false;
      patch.surfaceBlock = false;
      patch.transitionBlock = !uniformLeaf;
      patch.wakeTransitionBlock = !uniformLeaf;
      patch.wakeBlock = uniformLeaf;
      patch.uniformWakeBlock = uniformLeaf;
      patch.wakeAxis = flowConfig.axis;
      patch.wakeSign = flowConfig.sign;
      patch.wakeDirection = { ...flowConfig.vector };
      patch.wakeLength = uniformLeaf ? station.length : 0;
      patch.wakeCells = uniformLeaf ? station.length / patch.dx : 0;
      patch.wakeCrossPad = Math.max(station.wideningStart, station.wideningEnd);
      patch.wakeStartC = station.startC;
      patch.wakeEndC = station.endC;
      patch.wakeCenterline = station.centerline;
      patch.wakeProjection = "uniform-spare-budget-oriented-prism-aabb";
      patch.wakeLevelOffset = offset;
      patches.push(patch);
      allocatedCells += patch.storageCellCount;
      parent = patch;
    }
    if (!valid || !patches.length) continue;
    return {
      patches,
      allocatedCells,
      coverageLength: station.endC * characteristicLength,
      connectorLevel: targetLevel,
      connectedToSurface: true,
      warnings: [],
      uniformLevel: targetLevel,
    };
  }
  return empty();
}

function createNearBodyPatches({
  base,
  surfaceEnvelope,
  objectBounds,
  characteristicLength,
  nearBodyRangeC,
  haloCells,
  exclusionPatches = [],
  budgetCells,
}) {
  const available = Math.max(0, Number(budgetCells) || 0);
  const envelopeBounds = boundsFromDomain(surfaceEnvelope.domain);
  const regions = createNearBodyShellRegions({
    objectBounds: envelopeBounds,
    domain: base.domain,
    characteristicLength,
    rangeC: nearBodyRangeC,
  });
  const patches = [];
  let allocatedCells = 0;
  let coveredByHigherPriority = 0;
  for (const region of regions) {
    if (exclusionPatches.some((patch) => boundsOverlap(region.bounds, boundsFromDomain(patch.domain)))) {
      coveredByHigherPriority += 1;
      continue;
    }
    const patch = createPatchFromBounds({
      id: `adaptive-near-body-L1-${region.id}`,
      level: 1,
      parentId: "adaptive-base",
      parentDomain: base.domain,
      parentDx: base.dx,
      bounds: region.bounds,
      haloCells,
    });
    if (!patch || allocatedCells + patch.storageCellCount > available) continue;
    patch.focus = "distance-graded-near-body";
    patch.surfaceCoverage = false;
    patch.wholeObjectCoverage = false;
    patch.surfaceBlock = false;
    patch.wakeBlock = false;
    patch.nearBodyBlock = true;
    patch.nearBodyRangeC = nearBodyRangeC;
    patch.distanceFromSurface = region.distance;
    patches.push(patch);
    allocatedCells += patch.storageCellCount;
  }
  const coveredRegions = patches.length + coveredByHigherPriority;
  const coverageRatio = regions.length ? coveredRegions / regions.length : 1;
  return {
    patches,
    allocatedCells,
    coverageRatio,
    warnings: coverageRatio < 1
      ? [`Near-body refinement covers ${coveredRegions} of ${regions.length} shell regions within the remaining budget.`]
      : [],
  };
}

function createPatchFromBounds({
  id,
  level,
  parentId,
  parentDomain,
  parentDx,
  bounds,
  haloCells,
  alignment = "outward",
  minimumCellSize = 0,
}) {
  const parentBounds = boundsFromDomain(parentDomain);
  const aligned = alignment === "partition"
    ? alignBoundsToParentPartition(bounds, parentBounds, parentDx)
    : alignBoundsToParent(bounds, parentBounds, parentDx);
  if (!boundsHaveVolume(aligned) || !containsBounds(parentBounds, aligned)) return null;
  const dx = parentDx * 0.5;
  if (minimumCellSize > 0 && dx < minimumCellSize * (1 - 1e-9)) return null;
  const grid = {};
  for (const axis of AXES) {
    grid[axis] = Math.max(2, Math.round((aligned.max[axis] - aligned.min[axis]) / dx));
  }
  const storageGrid = {
    x: grid.x + haloCells * 2,
    y: grid.y + haloCells * 2,
    z: grid.z + haloCells * 2,
  };
  return {
    id,
    level,
    parentId,
    ratioToParent: 2,
    parentDx,
    dx,
    grid,
    storageGrid,
    haloCells,
    coreCellCount: cellCount(grid),
    storageCellCount: cellCount(storageGrid),
    domain: domainFromBounds(aligned, dx),
    storageDomain: storageDomainForPatch(aligned, storageGrid, dx, haloCells),
    wakeAxis: null,
    wakeSign: 0,
    wakeLength: 0,
    wakeCells: 0,
    wakeCrossPad: 0,
  };
}

function resolveSurfaceRegions(complexity, objectBounds,limit=48) {
  const normalized = complexity.surfaceRegionsNormalized.length
    ? complexity.surfaceRegionsNormalized
    : defaultSurfaceRegionsNormalized(complexity);
  const featureRegions = complexity.featureRegionsNormalized;
  const selected = [...normalized]
    .sort((left, right) => (
      Number(right.forceFinest === true) - Number(left.forceFinest === true)
      || (Number(right.priority) || 0) - (Number(left.priority) || 0)
      || String(left.id || "").localeCompare(String(right.id || ""))
    ))
    .slice(0, limit);
  return selected.map((region, index) => {
    const bounds = denormalizeFeatureBounds(region, objectBounds);
    const focus = normalizedPointToBounds(region.focus || boundsCenter(region), objectBounds);
    const surfaceKind = region.surfaceKind || "curved-surface";
    const overlappingFeatureWeight = surfaceKind === "planar-face"
      ? 0
      : Math.max(0, ...featureRegions.map((feature) => (
        normalizedBoundsOverlap(region, feature) ? Number(feature.priority) || 1 : 0
      )));
    const featureWeight = Math.max(Number(region.featureWeight) || 0, overlappingFeatureWeight);
    return {
      id: String(region.id || index).replace(/[^a-zA-Z0-9_-]/g, "-").slice(0, 40),
      bounds,
      focus,
      normalizedFocus: { ...(region.focus || boundsCenter(region)) },
      normalAxis: AXES.includes(region.normalAxis) ? region.normalAxis : null,
      normalSign: Number(region.normalSign) < 0 ? -1 : Number(region.normalSign) > 0 ? 1 : 0,
      surfaceKind,
      featureAxis: AXES.includes(region.featureAxis) ? region.featureAxis : null,
      forceFinest: region.forceFinest === true,
      weight: Math.max(0, Number(region.weight) || 0),
      featureWeight,
      areaWeight: Math.max(0, Number(region.areaWeight ?? region.weight) || 0),
      meanCurvature: clampNumber(finite(region.meanCurvature, 0), 0, 1),
      maxCurvature: clampNumber(finite(region.maxCurvature, 0), 0, 1),
      normalVariation: clampNumber(finite(region.normalVariation, 0), 0, 1),
      thinFeatureRisk: clampNumber(finite(region.thinFeatureRisk, 0), 0, 1),
      gapRisk: clampNumber(finite(region.gapRisk, 0), 0, 1),
      smallFeatureRisk: clampNumber(finite(region.smallFeatureRisk, 0), 0, 1),
      triangleCount: Math.max(0, Math.floor(finite(region.triangleCount, 0))),
      priority: 1 + Math.max(0, Number(region.priority) || 0) + featureWeight * 1.5,
    };
  }).sort((left, right) => right.priority - left.priority || left.id.localeCompare(right.id));
}

function tagDownstreamSurfaceRegion(regions, flowConfig) {
  if (!regions.length) return [];
  const direction = flowConfig.vector || normalizeFlowDirection(flowConfig).vector;
  const maximumProjection = Math.max(
    1e-12,
    0.5 * (Math.abs(direction.x) + Math.abs(direction.y) + Math.abs(direction.z)),
  );
  let connector = regions[0];
  let connectorScore = -Infinity;
  for (const region of regions) {
    const projection = AXES.reduce((sum, axis) => (
      sum + (clampNumber(finite(region.normalizedFocus?.[axis], 0.5), 0, 1) - 0.5) * direction[axis]
    ), 0);
    const downstream = clampNumber(0.5 + projection / (2 * maximumProjection), 0, 1);
    const normalAlignment = region.normalAxis
      ? Math.max(0, Number(region.normalSign) * direction[region.normalAxis]) * 0.65
      : 0;
    const score = downstream * 2 + normalAlignment + Math.min(2, Number(region.priority) || 0) * 0.08;
    if (score > connectorScore) {
      connector = region;
      connectorScore = score;
    }
  }
  return regions.map((region) => ({
    ...region,
    wakeConnector: region === connector,
    priority: region.priority + (region === connector ? 2.5 : 0),
  }));
}

function selectSpatiallyDiverseRegions(regions, maximumCount) {
  const limit = Math.max(1, Math.floor(Number(maximumCount) || 1));
  if (regions.length <= limit) return [...regions];
  const remaining = [...regions];
  const selected = [remaining.shift()];
  while (selected.length < limit && remaining.length) {
    let bestIndex = 0;
    let bestScore = -Infinity;
    for (let index = 0; index < remaining.length; index += 1) {
      const candidate = remaining[index];
      const minimumDistance = selected.reduce((minimum, chosen) => {
        const distance = Math.hypot(...AXES.map((axis) => (
          Number(candidate.normalizedFocus?.[axis] ?? 0.5) - Number(chosen.normalizedFocus?.[axis] ?? 0.5)
        )));
        return Math.min(minimum, distance);
      }, Infinity);
      const score = minimumDistance * (1 + Math.min(4, candidate.priority) * 0.18);
      if (score > bestScore) {
        bestScore = score;
        bestIndex = index;
      }
    }
    selected.push(remaining.splice(bestIndex, 1)[0]);
  }
  return selected;
}

function deduplicateSurfaceRegions(regions) {
  const selected = [];
  for (const region of regions) {
    const duplicate = selected.some((existing) => {
      if ((region.surfaceKind || "curved-surface") !== (existing.surfaceKind || "curved-surface")) return false;
      const overlap = boundsIntersectionVolume(region.bounds, existing.bounds);
      const smaller = Math.min(boundsVolume(region.bounds), boundsVolume(existing.bounds));
      return smaller > 0 && overlap / smaller >= 0.78;
    });
    if (!duplicate) selected.push(region);
  }
  return selected;
}

function estimatePatchOverlapPenalty(patches) {
  let penalty = 0;
  const grouped = new Map();
  for (const patch of patches) {
    const key = Number(patch.level) || 0;
    const list = grouped.get(key) || [];
    list.push(patch);
    grouped.set(key, list);
  }
  for (const list of grouped.values()) {
    for (let left = 0; left < list.length; left += 1) {
      for (let right = left + 1; right < list.length; right += 1) {
        const overlap = boundsIntersectionVolume(
          boundsFromDomain(list[left].domain),
          boundsFromDomain(list[right].domain),
        );
        if (!(overlap > 0)) continue;
        const cellVolume = Math.max(list[left].dx ** 3, list[right].dx ** 3, 1e-30);
        penalty += Math.min(80, overlap / cellVolume * 0.035);
      }
    }
  }
  return penalty;
}

function createsTripleSharpEdgeOverlap(patches, candidate) {
  if (candidate?.surfaceKind !== "sharp-edge") return false;
  const candidateBounds = boundsFromDomain(candidate.domain);
  const overlapping = patches.filter((patch) => (
    patch.level === candidate.level &&
    patch.surfaceKind === "sharp-edge" &&
    boundsIntersectionVolume(boundsFromDomain(patch.domain), candidateBounds) > 0
  ));
  if (overlapping.length < 2) return false;
  const tolerance = Math.max(candidate.dx ** 3 * 0.25, 1e-30);
  for (let left = 0; left < overlapping.length; left += 1) {
    const leftBounds = boundsFromDomain(overlapping[left].domain);
    for (let right = left + 1; right < overlapping.length; right += 1) {
      const rightBounds = boundsFromDomain(overlapping[right].domain);
      let volume = 1;
      for (const axis of AXES) {
        const span = Math.min(
          candidateBounds.max[axis],
          leftBounds.max[axis],
          rightBounds.max[axis],
        ) - Math.max(
          candidateBounds.min[axis],
          leftBounds.min[axis],
          rightBounds.min[axis],
        );
        if (!(span > 0)) {
          volume = 0;
          break;
        }
        volume *= span;
      }
      if (volume > tolerance) return true;
    }
  }
  return false;
}

function boundsIntersectionVolume(left, right) {
  if (!left?.min || !left?.max || !right?.min || !right?.max) return 0;
  return AXES.reduce((volume, axis) => (
    volume * Math.max(0, Math.min(left.max[axis], right.max[axis]) - Math.max(left.min[axis], right.min[axis]))
  ), 1);
}

function boundsVolume(bounds) {
  if (!bounds?.min || !bounds?.max) return 0;
  return AXES.reduce((volume, axis) => (
    volume * Math.max(0, Number(bounds.max[axis]) - Number(bounds.min[axis]))
  ), 1);
}

function defaultSurfaceRegionsNormalized(complexity) {
  const thickness = complexity.className === "high" ? 0.10 : complexity.className === "medium" ? 0.12 : 0.14;
  const middle = { min: thickness, max: 1 - thickness };
  return [
    surfaceFaceRegion("x-min", "x", -1, { x: [0, thickness], y: [0, 1], z: [0, 1] }),
    surfaceFaceRegion("x-max", "x", 1, { x: [1 - thickness, 1], y: [0, 1], z: [0, 1] }),
    surfaceFaceRegion("y-min", "y", -1, { x: [middle.min, middle.max], y: [0, thickness], z: [0, 1] }),
    surfaceFaceRegion("y-max", "y", 1, { x: [middle.min, middle.max], y: [1 - thickness, 1], z: [0, 1] }),
    surfaceFaceRegion("z-min", "z", -1, { x: [middle.min, middle.max], y: [middle.min, middle.max], z: [0, thickness] }),
    surfaceFaceRegion("z-max", "z", 1, { x: [middle.min, middle.max], y: [middle.min, middle.max], z: [1 - thickness, 1] }),
  ];
}

function surfaceFaceRegion(id, normalAxis, normalSign, ranges) {
  const min = {};
  const max = {};
  const focus = {};
  for (const axis of AXES) {
    min[axis] = ranges[axis][0];
    max[axis] = ranges[axis][1];
    focus[axis] = (min[axis] + max[axis]) * 0.5;
  }
  focus[normalAxis] = normalSign > 0 ? 1 : 0;
  return {
    id: `fallback-${id}`,
    min,
    max,
    focus,
    normalAxis,
    normalSign,
    weight: 1,
    priority: 0.25,
  };
}

function normalizeRegionList(value) {
  if (!Array.isArray(value)) return [];
  return value.map((entry, index) => {
    const bounds = normalizeFeatureBounds(entry);
    if (!bounds) return null;
    const focus = {};
    for (const axis of AXES) {
      focus[axis] = clampNumber(
        finite(entry?.focus?.[axis], (bounds.min[axis] + bounds.max[axis]) * 0.5),
        bounds.min[axis],
        bounds.max[axis],
      );
    }
    return {
      id: String(entry?.id || index),
      min: bounds.min,
      max: bounds.max,
      focus,
      normalAxis: AXES.includes(entry?.normalAxis) ? entry.normalAxis : null,
      normalSign: Number(entry?.normalSign) < 0 ? -1 : Number(entry?.normalSign) > 0 ? 1 : 0,
      surfaceKind: ["planar-face", "curved-surface", "sharp-edge", "corner"].includes(entry?.surfaceKind)
        ? entry.surfaceKind
        : "curved-surface",
      featureAxis: AXES.includes(entry?.featureAxis) ? entry.featureAxis : null,
      forceFinest: entry?.forceFinest === true,
      weight: clampNumber(finite(entry?.weight, 0), 0, 1),
      featureWeight: clampNumber(finite(entry?.featureWeight, 0), 0, 1),
      areaWeight: clampNumber(finite(entry?.areaWeight ?? entry?.weight, 0), 0, 1),
      meanCurvature: clampNumber(finite(entry?.meanCurvature ?? entry?.curvature, 0), 0, 1),
      maxCurvature: clampNumber(finite(entry?.maxCurvature, 0), 0, 1),
      normalVariation: clampNumber(finite(entry?.normalVariation, 0), 0, 1),
      thinFeatureRisk: clampNumber(finite(entry?.thinFeatureRisk, 0), 0, 1),
      gapRisk: clampNumber(finite(entry?.gapRisk, 0), 0, 1),
      smallFeatureRisk: clampNumber(finite(entry?.smallFeatureRisk, 0), 0, 1),
      triangleCount: Math.max(0, Math.floor(finite(entry?.triangleCount, 0))),
      priority: clampNumber(finite(entry?.priority, 0), 0, 4),
    };
  }).filter(Boolean);
}

function normalizedPointToBounds(point, objectBounds) {
  const result = {};
  for (const axis of AXES) {
    const span = Math.max(0, objectBounds.max[axis] - objectBounds.min[axis]);
    result[axis] = objectBounds.min[axis] + clampNumber(finite(point?.[axis], 0.5), 0, 1) * span;
  }
  return result;
}

function normalizedBoundsOverlap(a, b) {
  return AXES.every((axis) => a.min[axis] < b.max[axis] && a.max[axis] > b.min[axis]);
}

function boundsOverlap(a, b, tolerance = 1e-12) {
  return AXES.every((axis) => (
    a.min[axis] < b.max[axis] - tolerance && a.max[axis] > b.min[axis] + tolerance
  ));
}

function clampBoundsToParent(bounds, parentBounds, minimumSpan) {
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    const parentSpan = parentBounds.max[axis] - parentBounds.min[axis];
    const requestedSpan = Math.max(Number(minimumSpan) || 0, bounds.max[axis] - bounds.min[axis]);
    const span = Math.min(parentSpan, requestedSpan);
    const center = clampNumber(
      (bounds.min[axis] + bounds.max[axis]) * 0.5,
      parentBounds.min[axis] + span * 0.5,
      parentBounds.max[axis] - span * 0.5,
    );
    result.min[axis] = center - span * 0.5;
    result.max[axis] = center + span * 0.5;
  }
  return result;
}

function insetBoundsFromParent(bounds, parentBounds, parentDx, focus) {
  const result = cloneBounds(bounds);
  // One parent cell is enough to create a valid child block (two child
  // cells), and one parent cell on either side provides the 2:1 transition.
  // The previous two-cell minimum skipped the inset for thin surface bands.
  const minimumSpan = parentDx * 0.99;
  const margin = parentDx * (1 + 1e-6);
  for (const axis of AXES) {
    const availableMinimum = parentBounds.min[axis] + margin;
    const availableMaximum = parentBounds.max[axis] - margin;
    if (availableMaximum - availableMinimum < minimumSpan) continue;
    let minimum = Math.max(result.min[axis], availableMinimum);
    let maximum = Math.min(result.max[axis], availableMaximum);
    if (maximum - minimum < minimumSpan) {
      const center = clampNumber(
        finite(focus?.[axis], (minimum + maximum) * 0.5),
        availableMinimum + minimumSpan * 0.5,
        availableMaximum - minimumSpan * 0.5,
      );
      minimum = center - minimumSpan * 0.5;
      maximum = center + minimumSpan * 0.5;
    }
    result.min[axis] = minimum;
    result.max[axis] = maximum;
  }
  return result;
}

function boundsCenter(bounds) {
  return Object.fromEntries(AXES.map((axis) => [axis, (bounds.min[axis] + bounds.max[axis]) * 0.5]));
}

function cloneBounds(bounds) {
  return { min: { ...bounds.min }, max: { ...bounds.max } };
}

function boundsHaveVolume(bounds) {
  return AXES.every((axis) => Number(bounds.max[axis]) > Number(bounds.min[axis]) + 1e-12);
}

function estimateEffectiveLeafCells(base, patches) {
  let cells = base.cellCount;
  const sources = new Map([["adaptive-base", { dx: base.dx }]]);
  const ordered = [...patches].sort((left, right) => left.level - right.level || left.id.localeCompare(right.id));
  for (const patch of ordered) {
    const parentDx = Number(sources.get(patch.parentId)?.dx) || patch.dx * 2;
    const replaced = Math.max(1, Math.round(
      patch.domain.size.x * patch.domain.size.y * patch.domain.size.z /
      Math.max(parentDx ** 3, 1e-30),
    ));
    cells += patch.coreCellCount - replaced;
    sources.set(patch.id, { dx: patch.dx });
  }
  return Math.max(base.cellCount, cells);
}

function createMinimumSpacingAwareBaseGrid({
  domain,
  objectSize,
  budgetCells,
  minimumCellSize,
  workgroup,
}) {
  const requestedMinimum = Number(minimumCellSize);
  let targetCells = budgetCells;
  let base = null;
  for (let attempt = 0; attempt < 48; attempt += 1) {
    base = createPhysicalCartesianGrid({
      domain,
      objectSize,
      targetCells,
      maxCells: budgetCells,
      workgroup,
    });
    if (!(requestedMinimum > 0) || base.dx >= requestedMinimum - 1e-12 || targetCells <= 8192) break;
    targetCells = Math.max(8192, Math.floor(targetCells * 0.86));
  }
  const warnings = [];
  if (requestedMinimum > 0 && base.dx < requestedMinimum - 1e-12) {
    warnings.push(
      `The minimum grid dimensions required by the GPU workgroup produce dx=${base.dx.toExponential(3)} m, below the requested h_min=${requestedMinimum.toExponential(3)} m.`,
    );
  }
  return { base, warnings };
}

function buildMeshStatistics({
  base,
  patches,
  budgetCells,
  requestedHMin,
  effectiveLeafCells = null,
  warnings = [],
}) {
  const levelMap = new Map([[0, {
    level: 0,
    patchCount: 1,
    coreCells: base.cellCount,
    allocatedCells: base.cellCount,
    dx: base.dx,
  }]]);
  let surfaceCells = 0;
  let surfaceCoreCells = 0;
  let wakeCells = 0;
  let wakeCoreCells = 0;
  let nearBodyCells = 0;
  let transitionCells = 0;
  let haloCells = 0;
  let minimumDx = base.dx;
  for (const patch of patches) {
    const level = Math.max(1, Number(patch.level) || 1);
    const current = levelMap.get(level) || {
      level,
      patchCount: 0,
      coreCells: 0,
      allocatedCells: 0,
      dx: patch.dx,
    };
    current.patchCount += 1;
    current.coreCells += patch.coreCellCount;
    current.allocatedCells += patch.storageCellCount;
    current.dx = Math.min(current.dx, patch.dx);
    levelMap.set(level, current);
    haloCells += Math.max(0, patch.storageCellCount - patch.coreCellCount);
    minimumDx = Math.min(minimumDx, patch.dx);
    if (patch.surfaceBlock) {
      surfaceCells += patch.storageCellCount;
      surfaceCoreCells += patch.coreCellCount;
    }
    if (patch.wakeBlock) {
      wakeCells += patch.storageCellCount;
      wakeCoreCells += patch.coreCellCount;
    }
    if (patch.nearBodyBlock) nearBodyCells += patch.storageCellCount;
    if (patch.transitionBlock) transitionCells += patch.storageCellCount;
  }
  const levelCellCounts = [...levelMap.values()].sort((left, right) => left.level - right.level);
  const allocatedCells = base.cellCount + patches.reduce((sum, patch) => sum + patch.storageCellCount, 0);
  return {
    totalActiveCells: Math.max(1, Math.round(Number(effectiveLeafCells) || (
      base.cellCount + patches.reduce((sum, patch) => sum + patch.coreCellCount, 0)
    ))),
    gpuAllocatedCells: allocatedCells,
    totalAllocatedCells: allocatedCells,
    maximumCells: budgetCells,
    budgetUtilization: allocatedCells / Math.max(1, budgetCells),
    requestedMinimumDx: requestedHMin,
    actualMinimumDx: minimumDx,
    actualMaximumDx: base.dx,
    levelCount: levelCellCounts.length,
    levelCellCounts,
    surfaceCells,
    surfaceCoreCells,
    wakeCells,
    wakeCoreCells,
    nearBodyCells,
    transitionCells,
    balancingOverhead: patches
      .filter((patch) => patch.transitionBlock)
      .reduce((sum, patch) => sum + patch.coreCellCount, 0),
    haloCells,
    coreCells: base.cellCount + patches.reduce((sum, patch) => sum + patch.coreCellCount, 0),
    warnings: [...warnings],
  };
}

function normalizeDomain(domain) {
  const size = vector(domain?.size, 1);
  const center = vector(domain?.center, 0);
  for (const axis of AXES) {
    if (!(size[axis] > 0)) throw new Error(`Adaptive mesh domain ${axis} size must be positive.`);
  }
  return { size, center, unit: "m" };
}

function normalizeBounds(bounds, domain) {
  const domainBounds = boundsFromDomain(domain);
  if (!bounds?.min || !bounds?.max) return domainBounds;
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    result.min[axis] = clampNumber(finite(bounds.min[axis], domainBounds.min[axis]), domainBounds.min[axis], domainBounds.max[axis]);
    result.max[axis] = clampNumber(finite(bounds.max[axis], domainBounds.max[axis]), result.min[axis], domainBounds.max[axis]);
  }
  return result;
}

function normalizeComplexity(value) {
  const className = ["low", "medium", "high"].includes(value?.className)
    ? value.className
    : finite(value?.score, 0) >= 0.66 ? "high" : finite(value?.score, 0) >= 0.36 ? "medium" : "low";
  return {
    className,
    score: clampNumber(finite(value?.score, 0), 0, 1),
    thinness: clampNumber(finite(value?.thinness, 1), 0, 1),
    minEdgeLength: Math.max(0, finite(value?.minEdgeLength, 0)),
    p10EdgeLength: Math.max(0, finite(value?.p10EdgeLength, 0)),
    medianEdgeLength: Math.max(0, finite(value?.medianEdgeLength, 0)),
    featureSizeRatio: clampNumber(finite(value?.featureSizeRatio, 1), 0, 1),
    sharpEdgeRatio: clampNumber(finite(value?.sharpEdgeRatio, 0), 0, 1),
    openEdgeRatio: clampNumber(finite(value?.openEdgeRatio, 0), 0, 1),
    meanCurvature: clampNumber(finite(value?.meanCurvature ?? value?.curvatureScore, 0), 0, 1),
    maxCurvature: clampNumber(finite(value?.maxCurvature ?? value?.curvatureMaxScore, 0), 0, 1),
    leadingEdgeRatio: clampNumber(finite(value?.leadingEdgeRatio, 0), 0, 1),
    trailingEdgeRatio: clampNumber(finite(value?.trailingEdgeRatio, 0), 0, 1),
    featureBoundsNormalized: normalizeFeatureBounds(value?.featureBoundsNormalized),
    surfaceRegionsNormalized: normalizeRegionList(value?.surfaceRegionsNormalized),
    featureRegionsNormalized: normalizeRegionList(
      Array.isArray(value?.featureRegionsNormalized) && value.featureRegionsNormalized.length
        ? value.featureRegionsNormalized
        : value?.featureBoundsNormalized
          ? [{ id: "aggregate-feature", ...value.featureBoundsNormalized, priority: 1 }]
          : [],
    ),
  };
}

function recommendFinestSpacing(objectBounds, complexity, maximumLevel) {
  const spans = AXES
    .map((axis) => Math.max(0, objectBounds.max[axis] - objectBounds.min[axis]))
    .filter((span) => span > 1e-12)
    .sort((left, right) => left - right);
  const minimumSpan = spans[0] || 1;
  const maximumSpan = spans.at(-1) || minimumSpan;
  const minimumObjectCells = complexity.className === "high" ? 28 : complexity.className === "medium" ? 24 : 20;
  const shapeSpacing = minimumSpan / minimumObjectCells;
  const measuredFeature = complexity.p10EdgeLength > 0
    ? complexity.p10EdgeLength * 0.5
    : complexity.featureSizeRatio > 0 && complexity.featureSizeRatio < 0.5
      ? maximumSpan * complexity.featureSizeRatio * 0.65
      : shapeSpacing;
  const practicalFloor = maximumSpan / Math.max(64, 2 ** (maximumLevel + 3));
  return {
    dx: clampNumber(Math.min(shapeSpacing, measuredFeature), practicalFloor, minimumSpan / 8),
    minimumObjectCells,
    minimumSpan,
    maximumSpan,
  };
}

function normalizeFeatureBounds(value) {
  if (!value?.min || !value?.max) return null;
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    const minimum = clampNumber(finite(value.min[axis], 0), 0, 1);
    const maximum = clampNumber(finite(value.max[axis], 1), minimum, 1);
    result.min[axis] = minimum;
    result.max[axis] = maximum;
  }
  return result;
}

function denormalizeFeatureBounds(value, objectBounds) {
  if (!value) return null;
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    const span = Math.max(0, objectBounds.max[axis] - objectBounds.min[axis]);
    result.min[axis] = objectBounds.min[axis] + value.min[axis] * span;
    result.max[axis] = objectBounds.min[axis] + value.max[axis] * span;
  }
  return result;
}

function shrinkBoundsAroundCenter(bounds, factor) {
  const scale = clampNumber(factor, 0.04, 1);
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    const center = (bounds.min[axis] + bounds.max[axis]) * 0.5;
    const half = Math.max(0, bounds.max[axis] - bounds.min[axis]) * 0.5 * scale;
    result.min[axis] = center - half;
    result.max[axis] = center + half;
  }
  return result;
}

function createLeadingSurfaceBounds(objectBounds, flowConfig, level) {
  const depth = Math.max(0, level - 2);
  const axialFraction = Math.max(0.035, 0.15 * (0.5 ** depth));
  const crossFraction = Math.max(0.07, 0.32 * (0.5 ** depth));
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    const minimum = objectBounds.min[axis];
    const maximum = objectBounds.max[axis];
    const span = Math.max(0, maximum - minimum);
    if (axis === flowConfig.axis) {
      if (flowConfig.sign > 0) {
        result.min[axis] = minimum;
        result.max[axis] = minimum + span * axialFraction;
      } else {
        result.min[axis] = maximum - span * axialFraction;
        result.max[axis] = maximum;
      }
      continue;
    }
    const center = (minimum + maximum) * 0.5;
    const half = span * crossFraction * 0.5;
    result.min[axis] = center - half;
    result.max[axis] = center + half;
  }
  return result;
}

function storageDomainForPatch(bounds, storageGrid, dx, haloCells) {
  return {
    origin: {
      x: bounds.min.x - haloCells * dx,
      y: bounds.min.y - haloCells * dx,
      z: bounds.min.z - haloCells * dx,
    },
    size: {
      x: storageGrid.x * dx,
      y: storageGrid.y * dx,
      z: storageGrid.z * dx,
    },
    center: {
      x: (bounds.min.x + bounds.max.x) * 0.5,
      y: (bounds.min.y + bounds.max.y) * 0.5,
      z: (bounds.min.z + bounds.max.z) * 0.5,
    },
    cellSize: dx,
    unit: "m",
  };
}

function pointInsideDomain(point, domain) {
  if (!point || !domain) return false;
  const bounds = boundsFromDomain(domain);
  return AXES.every((axis) => point[axis] >= bounds.min[axis] && point[axis] <= bounds.max[axis]);
}

function alignBoundsToParent(bounds, parentBounds, parentDx) {
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    const origin = parentBounds.min[axis];
    result.min[axis] = origin + Math.floor((bounds.min[axis] - origin) / parentDx) * parentDx;
    result.max[axis] = origin + Math.ceil((bounds.max[axis] - origin) / parentDx) * parentDx;
    result.min[axis] = clampNumber(result.min[axis], parentBounds.min[axis], parentBounds.max[axis]);
    result.max[axis] = clampNumber(result.max[axis], result.min[axis] + parentDx, parentBounds.max[axis]);
  }
  return result;
}

function alignBoundsToParentPartition(bounds, parentBounds, parentDx) {
  const result = { min: {}, max: {} };
  for (const axis of AXES) {
    const origin = parentBounds.min[axis];
    const cellCount = Math.max(1, Math.round((parentBounds.max[axis] - origin) / parentDx));
    let minimumIndex = Math.round((bounds.min[axis] - origin) / parentDx);
    let maximumIndex = Math.round((bounds.max[axis] - origin) / parentDx);
    minimumIndex = clampInteger(minimumIndex, 0, Math.max(0, cellCount - 1));
    maximumIndex = clampInteger(maximumIndex, minimumIndex + 1, cellCount);
    // Reuse exact parent endpoints: repeated additions at decimal spacings
    // can otherwise put a boundary child a few ulps outside its parent.
    result.min[axis] = minimumIndex === 0 ? parentBounds.min[axis] : origin + minimumIndex * parentDx;
    result.max[axis] = maximumIndex === cellCount ? parentBounds.max[axis] : origin + maximumIndex * parentDx;
  }
  return result;
}

function boundsFromDomain(domain) {
  const origin = domain.origin || {
    x: domain.center.x - domain.size.x * 0.5,
    y: domain.center.y - domain.size.y * 0.5,
    z: domain.center.z - domain.size.z * 0.5,
  };
  return {
    min: { ...origin },
    max: {
      x: origin.x + domain.size.x,
      y: origin.y + domain.size.y,
      z: origin.z + domain.size.z,
    },
  };
}

function domainFromBounds(bounds, dx) {
  const size = {
    x: bounds.max.x - bounds.min.x,
    y: bounds.max.y - bounds.min.y,
    z: bounds.max.z - bounds.min.z,
  };
  return {
    origin: { ...bounds.min },
    center: {
      x: bounds.min.x + size.x * 0.5,
      y: bounds.min.y + size.y * 0.5,
      z: bounds.min.z + size.z * 0.5,
    },
    size,
    cellSize: dx,
    unit: "m",
  };
}

function parseFlow(flow) {
  return normalizeFlowDirection(flow);
}

function containsBounds(outer, inner) {
  return AXES.every((axis) => outer.min[axis] <= inner.min[axis] && outer.max[axis] >= inner.max[axis]);
}

function maxBoundsSpan(bounds) {
  return Math.max(...AXES.map((axis) => Math.max(0, bounds.max[axis] - bounds.min[axis])), 1e-12);
}

function vector(value, fallback) {
  return {
    x: finite(value?.x ?? value?.[0], fallback),
    y: finite(value?.y ?? value?.[1], fallback),
    z: finite(value?.z ?? value?.[2], fallback),
  };
}

function cellCount(grid) {
  return grid.x * grid.y * grid.z;
}

function domainVolume(domain) {
  return Math.max(0, Number(domain?.size?.x) || 0) *
    Math.max(0, Number(domain?.size?.y) || 0) *
    Math.max(0, Number(domain?.size?.z) || 0);
}

function finite(value, fallback) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function clampNumber(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function clampInteger(value, min, max) {
  return Math.max(min, Math.min(max, Math.floor(Number(value) || min)));
}
