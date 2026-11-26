const AXES = Object.freeze(["x", "y", "z"]);

export function finalizeAutomaticCartesianPlan(plan, {
  blockCells = 16,
  ghostCells = 3,
} = {}) {
  if (!plan?.base?.grid || !plan.base?.domain) return plan;
  const blockEdge = clampInteger(blockCells, 8, 32);
  const halo = clampInteger(ghostCells, 2, 6);
  const levels = [
    makeLevel("adaptive-base", 0, null, plan.base.grid, plan.base.domain, plan.base.dx, "far-field"),
    ...(plan.patches || []).map((patch) => makeLevel(
      patch.id,
      Number(patch.level) || 1,
      patch.parentId || "adaptive-base",
      patch.grid,
      patch.domain,
      patch.dx,
      patch.focus || "automatic-detail",
    )),
  ];
  const blocks = levels.flatMap((level) => tileLevel(level, blockEdge, halo));
  blocks.sort((left, right) => (
    left.level - right.level || left.morton.localeCompare(right.morton)
  ));
  const balance = validateTwoToOneBalance(levels);
  const refinementLevelCount = 1 + levels.reduce((maximum, level) => Math.max(maximum, Number(level.level) || 0), 0);
  const topology = {
    version: 2,
    method: "multi-block-structured-octree-cartesian",
    blockCells: blockEdge,
    ghostCells: halo,
    ordering: "morton-z",
    levelCount: refinementLevelCount,
    patchCount: Math.max(0, levels.length - 1),
    blockCount: blocks.length,
    levels,
    blocks,
    balance,
    distributable: balance.valid,
  };
  const massConservationPersistentBytesPerCell = 4;
  const transportedTurbulencePersistentBytesPerCell = 32;
  const persistentBytesPerAllocatedCell = 96 + transportedTurbulencePersistentBytesPerCell + massConservationPersistentBytesPerCell;
  const estimatedPersistentBytes = Math.max(0, Number(plan.allocatedCells) || 0) * persistentBytesPerAllocatedCell;
  const effectiveLeafCells = Math.max(
    0,
    Number(plan.effectiveLeafCells) || Number(plan.allocatedCells) || 0,
  );
  // Include retained velocity, nonorthogonal gradient geometry/workspaces,
  // and split subfaces. Nine directed faces per leaf is a conservative 2:1
  // graph estimate; runtime diagnostics report the exact allocated bytes.
  const compositeProjectionDirectedFacesPerLeaf = 9;
  const compositeProjectionPersistentBytesPerCell = plan.adaptive
    ? 128 + 36 * compositeProjectionDirectedFacesPerLeaf + 4
    : 0;
  const compositeProjectionMappingBytesPerAllocatedCell = plan.adaptive ? 8 : 0;
  const estimatedCompositeProjectionBytes =
    effectiveLeafCells * compositeProjectionPersistentBytesPerCell +
    Math.max(0, Number(plan.allocatedCells) || 0) * compositeProjectionMappingBytesPerAllocatedCell;
  const estimatedTotalPersistentBytes = estimatedPersistentBytes + estimatedCompositeProjectionBytes;
  return {
    ...plan,
    effectiveLeafCells,
    estimatedGpuBytes: Math.max(
      Math.max(0, Number(plan.estimatedGpuBytes) || 0),
      estimatedTotalPersistentBytes,
    ),
    method: plan.adaptive
      ? "automatic-budgeted-multiblock-cartesian-amr"
      : plan.method,
    topology,
    memoryModel: {
      persistentBytesPerAllocatedCell,
      estimatedPersistentBytes,
      estimatedCompositeProjectionBytes,
      estimatedTotalPersistentBytes,
      wallModelPersistentBytesPerCell: 0,
      restrictionPersistentBytesPerCell: 0,
      compositeProjectionPersistentBytesPerCell,
      compositeProjectionDirectedFacesPerLeaf,
      compositeProjectionMappingBytesPerAllocatedCell,
      compositeProjectionPeakTransientBytesPerCell: 0,
      massConservationPersistentBytesPerCell,
      transportedTurbulencePersistentBytesPerCell,
      transientPolicy: "reuse-gpu-workspaces-and-transfer-array-views",
      accounting: "local-fields-use-allocated-cells; composite-fields-use-effective-leaf-cells; local-to-leaf-maps-use-allocated-cells",
    },
    automaticMeshing: {
      enabled: true,
      geometryCriteria: ["sdf-distance", "curvature", "sharp-edges", "thin-features"],
      flowCriteria: [],
      budgetPolicy: "surface-minimum-first-distance-grading-then-optional-uniform-spare-wake",
      balancePolicy: "2:1-parent-child-and-touching-neighbors",
      embeddedBoundary: "sdf-sharp-interface-with-cut-cell-metrics",
      repartitionPolicy: "morton-contiguous-weighted-blocks",
    },
  };
}

export function validateTwoToOneBalance(levels) {
  const byId = new Map(levels.map((level) => [level.id, level]));
  const issues = [];
  let checkedNeighborPairs = 0;
  let maximumNeighborLevelJump = 0;
  for (const level of levels) {
    if (level.level === 0) continue;
    const parent = byId.get(level.parentId);
    if (!parent) {
      issues.push(`${level.id}: missing parent ${level.parentId}`);
      continue;
    }
    const ratio = parent.dx / level.dx;
    if (level.level !== parent.level + 1 || Math.abs(ratio - 2) > 1e-6) {
      issues.push(`${level.id}: refinement ratio ${ratio.toFixed(6)} is not 2:1`);
    }
    if (!domainContains(parent.domain, level.domain, parent.dx * 0.25)) {
      issues.push(`${level.id}: child domain is outside parent domain`);
    }
  }
  for (let leftIndex = 0; leftIndex < levels.length; leftIndex += 1) {
    const left = levels[leftIndex];
    for (let rightIndex = leftIndex + 1; rightIndex < levels.length; rightIndex += 1) {
      const right = levels[rightIndex];
      if (isAncestor(left.id, right.id, byId) || isAncestor(right.id, left.id, byId)) continue;
      const tolerance = Math.min(left.dx, right.dx) * 0.25;
      if (!domainsShareFace(left.domain, right.domain, tolerance)) continue;
      const jump = Math.abs(Number(left.level) - Number(right.level));
      if (jump > 1 && refinedContactCovered(left.level < right.level ? left : right,
        left.level < right.level ? right : left, levels)) continue;
      checkedNeighborPairs += 1;
      maximumNeighborLevelJump = Math.max(maximumNeighborLevelJump, jump);
      if (jump > 1) {
        issues.push(`${left.id} and ${right.id}: touching-neighbor level jump ${jump} exceeds 1`);
      }
    }
  }
  return {
    valid: issues.length === 0,
    maximumNeighborLevelJump,
    checkedNeighborPairs,
    issues,
  };
}

// A block face is not necessarily a leaf face. Reject a coarse/fine jump only
// where the coarse side is still active, proving full coverage by child faces.
function refinedContactCovered(coarse, fine, levels) {
  const c=domainBounds(coarse.domain),f=domainBounds(fine.domain),epsilon=Math.min(coarse.dx,fine.dx)*1e-7;
  for(const normal of AXES){
    const plus=Math.abs(c.max[normal]-f.min[normal])<=epsilon;
    const minus=Math.abs(c.min[normal]-f.max[normal])<=epsilon;
    if(!plus&&!minus)continue;
    const [u,v]=AXES.filter(a=>a!==normal),loU=Math.max(c.min[u],f.min[u]),hiU=Math.min(c.max[u],f.max[u]);
    const loV=Math.max(c.min[v],f.min[v]),hiV=Math.min(c.max[v],f.max[v]);
    if(hiU-loU<=epsilon||hiV-loV<=epsilon)continue;
    const sample=(plus?c.max[normal]:c.min[normal])+(plus?-1:1)*Math.min(coarse.dx,fine.dx)*1e-4;
    const rectangles=[];
    for(const child of levels){
      if(child.level!==coarse.level+1)continue;
      const b=domainBounds(child.domain);
      if(sample<b.min[normal]||sample>b.max[normal])continue;
      const r=[Math.max(loU,b.min[u]),Math.min(hiU,b.max[u]),Math.max(loV,b.min[v]),Math.min(hiV,b.max[v])];
      if(r[1]-r[0]>epsilon&&r[3]-r[2]>epsilon)rectangles.push(r);
    }
    const cuts=[...new Set([loU,hiU,...rectangles.flatMap(r=>r.slice(0,2))])].sort((a,b)=>a-b);
    let covered=true;
    for(let i=1;i<cuts.length;i++){
      if(cuts[i]-cuts[i-1]<=epsilon)continue;
      const x=(cuts[i]+cuts[i-1])/2,intervals=rectangles.filter(r=>r[0]<=x&&r[1]>=x).sort((a,b)=>a[2]-b[2]);
      let end=loV;
      for(const r of intervals){if(r[2]>end+epsilon)break;end=Math.max(end,r[3]);}
      if(end<hiV-epsilon){covered=false;break;}
    }
    return covered;
  }
  return false;
}

function isAncestor(candidateId, levelId, byId) {
  let current = byId.get(levelId);
  const visited = new Set();
  while (current?.parentId && !visited.has(current.parentId)) {
    if (current.parentId === candidateId) return true;
    visited.add(current.parentId);
    current = byId.get(current.parentId);
  }
  return false;
}

function domainsShareFace(left, right, tolerance) {
  const leftBounds = domainBounds(left);
  const rightBounds = domainBounds(right);
  for (const normalAxis of AXES) {
    const faceDistance = Math.min(
      Math.abs(leftBounds.max[normalAxis] - rightBounds.min[normalAxis]),
      Math.abs(rightBounds.max[normalAxis] - leftBounds.min[normalAxis]),
    );
    if (faceDistance > tolerance) continue;
    const tangentialAxes = AXES.filter((axis) => axis !== normalAxis);
    if (tangentialAxes.every((axis) => (
      Math.min(leftBounds.max[axis], rightBounds.max[axis]) -
      Math.max(leftBounds.min[axis], rightBounds.min[axis]) > tolerance
    ))) return true;
  }
  return false;
}

function domainBounds(domain) {
  const origin = domain.origin || {
    x: domain.center.x - domain.size.x * 0.5,
    y: domain.center.y - domain.size.y * 0.5,
    z: domain.center.z - domain.size.z * 0.5,
  };
  return {
    min: origin,
    max: {
      x: origin.x + domain.size.x,
      y: origin.y + domain.size.y,
      z: origin.z + domain.size.z,
    },
  };
}

function makeLevel(id, level, parentId, grid, domain, dx, focus) {
  return {
    id,
    level,
    parentId,
    ratioToParent: level === 0 ? 1 : 2,
    grid: { ...grid },
    domain: cloneDomain(domain),
    dx: Number(dx || domain.cellSize),
    focus,
  };
}

function tileLevel(level, edge, ghostCells) {
  const blocks = [];
  const counts = {
    x: Math.ceil(level.grid.x / edge),
    y: Math.ceil(level.grid.y / edge),
    z: Math.ceil(level.grid.z / edge),
  };
  for (let bz = 0; bz < counts.z; bz += 1) {
    for (let by = 0; by < counts.y; by += 1) {
      for (let bx = 0; bx < counts.x; bx += 1) {
        const min = { x: bx * edge, y: by * edge, z: bz * edge };
        const max = {
          x: Math.min(level.grid.x, min.x + edge),
          y: Math.min(level.grid.y, min.y + edge),
          z: Math.min(level.grid.z, min.z + edge),
        };
        const grid = {
          x: max.x - min.x,
          y: max.y - min.y,
          z: max.z - min.z,
        };
        const origin = {};
        const size = {};
        for (const axis of AXES) {
          origin[axis] = level.domain.origin[axis] + min[axis] * level.dx;
          size[axis] = grid[axis] * level.dx;
        }
        const morton = mortonCode(bx, by, bz);
        blocks.push({
          id: `${level.id}-B${morton}`,
          level: level.level,
          parentLevelId: level.parentId,
          focus: level.focus,
          morton,
          blockIndex: { x: bx, y: by, z: bz },
          cellRange: { min, max },
          grid,
          coreCellCount: grid.x * grid.y * grid.z,
          ghostCells,
          dx: level.dx,
          domain: {
            origin,
            size,
            center: {
              x: origin.x + size.x * 0.5,
              y: origin.y + size.y * 0.5,
              z: origin.z + size.z * 0.5,
            },
            cellSize: level.dx,
            unit: level.domain.unit || "m",
          },
          workWeight: Number((grid.x * grid.y * grid.z * (1 + level.level * 0.35)).toFixed(3)),
        });
      }
    }
  }
  return blocks;
}

function mortonCode(x, y, z) {
  let value = 0n;
  const bx = BigInt(x);
  const by = BigInt(y);
  const bz = BigInt(z);
  for (let bit = 0n; bit < 21n; bit += 1n) {
    value |= ((bx >> bit) & 1n) << (3n * bit);
    value |= ((by >> bit) & 1n) << (3n * bit + 1n);
    value |= ((bz >> bit) & 1n) << (3n * bit + 2n);
  }
  return value.toString(16).padStart(16, "0");
}

function domainContains(outer, inner, tolerance) {
  return AXES.every((axis) => (
    inner.origin[axis] >= outer.origin[axis] - tolerance &&
    inner.origin[axis] + inner.size[axis] <= outer.origin[axis] + outer.size[axis] + tolerance
  ));
}

function cloneDomain(domain) {
  const origin = domain.origin || {
    x: domain.center.x - domain.size.x * 0.5,
    y: domain.center.y - domain.size.y * 0.5,
    z: domain.center.z - domain.size.z * 0.5,
  };
  return {
    origin: { ...origin },
    center: { ...domain.center },
    size: { ...domain.size },
    cellSize: Number(domain.cellSize),
    unit: domain.unit || "m",
  };
}

function clampInteger(value, minimum, maximum) {
  return Math.max(minimum, Math.min(maximum, Math.floor(Number(value) || minimum)));
}
