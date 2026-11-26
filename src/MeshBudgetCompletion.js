import { validateTwoToOneBalance } from "./AutomaticCartesianMesher.js";

const axes = ["x", "y", "z"];
const boundsOf = domain => ({ min: { ...domain.origin }, max: Object.fromEntries(axes.map(a => [a, domain.origin[a] + domain.size[a]])) });
const volume = bounds => axes.reduce((v, a) => v * Math.max(0, bounds.max[a] - bounds.min[a]), 1);
const overlap = (a, b) => axes.reduce((v, axis) => v * Math.max(0, Math.min(a.max[axis], b.max[axis]) - Math.max(a.min[axis], b.min[axis])), 1);
const count = (base, patches) => base.cellCount + patches.reduce((s, p) => s + p.storageCellCount, 0);

// Spend spare allocation on existing, coarser transition regions. Never change
// the minimum-spacing footprint, create padding-only cells, or resize wake leaves.
export function completeMeshBudget({ base, patches, budgetCells, minimumDx, objectBounds, resizePatch, wakeFlow = null }) {
  const initialAllocatedCells = count(base, patches);
  const root = { id: "adaptive-base", level: 0, domain: base.domain, dx: base.dx };
  const rootBounds = boundsOf(root.domain);
  let current = patches, allocatedCells = initialAllocatedCells, iterations = 0, minimumRejectedCost = Infinity;
  const expanded = new Set();
  const extent = Math.max(...axes.map(a => objectBounds.max[a] - objectBounds.min[a]), base.dx);

  const propose = (patch, directions, layers) => {
    const byId = new Map([[root.id, root], ...current.map(p => [p.id, p])]);
    const updates = new Map();
    const grow = (original, requested) => {
      if (original.level === 0) return axes.every(a => requested.min[a] >= original.domain.origin[a] - original.dx * 1e-9 && requested.max[a] <= original.domain.origin[a] + original.domain.size[a] + original.dx * 1e-9);
      const before = updates.get(original.id) || original;
      const desired = boundsOf(before.domain);
      for (const a of axes) { desired.min[a] = Math.min(desired.min[a], requested.min[a]); desired.max[a] = Math.max(desired.max[a], requested.max[a]); }
      const parent = updates.get(before.parentId) || byId.get(before.parentId);
      if (!parent || parent.dx !== before.dx * 2) return false;
      const needed = { min: {}, max: {} };
      // A full parent-cell collar keeps new faces away from a two-level jump.
      for (const a of axes) {
        const origin = base.domain.origin[a], unit = parent.dx;
        // A child's collar can land on a half parent cell. Rounding inward
        // removes that collar and creates an ancestor-to-grandchild jump.
        desired.min[a] = origin + (wakeFlow ? Math.floor((desired.min[a] - origin) / unit + 1e-8) : Math.round((desired.min[a] - origin) / unit)) * unit;
        desired.max[a] = origin + (wakeFlow ? Math.ceil((desired.max[a] - origin) / unit - 1e-8) : Math.round((desired.max[a] - origin) / unit)) * unit;
        needed.min[a] = Math.max(rootBounds.min[a], desired.min[a] - (parent.level ? unit : 0));
        needed.max[a] = Math.min(rootBounds.max[a], desired.max[a] + (parent.level ? unit : 0));
      }
      const parentBounds = boundsOf(parent.domain);
      const requiresParent = axes.some(a => needed.min[a] < parentBounds.min[a] - parent.dx * 1e-9 || needed.max[a] > parentBounds.max[a] + parent.dx * 1e-9);
      if (requiresParent && !grow(parent, needed)) return false;
      const resolvedParent = updates.get(before.parentId) || parent;
      const rebuilt = resizePatch(before, desired, resolvedParent);
      if (!rebuilt || rebuilt.dx !== original.dx) return false;
      updates.set(before.id, rebuilt);
      return true;
    };
    const requested = boundsOf(patch.domain);
    for (const [axis, sign] of directions) requested[sign < 0 ? "min" : "max"][axis] += sign * patch.dx * 2 * layers;
    if (!grow(patch, requested)) return null;
    const next = current.map(p => updates.get(p.id) || p);
    let cost = 0, fluidGain = 0, distanceWeight = 0;
    for (const [id, p] of updates) {
      const old = byId.get(id), a = boundsOf(old.domain), b = boundsOf(p.domain);
      const extraVolume = volume(b) - volume(a);
      const fluidVolume = extraVolume - Math.max(0, overlap(b, objectBounds) - overlap(a, objectBounds));
      if (!(extraVolume > p.dx ** 3 * 0.5) || fluidVolume <= p.dx ** 3 * 0.5) return null;
      // Do not spend the budget by growing duplicate same-level solver storage.
      for (const other of next) {
        if (other.id === id || other.level !== p.level) continue;
        const originalOther = byId.get(other.id);
        if (overlap(b, boundsOf(other.domain)) > overlap(a, boundsOf(originalOther.domain)) + p.dx ** 3 * 0.01) return null;
      }
      cost += p.storageCellCount - old.storageCellCount;
      const gain = fluidVolume / p.dx ** 3 * 0.875;
      fluidGain += gain;
      let distance = 0;
      for (const axis of axes) {
        const d = Math.max(0, objectBounds.min[axis] - b.min[axis], b.max[axis] - objectBounds.max[axis]);
        distance += d * d;
      }
      distanceWeight += gain / (1 + Math.sqrt(distance) / extent);
    }
    if (!(cost > 0) || fluidGain < cost * 0.2) return null;
    if (cost > budgetCells - allocatedCells) { minimumRejectedCost = Math.min(minimumRejectedCost, cost); return null; }
    const downstream = wakeFlow ? directions.reduce((s, [axis, sign]) => s + sign * wakeFlow[axis], 0) / directions.length : 0;
    return { patches: next, cost, score: distanceWeight / cost * (wakeFlow ? 1 + 12 * Math.max(0, downstream) : 1), directions: directions.length, updates };
  };

  const directionSets = [axes.flatMap(a => [[a, -1], [a, 1]]), ...axes.map(a => [[a, -1], [a, 1]]), ...axes.flatMap(a => [[[a, -1]], [[a, 1]]])];
  while (iterations < 512 && allocatedCells < budgetCells) {
    const candidates = [], lateralCandidates = [];
    minimumRejectedCost = Infinity;
    for (const p of current) {
      if (p.dx <= minimumDx * (1 + 1e-9) || p.uniformWakeBlock || (wakeFlow ? !p.gradedWakeBlock : p.wakeBlock)) continue;
      for (const directions of directionSets) {
        if (wakeFlow && directions.some(([axis,sign])=>sign*wakeFlow[axis]<-1e-9 ||
          (Math.abs(wakeFlow[axis])<=1e-9 && (p.surfaceBlock || p.wholeObjectCoverage) && p.wakeConnection!=='nested-body-extension'))) continue;
        const candidate = propose(p, directions, 1);
        if (candidate) {
          // Once lengthening no longer fits, widen the same connected envelope,
          // not a separate wake island. Legacy layouts keep their old policy.
          const lateral = wakeFlow && p.wakeConnection==='nested-body-extension' && directions.every(([axis])=>Math.abs(wakeFlow[axis])<=1e-9);
          (lateral ? lateralCandidates : candidates).push(candidate);
        }
      }
    }
    candidates.sort((a, b) => b.score - a.score || b.directions - a.directions || b.cost - a.cost);
    lateralCandidates.sort((a, b) => b.score - a.score || b.directions - a.directions || b.cost - a.cost);
    let chosen = null;
    for (const candidate of [...candidates,...lateralCandidates]) {
      if (validateTwoToOneBalance([root, ...candidate.patches]).valid) { chosen = candidate; break; }
    }
    if (!chosen) break;
    current = chosen.patches; allocatedCells += chosen.cost; iterations++;
    for (const id of chosen.updates.keys()) expanded.add(id);
  }
  const remainingCells = budgetCells - allocatedCells;
  return { patches: current, allocatedCells, stats: {
    enabled: true, initialAllocatedCells, targetCells: budgetCells, addedAllocatedCells: allocatedCells - initialAllocatedCells,
    remainingCells, budgetUtilization: allocatedCells / budgetCells, iterations, expandedPatchCount: expanded.size,
    minimumRejectedCost: Number.isFinite(minimumRejectedCost) ? minimumRejectedCost : null,
    stopReason: !remainingCells ? "budget-filled" : iterations === 512 ? "iteration-limit" : "no-admissible-coarser-transition-increment",
    minimumSpacingFootprintPreserved: true, uniformWakePreserved: true,
  } };
}
