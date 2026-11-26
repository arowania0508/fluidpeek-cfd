import { geometryTriangleBvh } from './GeometryTriangleBvh.js';
import { isUsableWallLayerSample, sampleSurfaceResolutionFeatures } from './SurfaceResolutionFeatures.js';

const axes = ['x', 'y', 'z'];
const key = p => `${p[0]},${p[1]},${p[2]}`;
const compare = (a, b) => a[2] - b[2] || a[1] - b[1] || a[0] - b[0];
const put = (map, p) => map.set(key(p), p);
const copyMarks = marks => marks.map(m => new Map(m));

// All triangles are retained: curvature/display sampling must not leave holes
// in the required finest surface band, including thin and disconnected parts.
export function createSurfaceIntersectionQuery(object, bounds, unitScale = 1) {
  if (!(unitScale > 0 && Number.isFinite(unitScale))) throw new Error('Invalid AMR geometry unit scale');
  const triangles = [];
  object?.updateWorldMatrix?.(true, true); object?.updateMatrixWorld?.(true);
  object?.traverse(node => {
    const p = node.geometry?.getAttribute?.('position') || node.geometry?.attributes?.position;
    if (!node.isMesh || !p) return;
    const index = node.geometry.index, count = index?.count ?? p.count, m = node.matrixWorld?.elements;
    if (count % 3) throw new Error('Surface AMR requires complete triangles');
    for (let i = 0; i < count; i += 3) {
      const vertices = [0, 1, 2].map(k => {
        const id = index ? index.getX(i + k) : i + k, q = [p.getX(id), p.getY(id), p.getZ(id)];
        return (m ? axes.map((_, a) => m[a] * q[0] + m[4 + a] * q[1] + m[8 + a] * q[2] + m[12 + a]) : q).map(v => v * unitScale);
      });
      if (!vertices.flat().every(Number.isFinite)) throw new Error('Non-finite AMR surface triangle');
      const min = {}, max = {};
      for (let a = 0; a < 3; a++) {
        min[axes[a]] = Math.min(...vertices.map(p => p[a])); max[axes[a]] = Math.max(...vertices.map(p => p[a]));
        const tolerance = Math.max(bounds.max[axes[a]] - bounds.min[axes[a]], 1e-12) * 1e-7;
        if (min[axes[a]] < bounds.min[axes[a]] - tolerance || max[axes[a]] > bounds.max[axes[a]] + tolerance)
          throw new Error('Surface geometry does not match the supplied object bounds');
      }
      triangles.push({a:Object.fromEntries(axes.map((a, j) => [a, vertices[0][j]])),
        b:Object.fromEntries(axes.map((a, j) => [a, vertices[1][j]])),
        c:Object.fromEntries(axes.map((a, j) => [a, vertices[2][j]])), min, max});
    }
  });
  if (object && !triangles.length) throw new Error('No valid triangles for surface AMR');
  const tree = triangles.length ? geometryTriangleBvh(triangles) : null;
  const stats = {triangleCount:triangles.length, bvhNodes:tree?.nodes.length || 0, queries:0, triangleTests:0};
  return {stats, basis:tree ? 'all-triangle-box-intersections' : 'conservative-object-envelope',
    resolutionFeatures: () => tree ? sampleSurfaceResolutionFeatures(triangles, tree, bounds) : {sampledTriangles:0, features:[]},
    acceptsWallLayerSample: sample => isUsableWallLayerSample(tree, bounds, sample),
    isMirrored(axis, plane, tolerance) {
      if (!tree) return false;
      const index = axes.indexOf(axis);
      const points = t => [t.a, t.b, t.c].map(p => axes.map(a => p[a]));
      return triangles.every(t => {
        const reflected = points(t);
        for (const p of reflected) p[index] = plane + (plane - p[index]);
        const min = axes.map((_, a) => Math.min(...reflected.map(p => p[a])) - tolerance);
        const max = axes.map((_, a) => Math.max(...reflected.map(p => p[a])) + tolerance);
        return tree.some(min, max, candidate => {
          const other = points(candidate);
          // Match the triangle, not just the bounding box or occupied voxels.
          let used = 0;
          for (const p of reflected) {
            const i = other.findIndex((q, i) => !(used & (1 << i)) &&
              p.every((v, a) => Math.abs(v - q[a]) <= tolerance));
            if (i < 0) return false;
            used |= 1 << i;
          }
          return true;
        });
      });
    },
    intersects(min, max) {
      stats.queries++;
      if (!tree) return axes.every((a, j) => min[j] <= bounds.max[a] && max[j] >= bounds.min[a]);
      return tree.some(min, max, t => {
        stats.triangleTests++;
        return triangleIntersectsBox(t, min, max);
      });
    }};
}

// Separating-axis test: box axes, triangle normal, and nine edge/box cross axes.
// Coordinates are relative to the box center to avoid world-coordinate loss.
export function triangleIntersectsBox(t, min, max) {
  const cx=(min[0]+max[0])/2,cy=(min[1]+max[1])/2,cz=(min[2]+max[2])/2;
  const hx=(max[0]-min[0])/2,hy=(max[1]-min[1])/2,hz=(max[2]-min[2])/2;
  const ax=t.a.x-cx,ay=t.a.y-cy,az=t.a.z-cz,bx=t.b.x-cx,by=t.b.y-cy,bz=t.b.z-cz,cxv=t.c.x-cx,cyv=t.c.y-cy,czv=t.c.z-cz;
  const e0x=bx-ax,e0y=by-ay,e0z=bz-az,e1x=cxv-bx,e1y=cyv-by,e1z=czv-bz,e2x=ax-cxv,e2y=ay-cyv,e2z=az-czv;
  const extent=Math.max(hx,hy,hz);
  const test=(x,y,z)=>{
    const radius=0+Math.abs(x)*hx+Math.abs(y)*hy+Math.abs(z)*hz;
    const a=0+x*ax+y*ay+z*az,b=0+x*bx+y*by+z*bz,c=0+x*cxv+y*cyv+z*czv;
    const tolerance=1e-10*extent*Math.hypot(x,y,z);
    return !(Math.min(a,b,c)>radius+tolerance||Math.max(a,b,c)<-radius-tolerance);
  };
  return test(1,0,0)&&test(0,1,0)&&test(0,0,1)&&
    test(e0y*e1z-e0z*e1y,e0z*e1x-e0x*e1z,e0x*e1y-e0y*e1x)&&
    test(0,e0z,-e0y)&&test(-e0z,0,e0x)&&test(e0y,-e0x,0)&&
    test(0,e1z,-e1y)&&test(-e1z,0,e1x)&&test(e1y,-e1x,0)&&
    test(0,e2z,-e2y)&&test(-e2z,0,e2x)&&test(e2y,-e2x,0);
}

function dimensions(base, level) { return axes.map(a => base.grid[a] * 2 ** level); }
function inside(p, size) { return p.every((v, a) => v >= 0 && v < size[a]); }

export function resolveMeshReflection({domain, objectBounds, flow, groundFace, query, symmetryAxis}) {
  if (symmetryAxis === false) return null;
  const groundAxis = groundFace?.slice(-1).toLowerCase();
  // Y is the default vertical axis when no ground plane supplies an up axis.
  const up = groundAxis || 'y';
  const candidates = symmetryAxis && symmetryAxis !== 'auto' ? [symmetryAxis] : axes.filter(a => a !== up);
  for (const axis of candidates) {
    if (!axes.includes(axis) || axis === groundAxis || flow[axis] !== 0) continue;
    const min = objectBounds.min[axis], max = objectBounds.max[axis];
    const plane = min + (max - min) / 2;
    const scale = Math.max(...axes.map(a => objectBounds.max[a] - objectBounds.min[a]));
    const tolerance = Math.max(scale * 1e-8, Number.EPSILON * Math.abs(plane) * 8);
    if (!(tolerance > 0) || Math.abs(domain.center[axis] - plane) > tolerance) continue;
    // Explicit opt-in is a declaration that the CAD surface is symmetric,
    // useful when opposite faces have different triangulations.
    if (symmetryAxis === axis || query.isMirrored(axis, plane, tolerance)) return {axis, plane};
  }
  return null;
}

function reflectedCell(p, size, axis) {
  const q = [...p];
  q[axis] = size[axis] - 1 - p[axis];
  return q;
}

function completeReflection(cells, size, axis) {
  if (axis < 0) return;
  for (const p of cells.values()) {
    const mirror = reflectedCell(p, size, axis);
    if (!cells.has(key(mirror))) put(cells, mirror);
  }
}

function rankCompletionCandidates(next, size, axis, base, dx, bounds, flow) {
  const low = axes.map(a => (bounds.min[a] - base.domain.origin[a]) / dx);
  const high = axes.map(a => (bounds.max[a] - base.domain.origin[a]) / dx);
  const groups = [];
  for (const p of next.values()) {
    const q = axis < 0 ? p : reflectedCell(p, size, axis);
    const order = compare(p, q);
    if (order > 0 || !next.has(key(q))) continue;
    const delta = p.map((v, a) => v + .5 - Math.max(low[a], Math.min(high[a], v + .5)));
    groups.push({p, cells: order === 0 ? [p] : [p, q],
      distance: Math.round(delta.reduce((sum, d) => sum + d*d, 0) * 1e8),
      downstream: Math.round(axes.reduce((sum, a, i) => sum + flow[a]*delta[i], 0) * 1e8)});
  }
  return groups.sort((a, b) => a.distance - b.distance || b.downstream - a.downstream || compare(a.p, b.p));
}

function closeTransitions(marks, base, transition, fromLevel = marks.length - 1) {
  for (let level = fromLevel; level > 1; level--) {
    const size = dimensions(base, level - 2);
    for (const p of marks[level].values()) {
      const lo=p.map(v=>Math.floor((v-transition)/2)),hi=p.map(v=>Math.floor((v+transition)/2));
      for(let k=Math.max(0,lo[2]);k<=Math.min(size[2]-1,hi[2]);k++)
        for(let j=Math.max(0,lo[1]);j<=Math.min(size[1]-1,hi[1]);j++)
          for(let i=Math.max(0,lo[0]);i<=Math.min(size[0]-1,hi[0]);i++){
            const id=`${i},${j},${k}`;if(!marks[level-1].has(id))marks[level-1].set(id,[i,j,k]);
          }
    }
  }
}

function packRectangles(cells, order, reflection = null, sorted = null) {
  if (reflection) cells = new Map([...cells.values()].map(p => {
    const q=p.map((v,a)=>v*reflection[a]);return [key(q),q];
  }));
  const remaining = new Map(cells), boxes = [];
  for (const start of (!reflection && sorted || [...cells.values()].sort(compare))) {
    if (!remaining.has(key(start))) continue;
    const end = start.map(v => v + 1);
    for (const axis of order) {
      while (true) {
        let complete = true;
        const low = [...start], high = [...end]; low[axis] = end[axis]; high[axis]++;
        outer: for (let k = low[2]; k < high[2]; k++) for (let j = low[1]; j < high[1]; j++) for (let i = low[0]; i < high[0]; i++)
          if (!remaining.has((i+','+j+','+k))) { complete = false; break outer; }
        if (!complete) break;
        end[axis]++;
      }
    }
    for (let k = start[2]; k < end[2]; k++) for (let j = start[1]; j < end[1]; j++) for (let i = start[0]; i < end[0]; i++) remaining.delete((i+','+j+','+k));
    boxes.push({min:start, max:end});
  }
  return reflection ? boxes.map(b=>({
    min:b.min.map((v,a)=>reflection[a]>0?v:1-b.max[a]),
    max:b.max.map((v,a)=>reflection[a]>0?v:1-b.min[a]),
  })) : boxes;
}

function buildPatches(marks, base, haloCells, makePatch, surfaceMarks, packing = {}) {
  const root = {id:'adaptive-base', level:0, dx:base.dx, domain:base.domain}, patches = [], owners = [new Map()];
  let allocatedCells = base.cellCount;
  for (let level = 1; level < marks.length; level++) {
    const groups = new Map(), parentDx = base.dx / 2 ** (level - 1), map = new Map(); owners.push(map);
    for (const p of marks[level].values()) {
      const parent = level === 1 ? root : owners[level - 1].get((Math.floor(p[0]/2)+','+Math.floor(p[1]/2)+','+Math.floor(p[2]/2)));
      if (!parent) throw new Error('Surface AMR transition closure has a missing parent');
      if (!groups.has(parent.id)) groups.set(parent.id, {parent, cells:new Map()});
      put(groups.get(parent.id).cells, p);
    }
    for (const {parent, cells} of [...groups.values()].sort((a,b) => a.parent.id.localeCompare(b.parent.id))) {
      const activePacking=level>=(packing.minimumLevel||1)?packing:{};
      const orders=activePacking.orders || [[0,1,2], [1,2,0], [2,0,1]];
      const sorted=[...cells.values()].sort(compare);
      const construct=()=>orders.map(order=>packRectangles(cells,order,activePacking.reflection,sorted));
      const alternatives=packing.cache ? packing.cache.get(cells,orders,activePacking.reflection,construct,sorted) : construct();
      const cost = boxes => boxes.reduce((sum, b) => sum + b.min.reduce((v, x, a) => v * (2 * (b.max[a] - x) + 2 * haloCells), 1), 0);
      alternatives.sort((a,b) => cost(a) - cost(b));
      for (const box of alternatives[0]) {
        const bounds = {min:{}, max:{}};
        for (let a = 0; a < 3; a++) {
          bounds.min[axes[a]] = base.domain.origin[axes[a]] + box.min[a] * parentDx;
          bounds.max[axes[a]] = base.domain.origin[axes[a]] + box.max[a] * parentDx;
        }
        const patch = makePatch({id:`adaptive-fit-L${level}-${patches.length}`, level, parentId:parent.id,
          parentDomain:parent.domain, parentDx, bounds, haloCells, alignment:'partition'});
        if (!patch) throw new Error('Surface AMR rectangle could not be represented on the parent lattice: '+JSON.stringify({bounds,parent:parent.domain,parentDx}));
        let surface = false, wake = false;
        for (let k = box.min[2]; k < box.max[2]; k++) for (let j = box.min[1]; j < box.max[1]; j++) for (let i = box.min[0]; i < box.max[0]; i++) {
          const id = (i+','+j+','+k); map.set(id, patch);
          if (surfaceMarks[level].has(id)) surface = true; else wake = true;
        }
        Object.assign(patch, {surfaceConformingBlock:true, surfaceBlock:level === marks.length - 1,
          surfaceCoverage:surface, transitionBlock:level < marks.length - 1, wakeBlock:wake, gradedWakeBlock:wake,
          wakeConnection:wake ? 'surface-band-extension' : null, focus:level === marks.length - 1 ? 'triangle-surface-band' : wake ? 'connected-surface-wake' : 'surface-distance-transition'});
        allocatedCells += patch.storageCellCount; patches.push(patch);
      }
    }
  }
  return {patches, allocatedCells};
}

// Repartition only: reflected scans are bijective on the existing integer marks.
// Never add/remove refined cells or trade more storage for fewer GPU objects.
export function compactSurfaceConformingHierarchy({base, selected, haloCells, makePatch, flow}) {
  const input=selected.packingInput;
  const diagnostics={enabled:!!input,applied:false,beforeBlocks:selected.patches.length,
    beforeAllocatedCells:selected.allocatedCells,cellFootprintUnchanged:true,
    experimental:true,physicsValidation:'not-qualified',trials:[]};
  if(!input)return {selected,diagnostics};
  const dominant=axes.reduce((a,b)=>Math.abs(flow[b])>Math.abs(flow[a])?b:a);
  const reflection=axes.map(a=>a===dominant?-1:1);
  // Keep coarser storage/ownership fixed: their extrapolated SDF and SST fields
  // can depend on the parent block partition even at identical physical cells.
  const minimumLevel=input.marks.length-1;
  const policies=[{reflection,minimumLevel},{orders:[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]],minimumLevel}];
  let best=selected;
  for(const policy of policies){
    const built=buildPatches(input.marks,base,haloCells,makePatch,input.surfaceMarks,policy);
    const eligible=built.allocatedCells<=selected.allocatedCells&&built.patches.length<=selected.patches.length;
    diagnostics.trials.push({...policy,blocks:built.patches.length,allocatedCells:built.allocatedCells,eligible});
    if(eligible&&(built.patches.length<best.patches.length||
      built.patches.length===best.patches.length&&built.allocatedCells<best.allocatedCells)){
      best={...selected,...built};diagnostics.policy=policy;
    }
  }
  diagnostics.applied=best!==selected;diagnostics.afterBlocks=best.patches.length;
  diagnostics.afterAllocatedCells=best.allocatedCells;diagnostics.savedCells=selected.allocatedCells-best.allocatedCells;
  return {selected:best,diagnostics};
}

export function buildSurfaceConformingHierarchy({packingCache, base, depth, query, objectBounds, budgetCells, haloCells, transition, makePatch,
  flow, wakeLength = 0, wakeLevelOffset = 2, fillRemainingBudget = true, retainPackingInput = false,
  fillFixedSpacingBudget = false, reflection = null, onMeshStage = null}) {
  const marks = Array.from({length:depth + 1}, () => new Map()), padding = base.dx / 2 ** depth;
  const axis = axes.indexOf(reflection?.axis);
  const report = (stage, cells, extra) => onMeshStage?.({stage, base, depth, marks: cells, ...extra});
  report('base', marks);
  let overflow = false;
  const visit = (p, level) => {
    if (overflow) return;
    const h = base.dx / 2 ** level, min = p.map((v,a) => base.domain.origin[axes[a]] + v * h - padding), max = min.map(v => v + h + 2 * padding);
    if (!query.intersects(min, max)) return;
    if (level === depth - 1) {
      put(marks[depth], p);
      if (marks[depth].size * 8 + base.cellCount > budgetCells) overflow = true;
    } else for (let k=0;k<2;k++) for (let j=0;j<2;j++) for (let i=0;i<2;i++) visit(p.map((v,a) => 2*v+[i,j,k][a]), level+1);
  };
  const lo = axes.map(a => Math.max(0, Math.floor((objectBounds.min[a] - padding - base.domain.origin[a]) / base.dx)));
  const hi = axes.map(a => Math.min(base.grid[a]-1, Math.floor((objectBounds.max[a] + padding - base.domain.origin[a]) / base.dx)));
  for (let k=lo[2];k<=hi[2]&&!overflow;k++) for (let j=lo[1];j<=hi[1]&&!overflow;j++) for (let i=lo[0];i<=hi[0]&&!overflow;i++) visit([i,j,k],0);
  if (overflow) {
    report('surface-aborted', marks, {rejectedTrials:1, estimateComplete:false});
    return {feasible:false, requiredCells:base.cellCount+marks[depth].size*8, estimateComplete:false};
  }
  completeReflection(marks[depth], dimensions(base, depth-1), axis);
  report('surface', marks);
  closeTransitions(marks, base, transition);
  report('balance', marks);
  const surfaceMarks = copyMarks(marks);
  let selected = buildPatches(marks, base, haloCells, makePatch, surfaceMarks, {cache:packingCache});
  report('halo', marks, {allocatedCells:selected.allocatedCells, patches:selected.patches,
    rejectedTrials:Number(selected.allocatedCells > budgetCells)});
  if (selected.allocatedCells > budgetCells) return {feasible:false, requiredCells:selected.allocatedCells, estimateComplete:true};
  const surfaceAllocatedCells = selected.allocatedCells, wakeLevel = Math.min(depth-1, Math.max(1, depth-wakeLevelOffset));
  let accepted = 0, attempts = 0, wakeStopReason = 'surface-first-no-admissible-wake-increment';
  if (depth > 1 && wakeLength > 0 && fillRemainingBudget) {
    const h = base.dx / 2 ** (wakeLevel-1), direction = axes.map(a => flow[a]), dominant = Math.max(...direction.map(Math.abs));
    const size = dimensions(base, wakeLevel-1), requestedSteps = Math.ceil(wakeLength * dominant / h);
    // The reference wake length guides growth increments; spare budget may
    // continue the same extrusion up to the domain outlet, never laterally.
    const maximum = size[direction.map(Math.abs).indexOf(dominant)];
    const seeds = [...marks[wakeLevel].values()];
    let increment = Math.max(1, Math.ceil(Math.min(maximum,requestedSteps)/16));
    while (accepted < maximum && attempts < 96) {
      attempts++;
      const end=Math.min(maximum,accepted+increment), trial=copyMarks(marks);
      for (let s=accepted+1;s<=end;s++) {
        const offset=direction.map(v=>Math.round(s*v/dominant));let previous=direction.map(v=>Math.round((s-1)*v/dominant));
        const positions=[[...previous]];
        // Supercover each digital segment: even diagonal winds remain face-connected.
        for(let a=0;a<3;a++)if(offset[a]!==previous[a]){previous=[...previous];previous[a]=offset[a];positions.push(previous);}
        for(const shift of positions)for(const p of seeds){const q=p.map((v,a)=>v+shift[a]);if(inside(q,size))put(trial[wakeLevel],q);}
      }
      // Finer surface levels are immutable and already balanced; only the
      // changed wake level and its coarser ancestors need closure again.
      completeReflection(trial[wakeLevel], size, axis);
      closeTransitions(trial,base,transition,wakeLevel);
      const built=buildPatches(trial,base,haloCells,makePatch,surfaceMarks,{cache:packingCache});
      report('wake-trial', trial, {allocatedCells:built.allocatedCells, patches:built.patches,
        addedCandidates:trial[wakeLevel].size-marks[wakeLevel].size, rejectedTrials:Number(built.allocatedCells>budgetCells)});
      if (built.allocatedCells<=budgetCells) {selected=built;for(let l=1;l<marks.length;l++)marks[l]=trial[l];accepted=end;}
      else if (increment>1) increment=Math.max(1,Math.floor(increment/2));
      else {wakeStopReason='connected-wake-budget-limit';break;}
    }
    if(accepted>=maximum)wakeStopReason='connected-wake-domain-limit';
    else if(attempts>=96&&wakeStopReason!=='connected-wake-budget-limit')wakeStopReason='wake-growth-iteration-limit';
  }
  report('wake', marks, {allocatedCells:selected.allocatedCells, patches:selected.patches});
  let fixedSpacingGrowth = 0;
  if (fillFixedSpacingBudget && fillRemainingBudget && depth > 0 && selected.allocatedCells < Math.ceil(.95 * budgetCells)) {
    const size = dimensions(base, depth - 1);
    const parentDx = base.dx / 2 ** (depth - 1);
    const downstream = [0, 1, 2].sort((a,b) => Math.abs(flow[axes[b]]) - Math.abs(flow[axes[a]]))[0];
    const steps = [downstream, ...[0, 1, 2].filter(a => a !== downstream)].flatMap(a => {
      const sign = Math.sign(flow[axes[a]]) || 1;
      return [[a, sign], [a, -sign]];
    });
    let frontier = [...marks[depth].values()];
    for (let round = 0; round < 32 && frontier.length && selected.allocatedCells < Math.ceil(.95 * budgetCells); round++) {
      const next = new Map();
      for (const p of frontier) for (const [a, sign] of steps) {
        const q = [...p]; q[a] += sign;
        if (!inside(q, size) || marks[depth].has(key(q))) continue;
        // Budget completion must not refine the object's untested interior.
        if (axes.some((axis, i) => {
          const lo = base.domain.origin[axis] + q[i] * parentDx;
          return lo + parentDx <= objectBounds.min[axis] || lo >= objectBounds.max[axis];
        })) put(next, q);
      }
      const candidates = rankCompletionCandidates(next, size, axis, base, parentDx, objectBounds, flow);
      if (!candidates.length) break;
      let count = candidates.length;
      // Each priority group is face-connected to the existing fine region.
      // Rebuild transitions and measure actual halo storage before committing.
      let best = null, upper = count;
      for (let probe = 0; count > 0 && probe < 20; probe++) {
        const trial = copyMarks(marks);
        for (let i = 0; i < count; i++) for (const p of candidates[i].cells) put(trial[depth], p);
        closeTransitions(trial, base, transition);
        const built = buildPatches(trial, base, haloCells, makePatch, surfaceMarks,{cache:packingCache});
        report('completion-trial', trial, {allocatedCells:built.allocatedCells, patches:built.patches,
          addedCandidates:count, rejectedTrials:Number(built.allocatedCells>budgetCells)});
        if (built.allocatedCells <= budgetCells) {
          best = {count, built, trial};
          if (count === upper || built.allocatedCells >= Math.ceil(.95 * budgetCells)) break;
        } else upper = count - 1;
        const lower = best?.count || 0;
        if (upper <= lower) break;
        count = Math.ceil((lower + upper) / 2);
      }
      if (best) {
        selected = best.built;
        for (let l = 1; l < marks.length; l++) marks[l] = best.trial[l];
        frontier = candidates.slice(0, best.count).flatMap(group => group.cells);
        fixedSpacingGrowth += frontier.length;
      }
      report('completion-round', marks, {addedCandidates:best?.count || 0,
        rejectedCandidates:candidates.length-(best?.count || 0)});
      if (!best) break;
    }
  }
  report('selected', marks, {allocatedCells:selected.allocatedCells, patches:selected.patches});
  return {...selected, feasible:true, surfaceAllocatedCells, requiredCells:surfaceAllocatedCells,
    ...(retainPackingInput?{packingInput:{marks,surfaceMarks}}:{}),
    surfaceMarkedCells:surfaceMarks[depth].size, wakeLevel:accepted ? wakeLevel : 0,
    wakeLength:accepted ? accepted*base.dx/2**(wakeLevel-1)/Math.max(...axes.map(a=>Math.abs(flow[a]))) : 0,
    completion:{enabled:fillRemainingBudget&&(wakeLength>0&&depth>1||fillFixedSpacingBudget), fixedSpacingGrowth, initialAllocatedCells:surfaceAllocatedCells, targetCells:budgetCells,
      addedAllocatedCells:selected.allocatedCells-surfaceAllocatedCells, remainingCells:budgetCells-selected.allocatedCells,
      budgetUtilization:selected.allocatedCells/budgetCells, iterations:attempts, minimumSpacingFootprintPreserved:fixedSpacingGrowth===0,
      stopReason:!fillRemainingBudget ? 'surface-only-budget-completion-disabled' : wakeLength<=0||depth<=1 ? 'surface-only-wake-disabled-or-no-coarser-level'
        : wakeStopReason}};
}

// Only immutable integer cell sets are reused. No estimated packing cost or
// occupancy approximation is allowed to select a candidate.
export function createSurfacePackingCache(maximumKeyCharacters=1000000) {
  const entries=new Map();let characters=0;
  const stats={hits:0,misses:0,keyCharacters:0,peakKeyCharacters:0};
  return {stats,get(cells,orders,reflection,create,sorted){
    const signature=JSON.stringify([orders,reflection])+':'+sorted.map(key).join(';');
    const old=entries.get(signature);
    if(old){stats.hits++;return old.slice();}
    stats.misses++;const value=create();
    if(signature.length<=maximumKeyCharacters){
      while(characters+signature.length>maximumKeyCharacters&&entries.size){const first=entries.keys().next().value;characters-=first.length;entries.delete(first);}
      entries.set(signature,value.slice());characters+=signature.length;stats.keyCharacters=characters;stats.peakKeyCharacters=Math.max(stats.peakKeyCharacters,characters);
    }
    return value;
  }};
}
