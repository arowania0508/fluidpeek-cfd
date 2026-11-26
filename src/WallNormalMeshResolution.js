const axes = ['x', 'y', 'z'];

function finiteVector(values) {
  return values?.length === 3 && [values[0], values[1], values[2]].every(Number.isFinite);
}

function coreBounds(block) {
  const width = block?.dx;
  const lower = axes.map(axis => block?.domain?.origin?.[axis]);
  const upper = axes.map((axis, i) => lower[i] + block?.domain?.size?.[axis]);
  if (!Number.isFinite(width) || width <= 0 || !finiteVector(lower) || !finiteVector(upper) ||
      upper.some((value, i) => value <= lower[i])) return null;
  return { lower, upper, width };
}

function clipRay(box, start, normal, distance, includeUpperFace) {
  let enter = 0;
  let exit = distance;
  for (let i = 0; i < 3; i++) {
    const lower = box.lower[i] - start[i];
    const upper = box.upper[i] - start[i];
    if (normal[i] === 0) {
      // A ray lying in a shared patch plane has one owner, as with cell indexing.
      if (lower > 0 || upper < 0 || (upper === 0 && !includeUpperFace)) return null;
      continue;
    }
    const a = lower / normal[i];
    const b = upper / normal[i];
    enter = Math.max(enter, Math.min(a, b));
    exit = Math.min(exit, Math.max(a, b));
    if (exit <= enter) return null;
  }
  return { enter, exit };
}

// Integrate length / local core-cell width along a physical segment. The
// result is a geometric upper bound before testing the fluid mask.
export function traceWallNormalMesh(plan, start, direction, distance) {
  const { base, patches = [] } = plan ?? {};
  if (!finiteVector(start) || !finiteVector(direction) || !(distance > 0) ||
      !Number.isFinite(distance) || !Array.isArray(patches)) return null;
  const scale = Math.max(...Array.from(direction, Math.abs));
  if (scale === 0) return null;
  const normal = Array.from(direction, component => component / scale);
  const norm = Math.hypot(...normal);
  for (let i = 0; i < normal.length; i++) normal[i] /= norm;
  const root = coreBounds(base);
  if (!root) return null;
  const boundsScale = Math.max(distance, ...Array.from(start, Math.abs),
    ...root.lower.map(Math.abs), ...root.upper.map(Math.abs));
  const tolerance = Math.min(8 * Number.EPSILON * boundsScale, distance * 1e-8);
  const rootInterval = clipRay(root, start, normal, distance, true);
  if (!rootInterval || rootInterval.enter > tolerance || rootInterval.exit < distance - tolerance) return null;

  const events = [];
  for (const patch of patches) {
    const box = coreBounds(patch);
    if (!box) return null;
    const interval = clipRay(box, start, normal, distance, false);
    if (!interval) continue;
    const enter = interval.enter <= tolerance ? 0 : interval.enter;
    const exit = interval.exit >= distance - tolerance ? distance : interval.exit;
    events.push({ at: enter, width: box.width, change: 1 }, { at: exit, width: box.width, change: -1 });
  }
  events.sort((a, b) => a.at - b.at);

  const activeWidths = new Map([[root.width, 1]]);
  let position = 0;
  let effectiveCells = 0;
  let firstCellWidth = null;
  const integrateUntil = end => {
    if (end <= position) return;
    // There are at most as many distinct active widths as AMR levels.
    let finest = root.width;
    for (const width of activeWidths.keys()) finest = Math.min(finest, width);
    firstCellWidth ??= finest;
    effectiveCells += (end - position) / finest;
    position = end;
  };
  for (const { at, width, change } of events) {
    integrateUntil(at);
    const count = (activeWidths.get(width) || 0) + change;
    if (count === 0) activeWidths.delete(width);
    else activeWidths.set(width, count);
  }
  integrateUntil(distance);
  return Number.isFinite(effectiveCells) && effectiveCells > 0
    ? { effectiveCells, coveredDistance: position, firstCellWidth }
    : null;
}
