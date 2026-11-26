import { triangleRayCrossing } from './GeometryInsideClassifier.js';

const axes = ['x', 'y', 'z'];
const maximumSampledTriangles = 128;
const maximumCandidatesPerRay = 1024;

const point = value => axes.map(axis => value[axis]);
const difference = (a, b) => a.map((value, axis) => value - b[axis]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const along = (start, direction, distance) => start.map((value, axis) => value + distance * direction[axis]);

export function sampleSurfaceResolutionFeatures(triangles, tree, bounds) {
  const features = [];
  let sampledTriangles = 0;
  if (!tree || !triangles.length) return { sampledTriangles, features };
  const boundsMin = point(bounds.min), boundsMax = point(bounds.max);
  const span = Math.max(...difference(boundsMax, boundsMin));
  if (!Number.isFinite(span) || span <= 0) return { sampledTriangles, features };
  // This samples nearby surface separations. It does not establish the
  // smallest feature of the complete STL or the connectivity of a flow gap.
  const searchDistance = span / 8;
  const tolerance = Math.max(span * 1e-10, 64 * Number.EPSILON *
    Math.max(...boundsMin.map(Math.abs), ...boundsMax.map(Math.abs)));
  const count = Math.min(triangles.length, maximumSampledTriangles);
  for (let i = 0; i < count; i++) {
    const source = triangles[Math.floor((i + 0.5) * triangles.length / count)];
    const a = point(source.a), b = point(source.b), c = point(source.c);
    const crossProduct = cross(difference(b, a), difference(c, a));
    const length = Math.hypot(...crossProduct);
    if (!(length > 0)) continue;
    sampledTriangles++;
    const normal = crossProduct.map(value => value / length);
    const start = a.map((value, axis) => value + ((b[axis] - value) + (c[axis] - value)) / 3);
    for (const direction of [normal, normal.map(value => -value)]) {
      const hit = nearestSurface(tree, source, start, direction, searchDistance, tolerance);
      if (!hit || dot(normal, hit.normal) > -0.75) continue;
      const midpoint = along(start, direction, hit.distance / 2);
      const inside = classifyInterval(tree, midpoint, boundsMin, boundsMax, tolerance);
      if (inside == null) continue;
      features.push({ kind: inside ? 'thickness' : 'gap', start, direction, distance: hit.distance });
    }
  }
  return { sampledTriangles, features };
}

// A thickness supplied from a profile must start on this STL, point into
// exterior fluid, and reach its edge without crossing a second surface.
export function isUsableWallLayerSample(tree, bounds, { point: start, normal, thickness }) {
  if (!tree) return false;
  const boundsMin = point(bounds.min), boundsMax = point(bounds.max);
  const span = Math.max(...difference(boundsMax, boundsMin));
  const tolerance = Math.max(span * 1e-7, 64 * Number.EPSILON * Math.max(...start.map(Math.abs)));
  if (!(thickness > 4 * tolerance)) return false;
  const direction = normal.map(value => value / Math.hypot(...normal));
  const nearMin = start.map(value => value - tolerance);
  const nearMax = start.map(value => value + tolerance);
  const onWall = tree.some(nearMin, nearMax, triangle => {
    const hit = intersectTriangle(triangle, start, direction);
    return hit && Math.abs(hit.distance) <= tolerance && Math.abs(dot(direction, hit.normal)) >= 0.75;
  });
  if (!onWall || classifyInterval(tree, along(start, direction, 2 * tolerance), boundsMin, boundsMax, tolerance) !== false) {
    return false;
  }
  const end = along(start, direction, thickness);
  const min = start.map((value, axis) => Math.min(value, end[axis]) - tolerance);
  const max = start.map((value, axis) => Math.max(value, end[axis]) + tolerance);
  let visited = 0;
  const blocked = tree.some(min, max, triangle => {
    if (++visited > maximumCandidatesPerRay) return true;
    const hit = intersectTriangle(triangle, start, direction);
    return hit && hit.distance > tolerance && hit.distance <= thickness + tolerance;
  });
  return !blocked;
}

function nearestSurface(tree, source, start, direction, limit, tolerance) {
  const end = along(start, direction, limit);
  const min = start.map((value, axis) => Math.min(value, end[axis]) - tolerance);
  const max = start.map((value, axis) => Math.max(value, end[axis]) + tolerance);
  let nearest = null, ambiguous = false, count = 0;
  const capped = tree.some(min, max, triangle => {
    if (++count > maximumCandidatesPerRay) return true;
    if (triangle === source) return false;
    const hit = intersectTriangle(triangle, start, direction);
    if (!hit || !Number.isFinite(hit.distance) || hit.distance <= tolerance || hit.distance > limit) return false;
    if (!nearest || hit.distance < nearest.distance - tolerance) {
      nearest = hit;
      ambiguous = false;
    } else if (Math.abs(hit.distance - nearest.distance) <= tolerance && dot(hit.normal, nearest.normal) < 0.99) {
      // Coplanar adjacent facets on a shared edge represent the same
      // crossing. Different normals make this ray an ambiguous witness.
      ambiguous = true;
    }
    return false;
  });
  return capped || ambiguous ? null : nearest;
}

function intersectTriangle(triangle, start, direction) {
  const a = point(triangle.a);
  const e1 = difference(point(triangle.b), a), e2 = difference(point(triangle.c), a);
  const normal = cross(e1, e2);
  const area = Math.hypot(...normal);
  if (!(area > 0)) return null;
  const p = cross(direction, e2);
  const determinant = dot(e1, p);
  if (Math.abs(determinant) <= 1e-10 * area) return null;
  const offset = difference(start, a), q = cross(offset, e1);
  const u = dot(offset, p) / determinant, v = dot(direction, q) / determinant;
  const slack = 1e-9;
  if (u < -slack || v < -slack || u + v > 1 + slack) return null;
  return { distance: dot(e2, q) / determinant, normal: normal.map(value => value / area) };
}

function classifyInterval(tree, position, boundsMin, boundsMax, tolerance) {
  const votes = [0, 0];
  for (let axis = 0; axis < axes.length; axis++) {
    const inside = classifyAxis(tree, position, boundsMin, boundsMax, axis, tolerance);
    if (inside != null) votes[Number(inside)]++;
  }
  if (votes[0] >= 2 && votes[1] === 0) return false;
  if (votes[1] >= 2 && votes[0] === 0) return true;
  return null;
}

function classifyAxis(tree, position, boundsMin, boundsMax, axis, tolerance) {
  const min = [...position], max = [...position];
  min[axis] = boundsMin[axis] - tolerance;
  max[axis] = boundsMax[axis] + tolerance;
  let count = 0;
  const crossings = [];
  const capped = tree.some(min, max, triangle => {
    if (++count > maximumCandidatesPerRay) return true;
    const crossing = triangleRayCrossing(triangle, axis, position[(axis + 1) % 3], position[(axis + 2) % 3]);
    if (crossing) crossings.push(crossing);
    return false;
  });
  if (capped) return null;
  crossings.sort((a, b) => a.coordinate - b.coordinate);
  let left = 0, right = 0;
  for (let i = 0; i < crossings.length;) {
    const { coordinate, orientation } = crossings[i++];
    if (Math.abs(coordinate - position[axis]) <= tolerance) return null;
    while (i < crossings.length && Math.abs(crossings[i].coordinate - coordinate) <= tolerance) {
      if (crossings[i++].orientation !== orientation) return null;
    }
    if (coordinate < position[axis]) left += orientation;
    else right += orientation;
  }
  // Require the two line ends to agree on exterior. Only this sampled
  // line is checked, which also catches many open or inconsistent facets.
  if (left + right !== 0) return null;
  return left !== 0;
}
