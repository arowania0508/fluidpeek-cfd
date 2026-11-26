const INVALID_INDEX = 0xffffffff;

// A symmetric pseudoinverse also handles one-cell-thick diagnostic domains.
function inverseNormalMatrix(matrix) {
  const a = matrix.map(row => [...row]);
  const vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 12; sweep++) {
    let p = 0, q = 1;
    for (const [i, j] of [[0, 2], [1, 2]]) {
      if (Math.abs(a[i][j]) > Math.abs(a[p][q])) { p = i; q = j; }
    }
    if (Math.abs(a[p][q]) < 1e-14) break;
    const angle = 0.5 * Math.atan2(2 * a[p][q], a[q][q] - a[p][p]);
    const c = Math.cos(angle), s = Math.sin(angle);
    const app = a[p][p], aqq = a[q][q], apq = a[p][q];
    a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    a[p][q] = a[q][p] = 0;
    for (let k = 0; k < 3; k++) {
      if (k !== p && k !== q) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = a[p][k] = c * akp - s * akq;
        a[k][q] = a[q][k] = s * akp + c * akq;
      }
      const vkp = vectors[k][p], vkq = vectors[k][q];
      vectors[k][p] = c * vkp - s * vkq;
      vectors[k][q] = s * vkp + c * vkq;
    }
  }
  const largest = Math.max(...a.map((row, i) => row[i]), 1e-30);
  const inverse = Array.from({ length: 3 }, () => [0, 0, 0]);
  let rank = 0;
  for (let k = 0; k < 3; k++) {
    if (a[k][k] <= largest * 1e-10) continue;
    rank++;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      inverse[i][j] += vectors[i][k] * vectors[j][k] / a[k][k];
    }
  }
  return { inverse, rank };
}

export function buildCompositePressureGeometry(cells, edges, edgeOffsets, { cellPositions = null, forceAll = false, directionalAnchors = !cellPositions && !forceAll } = {}) {
  const positions = new Float32Array(cells.length * 4);
  const gradientWeights = new Float32Array(edges.length * 3);
  const required = new Uint8Array(cells.length);
  let deficientStencils = 0;
  for (const cell of cells) {
    const id = cell.globalIndex;
    positions.set(cellPositions ? cellPositions.subarray(id * 4, id * 4 + 4)
      : [(cell.i + 0.5) * cell.dx, (cell.j + 0.5) * cell.dx, (cell.k + 0.5) * cell.dx], id * 4);
    if (forceAll) required[id] = 1;
    for (let e = edgeOffsets[id]; e < edgeOffsets[id + 1]; e++) {
      const neighbor = edges[e].neighbor;
      if (neighbor !== INVALID_INDEX && cells[neighbor].level !== cell.level) required[id] = 1;
    }
  }
  for (const cell of cells) {
    const id = cell.globalIndex;
    if (!required[id]) continue;
    const stencil = [];
    const matrix = Array.from({ length: 3 }, () => [0, 0, 0]);
    for (let e = edgeOffsets[id]; e < edgeOffsets[id + 1]; e++) {
      const edge = edges[e];
      if (edge.neighbor === INVALID_INDEX || !(edge.conductance > 0)) continue;
      const neighbor = cells[edge.neighbor];
      const delta = cellPositions
        ? [0, 1, 2].map(axis => (positions[neighbor.globalIndex * 4 + axis] - positions[id * 4 + axis]) / cell.dx)
        : [neighbor.i + 0.5, neighbor.j + 0.5, neighbor.k + 0.5]
          .map((v, axis) => (v * neighbor.dx - [cell.i + 0.5, cell.j + 0.5, cell.k + 0.5][axis] * cell.dx) / cell.dx);
      const weight = edge.fluxArea / (cell.dx * cell.dx * delta.reduce((sum, v) => sum + v * v, 0));
      stencil.push({ e, delta, weight });
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) matrix[i][j] += weight * delta[i] * delta[j];
    }
    // Off-axis coarse/fine samples can alias in-plane curvature into an
    // orthogonal derivative. Use available collinear same-level differences
    // first, then condition the remaining least-squares components on them.
    // At a physical Neumann face the available one-sided difference is used;
    // pressure ghosts are not fabricated and no component is set to zero.
    // This preserves a genuine 3D linear field as well as an extruded 2D field.
    // Explicit centroid/forceAll Cut-cell geometry retains its existing fit.
    const anchored=[false,false,false],axisWeights=new Map();
    if(directionalAnchors)for(let axis=0;axis<3;axis++){
      const aligned=stencil.filter(s=>cells[edges[s.e].neighbor].level===cell.level&&s.delta.every((v,a)=>a===axis||Math.abs(v)<1e-9));
      const low=aligned.some(s=>s.delta[axis]<0),high=aligned.some(s=>s.delta[axis]>0);
      let lowNeumann=false,highNeumann=false;
      for(let e=edgeOffsets[id];e<edgeOffsets[id+1];e++){const edge=edges[e];if(edge.neighbor===INVALID_INDEX&&((edge.meta>>3)&3)===1&&(edge.meta&3)===axis&&edge.conductance===0){if(edge.meta&4)highNeumann=true;else lowNeumann=true;}}
      if(!(low&&high||low&&highNeumann||high&&lowNeumann))continue;
      const denominator=aligned.reduce((s,v)=>s+v.weight*v.delta[axis]**2,0);if(!(denominator>0))continue;
      anchored[axis]=true;for(const s of aligned){const w=axisWeights.get(s.e)||[0,0,0];w[axis]=s.weight*s.delta[axis]/(denominator*cell.dx);axisWeights.set(s.e,w);}
    }
    const reduced=matrix.map((row,a)=>row.map((v,b)=>anchored[a]||anchored[b]?0:v));
    const { inverse, rank } = inverseNormalMatrix(reduced);
    if (rank+anchored.filter(Boolean).length < 3) deficientStencils++;
    for (const { e, delta, weight } of stencil) {
      for (let axis = 0; axis < 3; axis++) {
        const known=axisWeights.get(e)||[0,0,0];
        gradientWeights[e*3+axis]=anchored[axis]?known[axis]:inverse[axis].reduce((sum,v,j)=>sum+v*(weight*delta[j]/cell.dx-matrix[j].reduce((s,m,k)=>s+(anchored[k]?m*known[k]:0),0)),0);
      }
    }
  }
  return { positions, gradientWeights, required, deficientStencils };
}
