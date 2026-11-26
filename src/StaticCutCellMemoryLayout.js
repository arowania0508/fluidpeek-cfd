// The low two cell-flag bits belong to the existing pressure operator.
// Upper bits hold a lossless u32 wall-moment row, with row zero identically zero.
export function packCutCellPressurePositions(cells, edgeCount, cellPositions, facePositions, words, sparse = true) {
  const boundaryCells = cells.filter(c => c.cutCell.walls.length > 0);
  if (boundaryCells.length >= 0x40000000) throw new Error('Cut-cell wall-moment index exceeds reserved flag bits');
  sparse = sparse && boundaryCells.length + 1 < cells.length;
  const rows = sparse ? boundaryCells.length + 1 : cells.length;
  const data = new Float32Array((cells.length + edgeCount + 3 * rows) * 4);
  data.set(cellPositions); data.set(facePositions, cells.length * 4);
  let next = 0;
  for (const c of cells) {
    const id = c.globalIndex, hasWall = c.cutCell.walls.length > 0;
    const row = sparse ? (hasWall ? ++next : 0) : id;
    if (sparse) {
      if (words[id * 8 + 2] & ~3) throw new Error('Cut-cell cell-flag upper bits are already in use');
      words[id * 8 + 2] |= row * 4;
    }
    if (!hasWall) continue;
    const matrix = Array.from({length:3}, () => [0,0,0]);
    for (const wall of c.cutCell.walls) for (let i=0;i<3;i++) for (let j=0;j<3;j++)
      matrix[i][j] += wall.normalArea[i] * (wall.centroid[j] - c.cutCell.centroid[j]);
    for (let i=0;i<3;i++) data.set(matrix[i], (cells.length + edgeCount + 3 * row + i) * 4);
  }
  return {positions:data, sparse, boundaryCells:boundaryCells.length, momentRows:rows,
    savedBytes:48 * (cells.length - rows), layout:sparse?'sparse-wall-moments-flags-v1':'dense-wall-moments-v1'};
}

export function cutCellViscosityMemoryShader(source, zeroExterior) {
  if (!zeroExterior) return source;
  const before='f=exterior[e].xyz';
  if (source.split(before).length !== 2) throw new Error('Cut-cell exterior traction shader template changed');
  return source.replace(before,'f=exterior[0u].xyz');
}
