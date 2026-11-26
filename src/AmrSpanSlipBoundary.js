// Parent sampling metadata only. No x/y or inflow/outflow face is reflected.
export function amrParentSpanSlipBoundary(grid, domain, {
  fixedHaloCells = 0, synchronizedCompositeAmr = false, groundDomain,
  flow = '+x', groundFace = 0,
} = {}) {
  const halo = Math.max(0, Math.floor(Number(fixedHaloCells) || 0));
  const dx = Number(domain?.cellSize);
  if (!synchronizedCompositeAmr || !groundDomain || !(dx > 0) ||
      String(flow).trim().toLowerCase().endsWith('z')) return {halo, faces: 0};
  let faces = 0;
  for (let side = 0; side < 2; side++) {
    if (groundFace === 5 + side) continue;
    const plane = domain.origin.z + (side ? grid.z - halo : halo) * dx;
    const physical = groundDomain.origin.z + (side ? groundDomain.size.z : 0);
    if (Math.abs(plane - physical) <= 2e-5 * dx) faces |= 1 << side;
  }
  return {halo, faces};
}
