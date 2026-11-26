// Geometry metadata only. Two bits per axis: low/high physical slip faces.
// Internal AMR interfaces never receive a flag.
export function physicalSlipFaceMask(grid,domain,{fixedHaloCells=0,synchronizedCompositeAmr=false,groundDomain,flow='+x',groundFace=0}={}){
  const h=Number(fixedHaloCells)||0;if(!synchronizedCompositeAmr||h<=0||!groundDomain)return 0;
  const axes=['x','y','z'],flowAxis=axes.indexOf(String(flow).trim().toLowerCase().at(-1)),dx=domain.cellSize;
  if(!(dx>0))throw Error('Physical slip faces require a positive cell width');
  let mask=0;
  for(let a=0;a<3;a++)for(let side=0;side<2;side++){
    if(a===flowAxis||groundFace===2*a+side+1)continue;
    const key=axes[a],core=domain.origin[key]+(side?grid[key]-h:h)*dx,root=groundDomain.origin[key]+(side?groundDomain.size[key]:0);
    if(Math.abs(core-root)<=2e-5*dx)mask|=1<<(2*a+side);
  }
  return mask;
}
