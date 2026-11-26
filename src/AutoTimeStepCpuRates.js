// Browser-compatible CPU packet/mock analyzer. Same ordinary/clamped stencil
// as the worker; local odd-reflection is available for CPU boundary tests.
export function cpuLocalRates({velocity,mask,grid,dx,viscosity=0,halo=0,groundFace=0,groundOffset=0,physicalSlipFaces=0,variant='worker'}){
  const dims=[grid?.x,grid?.y,grid?.z],count=dims.reduce((a,b)=>a*b,1),h=Math.max(Number(dx),1e-6);
  if(dims.some(n=>!Number.isSafeInteger(n)||n<1)||velocity?.length!==count*4||mask?.length!==count||!(h>0&&Number.isFinite(h))||!(viscosity>=0&&Number.isFinite(viscosity)))throw new Error('Invalid CPU local rate fields.');
  const index=c=>c[0]+dims[0]*(c[1]+dims[1]*c[2]);let advectionRate=0,geometryRate=0,diffusionRate=0,fluidCells=0,maxVelocityComponent=0;
  for(let k=0;k<dims[2];k++)for(let j=0;j<dims[1];j++)for(let i=0;i<dims[0];i++){
    const c=[i,j,k],id=index(c);if(mask[id]<.5)continue;
    const rate=(Math.abs(velocity[id*4])+Math.abs(velocity[id*4+1])+Math.abs(velocity[id*4+2]))/h;
    if(!Number.isFinite(rate))throw new Error('Nonfinite CPU local velocity.');
    maxVelocityComponent=Math.max(maxVelocityComponent,Math.abs(velocity[id*4]),Math.abs(velocity[id*4+1]),Math.abs(velocity[id*4+2]));
    if(halo&&c.some((v,a)=>v<halo||v>=dims[a]-halo))continue;
    advectionRate=Math.max(advectionRate,rate);fluidCells++;
    const self=[0,0,0];
    for(let a=0;a<3;a++)for(const sign of [-1,1]){
      const raw=c.slice();raw[a]+=sign;let reflectedSign=1;
      if(variant==='local'&&groundFace>0){
        const axis=Math.floor((groundFace-1)/2),positive=groundFace%2===0,plane=positive?dims[axis]+groundOffset:-groundOffset;
        const distance=positive?plane-raw[axis]-.5:raw[axis]+.5-plane;
        if(distance<0){raw[axis]=Math.round(2*plane-raw[axis]-1);reflectedSign=-1;}
      }
      const parity=[reflectedSign,reflectedSign,reflectedSign];
      for(let b=0;b<3;b++){
        if((physicalSlipFaces&(1<<(2*b)))&&raw[b]<halo){raw[b]=2*halo-1-raw[b];parity[b]*=-1;}
        else if((physicalSlipFaces&(1<<(2*b+1)))&&raw[b]>=dims[b]-halo){raw[b]=2*(dims[b]-halo)-1-raw[b];parity[b]*=-1;}
      }
      const other=raw.map((v,b)=>Math.max(0,Math.min(dims[b]-1,v)));
      if(index(other)===id)for(let b=0;b<3;b++)self[b]+=parity[b];
    }
    const geometric=(6-Math.min(...self))/(h*h);geometryRate=Math.max(geometryRate,geometric);diffusionRate=Math.max(diffusionRate,geometric*viscosity);
  }
  return {source:'cpu-step-start',advectionRate,geometryRate,diffusionRate,actualViscosity:viscosity,maxVelocityComponent,envelopeCertified:true,fluidCells};
}
