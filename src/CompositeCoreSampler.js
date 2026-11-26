// CPU post-processing only. Same-level trilinear corners are resolved from
// authoritative CORE cells, never from possibly stale halo copies.
export function createCompositeCoreSampler(sources){
  const axes=['x','y','z'],groups=new Map();
  const origin={...sources.reduce((a,b)=>a.fields.domain.cellSize>=b.fields.domain.cellSize?a:b).fields.domain.origin};
  let duplicateCoreCells=0;
  for(const s of sources){const f=s.fields,h=f.domain.cellSize,g=f.grid,halo=s.haloCells||0;
    if(!s.haloKnown)throw Error('Composite sampling requires explicit halo metadata');
    let group=groups.get(h);if(!group){group={h,nodes:new Map(),sources:[]};groups.set(h,group);}group.sources.push(s);
    for(let k=halo;k<g.z-halo;k++)for(let j=halo;j<g.y-halo;j++)for(let i=halo;i<g.x-halo;i++){
      const c=[i,j,k],q=c.map((v,a)=>(f.domain.origin[axes[a]]-origin[axes[a]])/h+v),key=q.map(Math.round).join(',');
      if(q.some((v,a)=>Math.abs(v-Math.round(v))>2e-5))throw Error('Nonaligned AMR core lattice');
      if(group.nodes.has(key)){duplicateCoreCells++;continue;}
      group.nodes.set(key,{s,id:i+g.x*(j+g.y*k)});
    }
  }
  const levels=[...groups.values()].sort((a,b)=>a.h-b.h);
  function contains(s,p){const f=s.fields,h=f.domain.cellSize,a=s.haloCells||0;return axes.every((key,i)=>p[i]>=f.domain.origin[key]+a*h-1e-10*h&&p[i]<=f.domain.origin[key]+(f.grid[key]-a)*h+1e-10*h);}
  function sample(p){
    const attempts=[];
    for(const group of levels){if(!group.sources.some(s=>contains(s,p)))continue;
      const h=group.h,q=p.map((v,a)=>(v-origin[axes[a]])/h-.5),lo=q.map(Math.floor),t=q.map((v,a)=>v-lo[a]),velocity=[0,0,0],ids=new Set();let phi=0,mask=0,reason=null;
      for(let z=0;z<2&&!reason;z++)for(let y=0;y<2&&!reason;y++)for(let x=0;x<2&&!reason;x++){
        const bits=[x,y,z],w=bits.reduce((v,b,a)=>v*(b?t[a]:1-t[a]),1);if(w<=1e-14)continue;
        const n=group.nodes.get(lo.map((v,a)=>v+bits[a]).join(','));if(!n){reason='missing-core-corner';break;}
        const f=n.s.fields,i=n.id;if(!(f.mask[i]>=.5&&f.sdf[i]>0)){reason='solid-stencil';break;}
        if(![f.mask[i],f.sdf[i],...f.velocity.subarray(i*4,i*4+3)].every(Number.isFinite)){reason='nonfinite-stencil';break;}
        mask+=w*f.mask[i];phi+=w*f.sdf[i];for(let a=0;a<3;a++)velocity[a]+=w*f.velocity[i*4+a];ids.add(n.s.id);
      }
      if(!reason)return {velocity,phi,mask,interpolation:{dx:h,sources:[...ids],coreOnly:true,crossBlock:ids.size>1,coarserFallback:attempts.length>0,attempts}};
      attempts.push({dx:h,reason});
    }
    return {reason:attempts.at(-1)?.reason||'outside-core-coverage',attempts};
  }
  return {sample,sourceFor:p=>sources.find(s=>contains(s,p)),diagnostics:{duplicateCoreCells,levelNodeCounts:levels.map(g=>({dx:g.h,nodes:g.nodes.size})),method:'trilinear from same-level core nodes, finest complete fluid stencil; explicit coarser fallback'}};
}
