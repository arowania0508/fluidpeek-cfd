import {geometryWindingClassifier} from './GeometryWindingClassifier.js';
const axes=['x','y','z'];

// Signed crossings represent oriented solid unions (and reversed inner shells),
// unlike odd/even pairing, which removes overlapping solid volumes.
export function triangleRayCrossing(triangle,axis,u,v){
  const a=triangle.a,b=triangle.b,c=triangle.c,y=axes[(axis+1)%3],z=axes[(axis+2)%3],x=axes[axis];
  const ay=b[y]-a[y],az=b[z]-a[z],by=c[y]-a[y],bz=c[z]-a[z],cy=u-a[y],cz=v-a[z];
  const det=ay*bz-az*by;
  if(Math.abs(det)<=Number.EPSILON*Math.max(Math.abs(ay*bz),Math.abs(az*by),Number.MIN_VALUE))return null;
  const p=(cy*bz-cz*by)/det,q=(ay*cz-az*cy)/det,r=1-p-q;
  if(Math.min(p,q,r)<-1e-10)return null;
  return {coordinate:r*a[x]+p*b[x]+q*c[x],orientation:Math.sign(det)};
}

export async function classifyOrientedInterior(mask,grid,metrics,candidates,{yieldToBrowser,throwIfAborted,signal,triangles}={}){
  const votes=new Uint8Array(mask.length);
  let mergedCrossings=0;
  const index=p=>p[0]+grid.x*(p[1]+grid.y*p[2]);
  for(let axis=0;axis<3;axis++){
    const u=(axis+1)%3,v=(axis+2)%3,nu=grid[axes[u]],nv=grid[axes[v]],columns=Array.from({length:nu*nv},()=>[]);
    const triangles=candidates(axis);
    for(let t=0;t<triangles.length;t++){
      const triangle=triangles[t];
      const range=a=>[Math.max(0,Math.ceil((triangle.min[axes[a]]-metrics.origin[axes[a]])/metrics.cellSize-.5)),
        Math.min(grid[axes[a]]-1,Math.floor((triangle.max[axes[a]]-metrics.origin[axes[a]])/metrics.cellSize-.5))];
      const [u0,u1]=range(u),[v0,v1]=range(v);
      for(let j=v0;j<=v1;j++)for(let i=u0;i<=u1;i++){
        const hit=triangleRayCrossing(triangle,axis,metrics.origin[axes[u]]+(i+.5)*metrics.cellSize,metrics.origin[axes[v]]+(j+.5)*metrics.cellSize);
        if(hit)columns[i+nu*j].push(hit);
      }
      if((t&4095)===4095){throwIfAborted?.(signal);await yieldToBrowser?.();}
    }
    for(let j=0;j<nv;j++){
      for(let i=0;i<nu;i++){
        const hits=columns[i+nu*j].sort((a,b)=>a.coordinate-b.coordinate),unique=[];
        for(let h=0;h<hits.length;){
          let end=h+1,sum=hits[h].orientation;
          const tolerance=64*Number.EPSILON*Math.max(Math.abs(hits[h].coordinate),metrics.cellSize,Number.MIN_VALUE);
          while(end<hits.length&&Math.abs(hits[end].coordinate-hits[h].coordinate)<=tolerance)sum+=hits[end++].orientation;
          if(sum)unique.push({coordinate:hits[h].coordinate,orientation:Math.sign(sum)});
          mergedCrossings+=end-h-1;h=end;
        }
        let at=unique.length-1,winding=0;
        const p=[0,0,0];p[u]=i;p[v]=j;
        for(let k=grid[axes[axis]]-1;k>=0;k--){
          const coordinate=metrics.origin[axes[axis]]+(k+.5)*metrics.cellSize;
          while(at>=0&&unique[at].coordinate>=coordinate)winding+=unique[at--].orientation;
          p[axis]=k;if(winding!==0)votes[index(p)]++;
        }
      }
      if((j&15)===15){throwIfAborted?.(signal);await yieldToBrowser?.();}
    }
  }
  let ambiguous=0,changed=0,winding=null;
  for(let i=0;i<mask.length;i++){
    let inside=votes[i]>=2;
    if(votes[i]===1||votes[i]===2){
      ambiguous++;
      if(!triangles)throw new Error('Ambiguous SDF sign requires the complete oriented surface');
      winding ||= geometryWindingClassifier(triangles);
      const p=[i%grid.x,Math.floor(i/grid.x)%grid.y,Math.floor(i/(grid.x*grid.y))]
        .map((v,a)=>metrics.origin[axes[a]]+(v+.5)*metrics.cellSize);
      const resolved=winding.inside(p);changed+=Number(resolved!==inside);inside=resolved;
      if((ambiguous&63)===0){throwIfAborted?.(signal);await yieldToBrowser?.();}
    }
    mask[i]=inside?0:1;
  }
  return {method:'three-axis-oriented-crossing',ambiguousCells:ambiguous,mergedCoincidentCrossings:mergedCrossings,
    ambiguityResolution:'full-surface-solid-angle-threshold',changedAmbiguousCells:changed};
}
