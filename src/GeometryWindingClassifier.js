import {geometryTriangleBvh} from './GeometryTriangleBvh.js';

const cache=new WeakMap();
const threshold=2*Math.PI;
export function geometryWindingClassifier(triangles){
  let classifier=cache.get(triangles);
  if(!classifier){classifier=new GeometryWindingClassifier(triangles);cache.set(triangles,classifier);}
  return classifier;
}

export function triangleSolidAngle(t,p){
  const ax=t.a.x-p[0],ay=t.a.y-p[1],az=t.a.z-p[2];
  const bx=t.b.x-p[0],by=t.b.y-p[1],bz=t.b.z-p[2];
  const cx=t.c.x-p[0],cy=t.c.y-p[1],cz=t.c.z-p[2];
  const a=Math.hypot(ax,ay,az),b=Math.hypot(bx,by,bz),c=Math.hypot(cx,cy,cz);
  return 2*Math.atan2(ax*(by*cz-bz*cy)+ay*(bz*cx-bx*cz)+az*(bx*cy-by*cx),
    a*b*c+(ax*bx+ay*by+az*bz)*c+(bx*cx+by*cy+bz*cz)*a+(cx*ax+cy*ay+cz*az)*b);
}

// Ambiguous ray signs use a bounded solid-angle threshold. A subtree estimate
// is bounded using |DF(r)| <= 2/|r|^3 for F(r)=r/|r|^3, and |angle|<=area/d^2.
// Refine until the complete interval is on one side of 2*pi; uncertain leaves
// use exact triangle angles. No approximate sign or simplified surface is used.
export class GeometryWindingClassifier{
  constructor(triangles){
    this.tree=geometryTriangleBvh(triangles);this.areas=new Float64Array(this.tree.nodes.length);
    this.vectorAreas=new Float64Array(this.tree.nodes.length*3);
    for(let id=this.tree.nodes.length-1;id>=0;id--){
      const node=this.tree.nodes[id];let area=0;
      if(node.leaf)for(let j=node.start;j<node.end;j++){
        const t=triangles[this.tree.order[j]],a=t.a,b=t.b,c=t.c;
        const x=b.x-a.x,y=b.y-a.y,z=b.z-a.z,u=c.x-a.x,v=c.y-a.y,w=c.z-a.z;
        const normal=[.5*(y*w-z*v),.5*(z*u-x*w),.5*(x*v-y*u)];
        area+=Math.hypot(...normal);
        for(let a=0;a<3;a++)this.vectorAreas[id*3+a]+=normal[a];
      }
      else{
        const right=this.tree.nodes[id+1].skip;area=this.areas[id+1]+this.areas[right];
        for(let a=0;a<3;a++)this.vectorAreas[id*3+a]=this.vectorAreas[(id+1)*3+a]+this.vectorAreas[right*3+a];
      }
      this.areas[id]=area;
    }
    this.points=new Map();this.triangleTests=0;this.queries=0;this.cacheHits=0;
  }

  inside(p){
    const key=p.join(',');
    if(this.points.has(key)){this.cacheHits++;return this.points.get(key);}
    this.queries++;
    const heap=[];let pending=0,pendingCompensation=0,boundArithmetic=0,infinite=0,sum=0,compensation=0,exact=0,exactCompensation=0,exactAbs=0;
    const accumulate=value=>{const adjusted=value-compensation,next=sum+adjusted;compensation=(next-sum)-adjusted;sum=next;};
    const accumulateBound=value=>{const adjusted=value-pendingCompensation,next=pending+adjusted;
      pendingCompensation=(next-pending)-adjusted;pending=next;boundArithmetic+=Math.abs(value);};
    const add=id=>{
      const node=this.tree.nodes[id];
      let distance2=0,radius2=0,length2=0,dot=0;
      for(let a=0;a<3;a++){
        distance2+=Math.max(node.min[a]-p[a],0,p[a]-node.max[a])**2;
        const radius=(node.max[a]-node.min[a])*.5,r=node.min[a]+radius-p[a];
        radius2+=radius*radius;length2+=r*r;dot+=this.vectorAreas[id*3+a]*r;
      }
      let value=0,bound=Infinity;
      if(distance2>0){
        const estimate=dot/(length2*Math.sqrt(length2)),error=2*this.areas[id]*Math.sqrt(radius2)/(distance2*Math.sqrt(distance2));
        const absolute=this.areas[id]/distance2,lo=Math.max(-absolute,estimate-error),hi=Math.min(absolute,estimate+error);
        value=(lo+hi)*.5;bound=Math.max(0,(hi-lo)*.5);
      }
      accumulate(value);
      if(bound===0)return;
      if(Number.isFinite(bound))accumulateBound(bound);else infinite++;
      const item={id,bound,value};let k=heap.length;heap.push(item);
      while(k>0){const parent=(k-1)>>1;if(heap[parent].bound>=bound)break;heap[k]=heap[parent];k=parent;}heap[k]=item;
    };
    const take=()=>{
      const top=heap[0],last=heap.pop();
      if(heap.length){let k=0;while(k*2+1<heap.length){let child=k*2+1;if(child+1<heap.length&&heap[child+1].bound>heap[child].bound)child++;
        if(last.bound>=heap[child].bound)break;heap[k]=heap[child];k=child;}heap[k]=last;}
      if(Number.isFinite(top.bound))accumulateBound(-top.bound);else infinite--;
      accumulate(-top.value);
      return top.id;
    };
    if(this.tree.nodes.length)add(0);
    let inside=false;
    while(heap.length){
      const id=take(),node=this.tree.nodes[id];
      if(node.leaf)for(let j=node.start;j<node.end;j++){
        const angle=triangleSolidAngle(this.tree.triangles[this.tree.order[j]],p),adjusted=angle-exactCompensation,next=exact+adjusted;
        exactCompensation=(next-exact)-adjusted;exact=next;exactAbs+=Math.abs(angle);
        accumulate(angle);this.triangleTests++;
      }
      else{add(id+1);add(this.tree.nodes[id+1].skip);}
      // Include all bound arithmetic, not just the remaining sum: removing a
      // very large near-surface bound must not erase smaller pending bounds.
      const margin=1e-9*Math.max(1,Math.abs(sum),boundArithmetic,exactAbs);
      if(!infinite&&Math.abs(sum)-Math.max(0,pending)>threshold+margin){inside=true;break;}
      if(!infinite&&Math.abs(sum)+Math.max(0,pending)<threshold-margin){inside=false;break;}
      if(!heap.length)inside=Math.abs(exact)>threshold;
    }
    if(this.points.size>=100000)this.points.clear();
    this.points.set(key,inside);return inside;
  }
}
