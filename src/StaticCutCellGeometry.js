const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const sub=(a,b)=>a.map((v,i)=>v-b[i]);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const add=(a,b)=>a.map((v,i)=>v+b[i]);
const scale=(a,s)=>a.map(v=>v*s);
const axes=['x','y','z'];

function polygonArea(points){
  let vector=[0,0,0],moment=[0,0,0],area=0;
  for(let i=1;i+1<points.length;i++){
    const a=cross(sub(points[i],points[0]),sub(points[i+1],points[0])),s=Math.hypot(...a)/2;
    vector=add(vector,scale(a,.5));area+=s;
    moment=add(moment,scale(add(add(points[0],points[i]),points[i+1]),s/3));
  }
  return {area,normalArea:vector,centroid:area?scale(moment,1/area):[0,0,0]};
}
function clipPolygon(points,n,d,tolerance){
  const result=[],cuts=[];
  for(let i=0;i<points.length;i++){
    const a=points[i],b=points[(i+1)%points.length],da=dot(n,a)-d,db=dot(n,b)-d;
    if(da<=tolerance)result.push(a);
    if((da>tolerance&&db< -tolerance)||(da< -tolerance&&db>tolerance)){
      const p=add(a,scale(sub(b,a),da/(da-db)));result.push(p);cuts.push(p);
    }
    if(Math.abs(da)<=tolerance)cuts.push(a);
  }
  return {points:result,cuts};
}
function clipPolyhedron(faces,n,d,tag,tolerance){
  const result=[],cuts=[];
  for(const face of faces){
    const q=clipPolygon(face.points,n,d,tolerance);cuts.push(...q.cuts);
    if(q.points.length>=3&&polygonArea(q.points).area>tolerance*tolerance)result.push({...face,points:q.points});
  }
  const unique=[];
  for(const p of cuts)if(!unique.some(q=>Math.hypot(...sub(p,q))<=tolerance*4))unique.push(p);
  if(unique.length>=3){
    const center=scale(unique.reduce(add,[0,0,0]),1/unique.length);
    const reference=Math.abs(n[0])<.8?[1,0,0]:[0,1,0],u0=cross(reference,n),u=scale(u0,1/Math.hypot(...u0)),v=cross(n,u);
    unique.sort((a,b)=>Math.atan2(dot(sub(a,center),v),dot(sub(a,center),u))-Math.atan2(dot(sub(b,center),v),dot(sub(b,center),u)));
    // An already coincident face is not an additional cap.
    if(!result.some(f=>f.points.every(p=>Math.abs(dot(n,p)-d)<=tolerance)))result.push({points:unique,tag});
  }
  return result;
}
function boxFaces(min,h){
  const p=Array.from({length:8},(_,i)=>min.map((v,a)=>v+((i>>a)&1)*h));
  return [[0,4,6,2],[1,3,7,5],[0,1,5,4],[2,6,7,3],[0,2,3,1],[4,5,7,6]]
    .map((ids,i)=>({points:ids.map(id=>p[id]),tag:{axis:Math.floor(i/2),sign:i%2?1:-1,kind:'cartesian'}}));
}
function volumeMoment(faces,origin){
  let volume=0,moment=[0,0,0];
  for(const f of faces)for(let i=1;i+1<f.points.length;i++){
    const p=[f.points[0],f.points[i],f.points[i+1]].map(v=>sub(v,origin));
    const v=dot(p[0],cross(p[1],p[2]))/6;volume+=v;
    moment=add(moment,scale(add(add(p[0],p[1]),p[2]),v/4));
  }
  return {volume,centroid:volume?add(origin,scale(moment,1/volume)):origin};
}

// Static convex polyhedral solid. All metrics derive from the same triangle
// planes; no center-sign deletion, smooth aperture, or volume inflation.
export class StaticCutCellGeometry {
  constructor(planes,{revision=1,tolerance=1e-11}={}){
    if(!planes.length)throw new Error('Cut-cell geometry needs a closed convex solid');
    this.planes=Object.freeze(planes.map(p=>{
      const length=Math.hypot(...p.normal);
      if(!(length>0)||!Number.isFinite(length)||!Number.isFinite(p.distance))throw new Error('Invalid cut-cell plane');
      return Object.freeze({normal:Object.freeze(p.normal.map(v=>v/length)),distance:p.distance/length});
    }));
    this.revision=revision;this.tolerance=tolerance;this.cache=new Map();this.faceCache=new Map();
  }
  static fromObject(object,options={}){
    object.updateWorldMatrix?.(true,true);
    const triangles=[],vertices=[];
    object.traverse(node=>{
      if(!node.isMesh||!node.geometry?.getAttribute('position'))return;
      const p=node.geometry.getAttribute('position'),index=node.geometry.index,m=node.matrixWorld?.elements;
      for(let i=0;i<(index?.count??p.count);i+=3){
        const t=[0,1,2].map(k=>{
          const j=index?index.getX(i+k):i+k,a=[p.getX(j),p.getY(j),p.getZ(j)];
          if(!a.every(Number.isFinite))throw new Error('Non-finite cut-cell triangle');
          const q=m?[0,1,2].map(d=>m[d]*a[0]+m[4+d]*a[1]+m[8+d]*a[2]+m[12+d]):a;vertices.push(q);return q;
        });triangles.push(t);
        if(triangles.length>(options.maxInputTriangles??200000))throw new Error('Cut-cell input triangle budget exceeded; geometry is not silently decimated');
      }
    });
    if(!vertices.length)throw new Error('Empty cut-cell STL geometry');
    const center=scale(vertices.reduce(add,[0,0,0]),1/vertices.length),planes=[],edgeCounts=new Map();
    const bounds=vertices.reduce((b,p)=>({min:b.min.map((v,a)=>Math.min(v,p[a])),max:b.max.map((v,a)=>Math.max(v,p[a]))}),{min:[Infinity,Infinity,Infinity],max:[-Infinity,-Infinity,-Infinity]});
    const extent=Math.max(...bounds.max.map((v,a)=>v-bounds.min[a]));
    if(!(extent>0))throw new Error('Degenerate cut-cell geometry');
    const epsilon=extent*1e-8,key=p=>p.map(v=>Math.round(v/epsilon)).join(',');
    for(const t of triangles){
      let n=cross(sub(t[1],t[0]),sub(t[2],t[0])),length=Math.hypot(...n);
      if(length<epsilon*epsilon)throw new Error('Degenerate cut-cell triangle');
      n=scale(n,1/length);if(dot(n,sub(center,t[0]))>0)n=scale(n,-1);
      const d=dot(n,t[0]);
      if(!planes.some(p=>dot(p.normal,n)>1-1e-10&&Math.abs(p.distance-d)<epsilon))planes.push({normal:n,distance:d});
      for(let i=0;i<3;i++){
        const pair=[key(t[i]),key(t[(i+1)%3])].sort().join('|');edgeCounts.set(pair,(edgeCounts.get(pair)||0)+1);
      }
    }
    if([...edgeCounts.values()].some(n=>n!==2))throw new Error('Cut-cell prototype requires a watertight manifold STL');
    if(planes.length>512)throw new Error('Convex cut-cell prototype plane budget exceeded');
    for(const plane of planes)if(vertices.some(v=>dot(plane.normal,v)-plane.distance>epsilon))throw new Error('Non-convex or overlapping geometry is not yet supported by the static Cut-cell prototype');
    return new StaticCutCellGeometry(planes,{...options,tolerance:options.tolerance??extent*1e-11});
  }
  cell(min,h){
    const center=min.map(v=>v+h/2),v=h**3;
    let inside=true,touchOnly=false;
    for(const p of this.planes){
      const radius=h*.5*p.normal.reduce((s,n)=>s+Math.abs(n),0),distance=dot(p.normal,center)-p.distance;
      if(distance-radius>this.tolerance)return {volume:v,centroid:center,alpha:1,walls:[]};
      if(distance-radius>=-this.tolerance)touchOnly=true;
      if(distance+radius>this.tolerance)inside=false;
    }
    if(inside)return {volume:0,centroid:center,alpha:0,walls:[]};
    const key=[...min,h].join(',');if(this.cache.has(key))return this.cache.get(key);
    let solid=boxFaces(min,h);
    for(const p of this.planes){solid=clipPolyhedron(solid,p.normal,p.distance,{kind:'wall',normal:p.normal},this.tolerance);if(!solid.length)break;}
    // A coincident boundary polygon has area but no solid volume. It is not a closed polyhedron.
    const moment=touchOnly?{volume:0,centroid:center}:volumeMoment(solid,center),volume=Math.max(0,Math.min(v,v-moment.volume));
    const centroid=volume?scale(sub(scale(center,v),scale(moment.centroid,moment.volume)),1/volume):center;
    const walls=[],seen=new Set();
    for(const face of solid){
      const index=this.planes.findIndex(p=>face.points.every(q=>Math.abs(dot(p.normal,q)-p.distance)<=4*this.tolerance));
      if(index<0||seen.has(index))continue;
      const plane=this.planes[index],radius=h*.5*plane.normal.reduce((s,n)=>s+Math.abs(n),0);
      // A grid-coincident wall belongs to the cell on its fluid side, not both cells.
      if(dot(plane.normal,center)-plane.distance+radius<=this.tolerance)continue;
      const p=polygonArea(face.points);if(p.area<=this.tolerance**2)continue;
      seen.add(index);
      walls.push({area:p.area,normal:scale(plane.normal,-1),normalArea:scale(plane.normal,-p.area),centroid:p.centroid});
    }
    const result={volume,alpha:volume/v,centroid,walls};this.cache.set(key,result);return result;
  }
  face(axis,plane,min,h){
    const key=[axis,plane,...min,h].join(',');if(this.faceCache.has(key))return this.faceCache.get(key);
    const tangents=[0,1,2].filter(a=>a!==axis),center=[...min];center[axis]=plane;
    for(const a of tangents)center[a]+=h/2;
    const points=[[0,0],[1,0],[1,1],[0,1]].map(q=>center.map((v,a)=>a===axis?plane:min[a]+q[tangents.indexOf(a)]*h));
    let solid=points;
    for(const p of this.planes){solid=clipPolygon(solid,p.normal,p.distance,this.tolerance).points;if(!solid.length)break;}
    const covered=polygonArea(solid),area=Math.max(0,h*h-covered.area);
    const centroid=area?scale(sub(scale(center,h*h),scale(covered.centroid,covered.area)),1/area):center;
    const result={area,centroid};this.faceCache.set(key,result);return result;
  }
  invalidate(){this.cache.clear();this.faceCache.clear();this.revision++;}
  isFluidPoint(point){return this.planes.some(p=>dot(p.normal,point)-p.distance>this.tolerance);}
}
