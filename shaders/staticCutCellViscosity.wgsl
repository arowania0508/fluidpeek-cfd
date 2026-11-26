struct Params { counts:vec4<u32>, physics:vec4<f32>, reference:vec4<f32>, origin:vec4<f32> };
struct Cell { offset:u32,count:u32,flags:u32,level:u32,diagonal:f32,inverse:f32,volume:f32,dx:f32 };
struct Edge { neighbor:u32,metadata:u32,weight:f32,area:f32 };
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> cells:array<Cell>;
@group(0) @binding(2) var<storage,read> edges:array<Edge>;
@group(0) @binding(3) var<storage,read> positions:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> gradients:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read> velocity:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> force:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read> exterior:array<vec4<f32>>;
@group(0) @binding(8) var<storage,read> weights:array<f32>;
@group(0) @binding(9) var<storage,read> eddyViscosity:array<f32>;
@group(0) @binding(10) var<storage,read_write> faceForce:array<vec4<f32>>;

@compute @workgroup_size(256)
fn gradient(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  var gx=vec3<f32>(0.0);var gy=gx;var gz=gx;var bound=0.0;
  for(var e=cells[id].offset;e<cells[id].offset+cells[id].count;e++){
    if(edges[e].neighbor==0xffffffffu){continue;}
    let w=vec3<f32>(weights[e*3u],weights[e*3u+1u],weights[e*3u+2u]);
    let du=velocity[edges[e].neighbor].xyz-velocity[id].xyz;
    gx+=w*du.x;gy+=w*du.y;gz+=w*du.z;bound+=2.0*(abs(w.x)+abs(w.y)+abs(w.z));
  }
  gradients[3u*id]=vec4<f32>(gx,bound);gradients[3u*id+1u]=vec4<f32>(gy,eddyViscosity[id]);gradients[3u*id+2u]=vec4<f32>(gz,0.0);
}
@compute @workgroup_size(256)
fn flux(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=gid.x;if(id>=params.counts.x){return;}
  var sum=vec3<f32>(0.0);var rate=0.0;
  for(var e=cells[id].offset;e<cells[id].offset+cells[id].count;e++){
    let edge=edges[e];var f=vec3<f32>(0.0);
    if(edge.neighbor==0xffffffffu){f=exterior[e].xyz;}
    else if(edge.area>0.0){
      let left=min(id,edge.neighbor);let right=max(id,edge.neighbor);let axis=edge.metadata&3u;
      let delta=positions[right].xyz-positions[left].xyz;let distance=delta[axis];
      var gx=0.5*(gradients[3u*left].xyz+gradients[3u*right].xyz);
      var gy=0.5*(gradients[3u*left+1u].xyz+gradients[3u*right+1u].xyz);
      var gz=0.5*(gradients[3u*left+2u].xyz+gradients[3u*right+2u].xyz);
      var tangent=delta;tangent[axis]=0.0;let du=velocity[right].xyz-velocity[left].xyz;
      gx[axis]=(du.x-dot(gx,tangent))/distance;gy[axis]=(du.y-dot(gy,tangent))/distance;gz[axis]=(du.z-dot(gz,tangent))/distance;
      let column=vec3<f32>(gx[axis],gy[axis],gz[axis]);var row=gx;if(axis==1u){row=gy;}if(axis==2u){row=gz;}
      let sign=select(-1.0,1.0,(edge.metadata&4u)!=0u);
      let face=positions[params.counts.x+e].xyz;
      let la=abs(face[axis]-positions[left][axis]);let lb=abs(face[axis]-positions[right][axis]);
      let nua=params.physics.y+gradients[3u*left+1u].w;let nub=params.physics.y+gradients[3u*right+1u].w;
      var nu=params.physics.y;
      if(gradients[3u*left+1u].w>0.0||gradients[3u*right+1u].w>0.0){nu=(la+lb)/(la/nua+lb/nub);}
      f=nu*edge.area*sign*(column+row);
      // SST-2003m omits the isotropic 2*k/3 stress, not the deviatoric
      // correction of the eddy-viscous tensor when a predictor has div(u)!=0.
      f[axis]-=(2.0/3.0)*(nu-params.physics.y)*edge.area*sign*(gx.x+gy.y+gz.z);
      let ls=0.5*(gradients[3u*left].w+gradients[3u*right].w);let ratio=(abs(tangent.x)+abs(tangent.y)+abs(tangent.z))/abs(distance);
      rate+=nu*edge.area*(4.0/abs(distance)+2.0*ls*(1.0+ratio));
    }
    faceForce[e]=vec4<f32>(f,0.0);sum+=f;
  }
  force[id]=vec4<f32>(sum,rate);
}
