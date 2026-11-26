import * as THREE from "three";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";

export async function parseGeometryFile(file) {
  const extension = file.name.split(".").pop()?.toLowerCase();
  if (extension === "stl") {
    const geometry = new STLLoader().parse(await file.arrayBuffer());
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    return {
      object: new THREE.Mesh(geometry, defaultGeometryMaterial()),
      format: "stl",
      name: file.name,
    };
  }

  if (extension === "obj") {
    const object = new OBJLoader().parse(await file.text());
    object.traverse((node) => {
      if (node.isMesh) {
        node.geometry.computeVertexNormals();
        node.geometry.computeBoundingBox();
        node.geometry.computeBoundingSphere();
        node.material = defaultGeometryMaterial();
      }
    });
    return {
      object,
      format: "obj",
      name: file.name,
    };
  }

  throw new Error("Only STL and OBJ files are supported.");
}

export function summarizeGeometryObject(object) {
  const box = new THREE.Box3().setFromObject(object);
  const size = box.getSize(new THREE.Vector3());
  let meshes = 0;
  let vertices = 0;
  let triangles = 0;

  object.traverse((node) => {
    if (!node.isMesh || !node.geometry?.attributes?.position) return;
    meshes += 1;
    const position = node.geometry.getAttribute("position");
    const index = node.geometry.index;
    vertices += position.count;
    triangles += index ? Math.floor(index.count / 3) : Math.floor(position.count / 3);
  });

  return {
    meshes,
    vertices,
    triangles,
    bounds: {
      min: box.min.toArray(),
      max: box.max.toArray(),
      size: size.toArray(),
    },
    projectedArea: {
      x: Math.max(size.y * size.z, 1e-6),
      y: Math.max(size.x * size.z, 1e-6),
      z: Math.max(size.x * size.y, 1e-6),
    },
  };
}

function defaultGeometryMaterial() {
  return new THREE.MeshStandardMaterial({
    color: 0xd4e9ff,
    roughness: 0.48,
    metalness: 0.05,
    transparent: true,
    opacity: 0.62,
    side: THREE.DoubleSide,
  });
}
