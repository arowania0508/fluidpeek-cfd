# FluidPeek CFD

FluidPeek CFD is a browser-side WebGPU solver for incompressible flow around 3D geometry. The library includes STL and OBJ import, signed-distance geometry, immersed boundaries, Cartesian Octree AMR, and surface force integration.

## Numerical method

The fixed Octree AMR path uses explicit diffusion and an AUTO time-step policy that accounts for advection and diffusive stability. Its composite pressure projection uses multigrid-preconditioned conjugate gradients (MG-PCG). The force integrator reports pressure and viscous contributions separately. `src/GeometryAwareFluidSolver.js` provides geometry and field operations. `src/StaticCoupledAdaptiveSolver.js` runs the coupled AMR path from a prepared plan and initialized solver. Shader assets in `shaders/` must retain their relative path to `src/`.

This repository covers local browser execution. Distributed execution requires a separate service. The FluidPeek website and backend are outside the scope of this repository.

## Run the CPU and mock tests

```sh
node --test
```

The tests cover mesh planning, AMR topology and transfer, pressure and flux handling, and convergence metrics. They run without a WebGPU device or the FluidPeek service.

## Load the library in a browser

Install the pinned Three.js dependency with `npm install`. Serve this directory over localhost or HTTPS with a static server. Keep `node_modules`, `src` and `shaders` accessible under that served root. For a page located at the root of the project, add the following import map before loading your module.

```html
<script type="importmap">
{
  "imports": {
    "three": "./node_modules/three/build/three.module.js",
    "three/addons/": "./node_modules/three/examples/jsm/"
  }
}
</script>
```

For the uniform-grid entry point, supply an STL `File` whose size and placement fit the domain. Both the domain and the geometry are in meters in this example.

```js
import { GeometryAwareFluidSolver, createPhysicalCartesianGrid } from './index.js';

export async function advanceStl(file) {
  const { grid, domain } = createPhysicalCartesianGrid({
    domain: { size: [2, 1, 1], center: [0, 0, 0] },
    targetCells: 24_000,
  });
  const solver = new GeometryAwareFluidSolver({ grid, domain });
  try {
    await solver.initialize();
    await solver.loadGeometryFile(file, { unitScale: 1, normalize: false });
    await solver.advanceAsync(1);
    return await solver.readFields();
  } finally {
    solver.fluid.disposeBuffers();
  }
}
```

## Dependencies and licensing

FluidPeek CFD is distributed under the [MIT License](LICENSE). It uses Three.js 0.164.1 and its STLLoader and OBJLoader modules, which are available under the [Three.js MIT license](https://github.com/mrdoob/three.js/blob/r164/LICENSE).
