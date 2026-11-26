const DEFAULT_MODE_COUNT = 12;
const BOUNDARY_PLANES = Object.freeze([
  { name: "xMin", axis: "x", side: 0 },
  { name: "xMax", axis: "x", side: 1 },
  { name: "yMin", axis: "y", side: 0 },
  { name: "yMax", axis: "y", side: 1 },
  { name: "zMin", axis: "z", side: 0 },
  { name: "zMax", axis: "z", side: 1 },
]);

export function createBoundarySpectralPayload(fields, {
  modeCount = DEFAULT_MODE_COUNT,
  includePressure = true,
} = {}) {
  const { grid, velocity, pressure } = fields || {};
  if (!grid || !velocity) {
    return emptyPayload("missing-fields");
  }

  const modes = buildLowFrequencyModes(modeCount);
  return {
    method: "boundary-spectral-dft",
    version: 1,
    grid: { ...grid },
    step: fields.step ?? 0,
    time: fields.time ?? 0,
    modeCount: modes.length,
    fields: includePressure && pressure ? ["u", "v", "w", "p"] : ["u", "v", "w"],
    planes: BOUNDARY_PLANES.map((plane) => encodePlane({
      plane,
      grid,
      velocity,
      pressure: includePressure ? pressure : null,
      modes,
    })),
  };
}

export function estimatePayloadBytes(payload) {
  if (!payload || payload.valid === false) return 0;
  return new TextEncoder().encode(JSON.stringify(payload)).byteLength;
}

function encodePlane({ plane, grid, velocity, pressure, modes }) {
  const samples = samplePlane({ plane, grid, velocity, pressure });
  const coefficients = {};
  for (const field of Object.keys(samples.values)) {
    coefficients[field] = encodeScalarModes(samples.values[field], samples.width, samples.height, modes);
  }
  return {
    name: plane.name,
    axis: plane.axis,
    side: plane.side,
    width: samples.width,
    height: samples.height,
    modes: modes.map(([kx, ky]) => ({ kx, ky })),
    coefficients,
  };
}

function samplePlane({ plane, grid, velocity, pressure }) {
  const width = plane.axis === "x" ? grid.y : grid.x;
  const height = plane.axis === "z" ? grid.y : grid.z;
  const values = {
    u: new Float32Array(width * height),
    v: new Float32Array(width * height),
    w: new Float32Array(width * height),
  };
  if (pressure) values.p = new Float32Array(width * height);

  for (let b = 0; b < height; b += 1) {
    for (let a = 0; a < width; a += 1) {
      const { i, j, k } = planeIndex(plane, grid, a, b);
      const id = i + grid.x * (j + grid.y * k);
      const offset = id * 4;
      const sample = a + width * b;
      values.u[sample] = velocity[offset + 0] || 0;
      values.v[sample] = velocity[offset + 1] || 0;
      values.w[sample] = velocity[offset + 2] || 0;
      if (pressure) values.p[sample] = pressure[id] || 0;
    }
  }

  return { width, height, values };
}

function planeIndex(plane, grid, a, b) {
  if (plane.axis === "x") {
    return {
      i: plane.side === 0 ? 0 : grid.x - 1,
      j: a,
      k: b,
    };
  }
  if (plane.axis === "y") {
    return {
      i: a,
      j: plane.side === 0 ? 0 : grid.y - 1,
      k: b,
    };
  }
  return {
    i: a,
    j: b,
    k: plane.side === 0 ? 0 : grid.z - 1,
  };
}

function encodeScalarModes(values, width, height, modes) {
  const count = Math.max(1, width * height);
  const result = [];
  for (const [kx, ky] of modes) {
    let re = 0;
    let im = 0;
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const value = values[x + width * y];
        const phase = -2 * Math.PI * ((kx * x) / width + (ky * y) / height);
        re += value * Math.cos(phase);
        im += value * Math.sin(phase);
      }
    }
    result.push({
      kx,
      ky,
      re: re / count,
      im: im / count,
    });
  }
  return result;
}

function buildLowFrequencyModes(modeCount) {
  const target = Math.max(1, Math.floor(modeCount || DEFAULT_MODE_COUNT));
  const modes = [[0, 0]];
  for (let radius = 1; modes.length < target; radius += 1) {
    for (let kx = -radius; kx <= radius && modes.length < target; kx += 1) {
      for (let ky = -radius; ky <= radius && modes.length < target; ky += 1) {
        if (Math.max(Math.abs(kx), Math.abs(ky)) !== radius) continue;
        modes.push([kx, ky]);
      }
    }
  }
  return modes;
}

function emptyPayload(reason) {
  return {
    method: "boundary-spectral-dft",
    version: 1,
    valid: false,
    reason,
    planes: [],
  };
}
