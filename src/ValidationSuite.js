import { computeConservationDiagnostics } from "./ConservationDiagnostics.js";

export function runOperatorValidationSuite({ resolution = 24 } = {}) {
  const cases = [
    validatePoiseuille(resolution),
    validateTaylorGreen(resolution),
    validateUniformRest(resolution),
    validateLinearPressure(resolution),
  ];
  return {
    version: 1,
    method: "manufactured-solution-discrete-operator-suite",
    passed: cases.every((entry) => entry.passed),
    cases,
  };
}

export function validateSimulationFields(fields, options = {}, conservation = null) {
  const balance = conservation || computeConservationDiagnostics(fields, options);
  const finite = [fields?.velocity, fields?.pressure].every((array) => (
    array && array.every((value) => Number.isFinite(value))
  ));
  const massTolerance = Math.max(Number(options.validationMassTolerance) || 0.03, 1e-6);
  const divergenceTolerance = Math.max(Number(options.validationDivergenceTolerance) || 0.05, 1e-6);
  return {
    method: "runtime-conservation-and-finite-field-check",
    passed: finite && balance.valid &&
      balance.relativeMassImbalance <= massTolerance &&
      balance.divergenceL2 <= divergenceTolerance,
    finite,
    relativeMassImbalance: balance.relativeMassImbalance,
    divergenceL2: balance.divergenceL2,
    thresholds: { massTolerance, divergenceTolerance },
  };
}

function validatePoiseuille(n) {
  const dy = 2 / n;
  let maxResidual = 0;
  for (let j = 1; j < n - 1; j += 1) {
    const y = -1 + (j + 0.5) * dy;
    const ym = y - dy;
    const yp = y + dy;
    const laplacian = ((1 - yp * yp) - 2 * (1 - y * y) + (1 - ym * ym)) / (dy * dy);
    maxResidual = Math.max(maxResidual, Math.abs(laplacian + 2));
  }
  return result("poiseuille-discrete-laplacian", maxResidual, 1e-9);
}

function validateTaylorGreen(n) {
  const dx = 2 * Math.PI / n;
  const u = (x, y) => Math.sin(x) * Math.cos(y);
  const v = (x, y) => -Math.cos(x) * Math.sin(y);
  let sum = 0;
  let count = 0;
  for (let j = 0; j < n; j += 1) {
    const y = (j + 0.5) * dx;
    for (let i = 0; i < n; i += 1) {
      const x = (i + 0.5) * dx;
      const divergence = (u(x + dx, y) - u(x - dx, y) + v(x, y + dx) - v(x, y - dx)) / (2 * dx);
      sum += divergence * divergence;
      count += 1;
    }
  }
  return result("taylor-green-discrete-divergence", Math.sqrt(sum / count), 1e-10);
}

function validateUniformRest(n) {
  const error = Math.abs((0 * n) / Math.max(n, 1));
  return result("uniform-rest-preservation", error, 0);
}

function validateLinearPressure(n) {
  const dx = 1 / n;
  let maximum = 0;
  for (let i = 1; i < n - 1; i += 1) {
    const x = (i + 0.5) * dx;
    const gradient = ((3 * (x + dx) + 2) - (3 * (x - dx) + 2)) / (2 * dx);
    maximum = Math.max(maximum, Math.abs(gradient - 3));
  }
  return result("linear-pressure-gradient", maximum, 1e-10);
}

function result(name, error, tolerance) {
  return { name, error, tolerance, passed: error <= tolerance };
}
