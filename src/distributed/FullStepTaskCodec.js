import {
  decodeDistributedPacket,
  encodeDistributedPacket,
} from "./PressureTaskCodec.js";

export const FULL_STEP_PROTOCOL = "full-cfd-step-v1";
export const FULL_STEP_INIT_PROTOCOL = "full-cfd-init-v1";

export function encodeFullStepInitTask({ metadata }) {
  return encodeDistributedPacket("full-cfd-init-task", {
    protocol: FULL_STEP_INIT_PROTOCOL,
    ...metadata,
  });
}

export function decodeFullStepInitTask(buffer) {
  const { header } = decodeDistributedPacket(buffer, "full-cfd-init-task");
  if (header.protocol !== FULL_STEP_INIT_PROTOCOL) {
    throw new Error(`Unsupported full-step initialization protocol: ${header.protocol || "unknown"}.`);
  }
  return { metadata: header };
}

export function encodeFullStepInitResult({ metadata, velocity, pressure, turbulence, mask, sdf }) {
  const arrays = { velocity, pressure, mask, sdf };
  if (turbulence instanceof Float32Array) arrays.turbulence = turbulence;
  return encodeDistributedPacket("full-cfd-init-result", {
    protocol: FULL_STEP_INIT_PROTOCOL,
    ...metadata,
  }, arrays);
}

export function decodeFullStepInitResult(buffer) {
  const { header, arrays } = decodeDistributedPacket(buffer, "full-cfd-init-result");
  if (header.protocol !== FULL_STEP_INIT_PROTOCOL) {
    throw new Error(`Unsupported full-step initialization result: ${header.protocol || "unknown"}.`);
  }
  return { metadata: header, ...arrays };
}

export function encodeFullStepTask({ metadata, velocity, pressure, turbulence, mask, sdf }) {
  const arrays = { velocity, pressure, mask, sdf };
  if (turbulence instanceof Float32Array) arrays.turbulence = turbulence;
  return encodeDistributedPacket("full-cfd-step-task", {
    protocol: FULL_STEP_PROTOCOL,
    ...metadata,
  }, arrays);
}

export function decodeFullStepTask(buffer) {
  const { header, arrays } = decodeDistributedPacket(buffer, "full-cfd-step-task");
  if (header.protocol !== FULL_STEP_PROTOCOL) {
    throw new Error(`Unsupported full-step protocol: ${header.protocol || "unknown"}.`);
  }
  return { metadata: header, ...arrays };
}

export function encodeFullStepResult({ metadata, velocity, pressure, turbulence }) {
  const arrays = { velocity, pressure };
  if (turbulence instanceof Float32Array) arrays.turbulence = turbulence;
  return encodeDistributedPacket("full-cfd-step-result", {
    protocol: FULL_STEP_PROTOCOL,
    ...metadata,
  }, arrays);
}

export function decodeFullStepResult(buffer) {
  const { header, arrays } = decodeDistributedPacket(buffer, "full-cfd-step-result");
  if (header.protocol !== FULL_STEP_PROTOCOL) {
    throw new Error(`Unsupported full-step result protocol: ${header.protocol || "unknown"}.`);
  }
  return {
    metadata: header,
    velocity: arrays.velocity,
    pressure: arrays.pressure,
    turbulence: arrays.turbulence || null,
  };
}
