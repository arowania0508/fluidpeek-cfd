import {
  createBoundarySpectralPayload,
  estimatePayloadBytes,
} from "./BoundarySpectralCodec.js";

export class DistributedBoundarySession {
  constructor({
    enabled = false,
    transport = "boundary-spectral",
    modeCount = 12,
    coordinatorUrl = "",
  } = {}) {
    this.enabled = !!enabled;
    this.transport = transport;
    this.modeCount = modeCount;
    this.coordinatorUrl = coordinatorUrl;
    this.lastExchange = null;
  }

  configure({
    enabled = this.enabled,
    transport = this.transport,
    modeCount = this.modeCount,
    coordinatorUrl = this.coordinatorUrl,
  } = {}) {
    this.enabled = !!enabled;
    this.transport = transport;
    this.modeCount = modeCount;
    this.coordinatorUrl = coordinatorUrl;
    if (!this.enabled) this.lastExchange = null;
  }

  prepareBoundaryExchange(fields) {
    if (!this.enabled) {
      this.lastExchange = {
        enabled: false,
        shared: false,
        reason: "distributed-opt-in-disabled",
      };
      return this.lastExchange;
    }

    const payload = createBoundarySpectralPayload(fields, {
      modeCount: this.modeCount,
      includePressure: true,
    });
    this.lastExchange = {
      enabled: true,
      shared: false,
      reason: this.coordinatorUrl ? "coordinator-send-not-enabled" : "no-coordinator-url",
      transport: this.transport,
      method: payload.method,
      step: payload.step,
      time: payload.time,
      planeCount: payload.planes?.length || 0,
      modeCount: payload.modeCount || 0,
      estimatedBytes: estimatePayloadBytes(payload),
      payload,
    };
    return this.lastExchange;
  }

  summary() {
    return this.lastExchange || {
      enabled: this.enabled,
      shared: false,
      transport: this.transport,
      reason: this.enabled ? "not-prepared" : "distributed-opt-in-disabled",
    };
  }
}
