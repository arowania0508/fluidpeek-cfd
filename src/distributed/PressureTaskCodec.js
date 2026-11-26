const MAGIC = "FPCFD001";
const PREFIX_BYTES = 16;
const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

function align4(value) {
  return Math.ceil(value / 4) * 4;
}

function asFloat32(value, name) {
  if (value instanceof Float32Array) return value;
  if (ArrayBuffer.isView(value)) {
    return new Float32Array(value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength));
  }
  if (Array.isArray(value)) return Float32Array.from(value);
  throw new Error(`${name} must be a Float32Array.`);
}

export function encodeDistributedPacket(kind, metadata, arrays = {}) {
  const normalizedArrays = Object.entries(arrays).map(([name, value]) => {
    const array = asFloat32(value, name);
    return { name, array, length: array.length, byteLength: array.byteLength };
  });
  const header = {
    version: 1,
    kind,
    ...metadata,
    arrays: normalizedArrays.map(({ name, length }) => ({ name, type: "f32", length })),
  };
  const headerBytes = textEncoder.encode(JSON.stringify(header));
  const paddedHeaderBytes = align4(headerBytes.length);
  const payloadBytes = normalizedArrays.reduce((sum, item) => sum + item.byteLength, 0);
  const packet = new ArrayBuffer(PREFIX_BYTES + paddedHeaderBytes + payloadBytes);
  const bytes = new Uint8Array(packet);
  bytes.set(textEncoder.encode(MAGIC), 0);
  const view = new DataView(packet);
  view.setUint32(8, headerBytes.length, true);
  view.setUint32(12, paddedHeaderBytes, true);
  bytes.set(headerBytes, PREFIX_BYTES);
  let offset = PREFIX_BYTES + paddedHeaderBytes;
  for (const item of normalizedArrays) {
    bytes.set(new Uint8Array(item.array.buffer, item.array.byteOffset, item.array.byteLength), offset);
    offset += item.byteLength;
  }
  return packet;
}

export function decodeDistributedPacket(buffer, expectedKind) {
  const packet = buffer instanceof ArrayBuffer
    ? buffer
    : buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
  if (packet.byteLength < PREFIX_BYTES) throw new Error("Distributed CFD packet is truncated.");
  const bytes = new Uint8Array(packet);
  const magic = textDecoder.decode(bytes.subarray(0, 8));
  if (magic !== MAGIC) throw new Error("Distributed CFD packet magic is invalid.");
  const view = new DataView(packet);
  const headerLength = view.getUint32(8, true);
  const paddedHeaderLength = view.getUint32(12, true);
  if (headerLength <= 0 || paddedHeaderLength < headerLength || PREFIX_BYTES + paddedHeaderLength > packet.byteLength) {
    throw new Error("Distributed CFD packet header is invalid.");
  }
  const header = JSON.parse(textDecoder.decode(bytes.subarray(PREFIX_BYTES, PREFIX_BYTES + headerLength)));
  if (header.version !== 1 || header.kind !== expectedKind || !Array.isArray(header.arrays)) {
    throw new Error(`Unexpected distributed CFD packet kind: ${header.kind || "unknown"}.`);
  }
  const arrays = {};
  let offset = PREFIX_BYTES + paddedHeaderLength;
  for (const item of header.arrays) {
    const length = Math.max(0, Math.floor(Number(item.length) || 0));
    const byteLength = length * Float32Array.BYTES_PER_ELEMENT;
    if (item.type !== "f32" || offset + byteLength > packet.byteLength) {
      throw new Error(`Distributed CFD array ${item.name || "unknown"} is invalid.`);
    }
    arrays[item.name] = new Float32Array(packet.slice(offset, offset + byteLength));
    offset += byteLength;
  }
  if (offset !== packet.byteLength) throw new Error("Distributed CFD packet contains trailing bytes.");
  return { header, arrays };
}

export function encodePressureTask({ metadata, pressure, divergence, mask, sdf }) {
  return encodeDistributedPacket("pressure-jacobi-task", metadata, { pressure, divergence, mask, sdf });
}

export function decodePressureTask(buffer) {
  const { header, arrays } = decodeDistributedPacket(buffer, "pressure-jacobi-task");
  return { metadata: header, ...arrays };
}

export function encodePressureResult({ metadata, pressure }) {
  return encodeDistributedPacket("pressure-jacobi-result", metadata, { pressure });
}

export function decodePressureResult(buffer) {
  const { header, arrays } = decodeDistributedPacket(buffer, "pressure-jacobi-result");
  return { metadata: header, pressure: arrays.pressure };
}

async function transformBuffer(buffer, stream) {
  const source = new Blob([buffer]).stream();
  return new Response(source.pipeThrough(stream)).arrayBuffer();
}

export async function compressDistributedBuffer(buffer) {
  if (typeof CompressionStream !== "function") return { buffer, encoding: "identity" };
  return { buffer: await transformBuffer(buffer, new CompressionStream("gzip")), encoding: "gzip" };
}

export async function decompressDistributedBuffer(buffer, encoding = "identity") {
  if (encoding === "identity") return buffer;
  if (encoding !== "gzip" || typeof DecompressionStream !== "function") {
    throw new Error(`Unsupported distributed CFD encoding: ${encoding}.`);
  }
  return transformBuffer(buffer, new DecompressionStream("gzip"));
}
