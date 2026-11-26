export function relativeVelocityFieldChange(previous, current) {
  if (!(previous instanceof Float32Array) || !(current instanceof Float32Array) || previous.length !== current.length) {
    return null;
  }
  let differenceSquared = 0;
  let referenceSquared = 0;
  for (let index = 0; index < current.length; index += 4) {
    for (let component = 0; component < 3; component += 1) {
      const value = Number(current[index + component]) || 0;
      const prior = Number(previous[index + component]) || 0;
      const difference = value - prior;
      differenceSquared += difference * difference;
      referenceSquared += value * value;
    }
  }
  return Math.sqrt(differenceSquared / Math.max(referenceSquared, 1e-20));
}
