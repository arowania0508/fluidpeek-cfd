(function registerFluidProperties(root) {
  const waterTemperature = 20;
  const normalizeFluid = value => value === 'water' ? 'water' : 'air';

  function estimate(fluid, temperatureCelsius = 25) {
    if (normalizeFluid(fluid) === 'water') {
      // Pure liquid water at 20 C and near atmospheric pressure (IAPWS SR6-08).
      const density = 998.2;
      const dynamicViscosity = 1.002e-3;
      return { density, dynamicViscosity, kinematicViscosity: dynamicViscosity / density };
    }
    const temperatureK = Math.max(180, Math.min(380, Number(temperatureCelsius) + 273.15));
    const pressurePa = 101325;
    const gasConstantAir = 287.05;
    const density = pressurePa / (gasConstantAir * temperatureK);
    const referenceTemperature = 273.15;
    const referenceViscosity = 1.716e-5;
    const sutherland = 110.4;
    const dynamicViscosity = referenceViscosity
      * Math.pow(temperatureK / referenceTemperature, 1.5)
      * ((referenceTemperature + sutherland) / (temperatureK + sutherland));
    return { density, dynamicViscosity, kinematicViscosity: dynamicViscosity / Math.max(density, 1e-9) };
  }

  const api = Object.freeze({ normalizeFluid, estimate, waterTemperature });
  root.FluidPeekFluidProperties = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(globalThis);
