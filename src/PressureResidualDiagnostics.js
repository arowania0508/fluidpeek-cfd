// Observation only: never changes a pressure threshold or solver decision.
export function describePressureResidual({initialResidualL2,finalResidualL2,absoluteTolerance,relativeTolerance,iterations=0,iterationBudget=0,failed=false,active=false}){
  const finite=[initialResidualL2,finalResidualL2,absoluteTolerance,relativeTolerance].every(v=>Number.isFinite(v)&&v>=0);
  const absolutePassed=finite&&finalResidualL2<=absoluteTolerance;
  const relativePassed=finite&&finalResidualL2<=relativeTolerance*initialResidualL2;
  const ratio=initialResidualL2>0?finalResidualL2/initialResidualL2:finalResidualL2===0?0:null;
  const stopReason=!finite?'nonfinite-diagnostic':failed?'breakdown':absolutePassed&&relativePassed?'absolute-and-relative':absolutePassed?'absolute-only':relativePassed?'relative-only':iterations>=iterationBudget?'iteration-limit':active?'active':'not-converged';
  return {initialResidualL2,finalResidualL2,relativeReduction:ratio,absoluteTolerance,relativeTolerance,relativeAbsoluteThreshold:relativeTolerance*initialResidualL2,appliedThreshold:Math.max(absoluteTolerance,relativeTolerance*initialResidualL2),absolutePassed,relativePassed,iterations,iterationBudget,stopReason};
}

// The physical equation uses ||b|| as its reference, not a PCG initial residual.
// This is an accuracy audit, not an additional solver stopping decision.
export function describePhysicalPressureResidual({referenceRhsL2,finalResidualL2,absoluteTolerance,relativeTolerance}){
  const d=describePressureResidual({initialResidualL2:referenceRhsL2,finalResidualL2,absoluteTolerance,relativeTolerance});
  return {referenceRhsL2,finalResidualL2,relativeToRhs:d.relativeReduction,absoluteTolerance,relativeTolerance,absolutePassed:d.absolutePassed,relativePassed:d.relativePassed,acceptanceReason:d.stopReason,reference:'full physical RHS RMS; not the last PCG pass initial residual'};
}
