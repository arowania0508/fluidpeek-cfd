// Block predictors only read their own snapshot/halos. Interleave their
// independent kernel stages to avoid flipping whole-arena resource usages
// through every stage separately for every block.
export function createAmrPredictorBatch(device) {
  const blocks = [];
  let submitted = false;
  return {
    encoderForBlock() {
      if (submitted) throw new Error('AMR predictor batch was already submitted.');
      const stages = []; blocks.push(stages);
      return {beginComputePass(descriptor) {
        const commands = [], stage = {descriptor, commands}; stages.push(stage);
        return {
          setPipeline(...args) { commands.push(['setPipeline', args]); },
          setBindGroup(...args) { commands.push(['setBindGroup', args]); },
          dispatchWorkgroups(...args) { commands.push(['dispatchWorkgroups', args]); },
          end() {},
        };
      }};
    },
    submit() {
      if (submitted) throw new Error('AMR predictor batch was already submitted.');
      submitted = true;
      const encoder = device.createCommandEncoder({label:'AMR stage-batched predictors'});
      const count = blocks.reduce((maximum, block) => Math.max(maximum, block.length), 0);
      for (let stage = 0; stage < count; stage++) for (const block of blocks) {
        if (!block[stage]) continue;
        const pass = encoder.beginComputePass(block[stage].descriptor);
        for (const [method, args] of block[stage].commands) pass[method](...args);
        pass.end();
      }
      device.queue.submit([encoder.finish()]);
    },
  };
}
