// Batching of kernel dispatches into one command buffer and compute pass.
//
// Submitting a command buffer per kernel leaves the GPU idle between kernels
// while the CPU encodes and submits the next one. Kernels are instead recorded
// into one open encoder, sharing a compute pass (writes from one dispatch are
// visible to the next), and submitted every MAX_BATCHED_KERNELS kernels or at
// the end of the current task. Any other queue operation, or destroying a
// buffer a recorded kernel may use, must call `flushCommands()` first.

const MAX_BATCHED_KERNELS = 32;

interface CommandBatch {
  encoder: GPUCommandEncoder | null;
  pass: GPUComputePassEncoder | null;
  kernels: number;
  scheduled: boolean;
}

const batches = new WeakMap<GPUDevice, CommandBatch>();

function getBatch(device: GPUDevice): CommandBatch {
  let batch = batches.get(device);
  if (!batch) {
    batch = { encoder: null, pass: null, kernels: 0, scheduled: false };
    batches.set(device, batch);
  }
  return batch;
}

/** The open command encoder, outside any compute pass (for copies, clears). */
export function batchEncoder(device: GPUDevice): GPUCommandEncoder {
  const batch = getBatch(device);
  if (batch.pass) {
    batch.pass.end();
    batch.pass = null;
  }
  return (batch.encoder ??= device.createCommandEncoder());
}

/** The compute pass shared by consecutive kernels on the open encoder. */
export function batchPass(device: GPUDevice): GPUComputePassEncoder {
  const batch = getBatch(device);
  batch.encoder ??= device.createCommandEncoder();
  return (batch.pass ??= batch.encoder.beginComputePass());
}

/** Count a recorded kernel: submit at the limit, or when the task ends. */
export function kernelRecorded(device: GPUDevice): void {
  const batch = getBatch(device);
  if (++batch.kernels >= MAX_BATCHED_KERNELS) {
    flushCommands(device);
  } else if (!batch.scheduled) {
    batch.scheduled = true;
    queueMicrotask(() => {
      batch.scheduled = false;
      flushCommands(device);
    });
  }
}

/** Submit any recorded commands, keeping queue order for what follows. */
export function flushCommands(device: GPUDevice): void {
  const batch = batches.get(device);
  if (!batch?.encoder) return;
  if (batch.pass) {
    batch.pass.end();
    batch.pass = null;
  }
  const encoder = batch.encoder;
  batch.encoder = null;
  batch.kernels = 0;
  device.queue.submit([encoder.finish()]);
}
