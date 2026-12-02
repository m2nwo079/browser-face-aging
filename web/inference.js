// Model I/O contract (CLAUDE.md):
//   image  float32 [1, 3, 128, 128] in [-1, 1]
//   age    float32 [1], normalized
//   output float32 [1, 3, 128, 128] in [-1, 1]
// This module is a mock. Replace createSession with ONNX Runtime Web later;
// the UI only uses createSession and session.run.
// ponytail: mock only, swap for onnxruntime-web 1.22.0 when the model exists.

import { MODEL_SIZE } from "./config.js";

export async function createSession(onProgress) {
  for (let p = 0; p <= 1; p += 0.25) {
    onProgress(p);
    await new Promise((r) => setTimeout(r, 150));
  }
  return { run: mockRun };
}

async function mockRun(image, age) {
  const plane = MODEL_SIZE * MODEL_SIZE;
  if (image.length !== 3 * plane || age.length !== 1) {
    throw new Error("Input does not match the model contract.");
  }
  // Map normalized age [-1, 1] to tint strength [0, 1].
  const t = Math.min(1, Math.max(0, (age[0] + 1) / 2));
  const out = new Float32Array(image.length);
  for (let i = 0; i < plane; i++) {
    const gray = (image[i] + image[i + plane] + image[i + 2 * plane]) / 3;
    for (let c = 0; c < 3; c++) {
      const v = image[i + c * plane];
      out[i + c * plane] = (v + (gray - v) * t) * (1 - 0.2 * t);
    }
  }
  return out;
}
