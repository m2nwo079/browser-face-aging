// Browser side of the alignment parity test (docs/model-plan.md 6-5).
// Mirrors eval/align.py step by step; settings come from align_config.json.

const TASKS_VISION = "1.2.3";
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VISION}`;
const { FilesetResolver, FaceLandmarker } = await import(`${CDN}/vision_bundle.mjs`);

const logEl = document.getElementById("log");
const log = (msg) => { logEl.textContent += msg + "\n"; };

const config = await (await fetch("align_config.json")).json();
if (config.web_tasks_vision !== TASKS_VISION) {
  throw new Error(`config pins tasks-vision ${config.web_tasks_vision}, page loads ${TASKS_VISION}`);
}

// Model file from the repository, checked against the pinned hash.
const modelBytes = new Uint8Array(await (await fetch(`../../${config.model_file}`)).arrayBuffer());
const digest = await crypto.subtle.digest("SHA-256", modelBytes);
const modelSha = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
const modelHashOk = modelSha === config.model_sha256;
log(`tasks-vision ${TASKS_VISION}, model sha256 ${modelHashOk ? "matches" : "MISMATCH " + modelSha}`);
const fileset = await FilesetResolver.forVisionTasks(`${CDN}/wasm`);

let inputs = null;

document.getElementById("folder").addEventListener("change", async (event) => {
  const files = new Map([...event.target.files].map((f) => [f.name, f]));
  const manifest = JSON.parse(await files.get("manifest.json").text());
  inputs = manifest.map((m) => ({ name: m.input, file: files.get(m.input) }));
  log(`loaded ${inputs.length} images from the manifest`);
  document.getElementById("run-cpu").disabled = !modelHashOk;
  document.getElementById("run-gpu").disabled = !modelHashOk;
});

// Decode exactly, without color management, to match PIL's RGB.
async function decode(file) {
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d", { colorSpace: "srgb" });
  ctx.drawImage(bitmap, 0, 0);
  return ctx.getImageData(0, 0, bitmap.width, bitmap.height, { colorSpace: "srgb" });
}

function meanPoint(points, idx) {
  const x = idx.reduce((s, i) => s + points[i][0], 0) / idx.length;
  const y = idx.reduce((s, i) => s + points[i][1], 0) / idx.length;
  return [x, y];
}

// Same as similarity_from_eyes in eval/align.py (complex division).
function similarityFromEyes(left, right) {
  const [tlx, tly] = config.template_left_eye;
  const [trx, try_] = config.template_right_eye;
  const sx = right[0] - left[0], sy = right[1] - left[1];
  const dx = trx - tlx, dy = try_ - tly;
  const den = sx * sx + sy * sy;
  const a = (dx * sx + dy * sy) / den;
  const b = (dy * sx - dx * sy) / den;
  const tx = tlx - (a * left[0] - b * left[1]);
  const ty = tly - (b * left[0] + a * left[1]);
  return [a, b, tx, ty];
}

// Same as warp in eval/align.py: bilinear, pixel centers at i + 0.5, black outside.
function warp(img, a, b, tx, ty, size) {
  const { width: w, height: h, data } = img;
  const out = new Uint8Array(size * size * 3);
  const det = a * a + b * b;
  const tap = (yy, xx, c) => (xx >= 0 && xx < w && yy >= 0 && yy < h ? data[(yy * w + xx) * 4 + c] : 0);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = x + 0.5 - tx, v = y + 0.5 - ty;
      const sx = (a * u + b * v) / det - 0.5;
      const sy = (-b * u + a * v) / det - 0.5;
      const x0 = Math.floor(sx), y0 = Math.floor(sy);
      const fx = sx - x0, fy = sy - y0;
      for (let c = 0; c < 3; c++) {
        const top = tap(y0, x0, c) * (1 - fx) + tap(y0, x0 + 1, c) * fx;
        const bottom = tap(y0 + 1, x0, c) * (1 - fx) + tap(y0 + 1, x0 + 1, c) * fx;
        const val = top * (1 - fy) + bottom * fy;
        out[(y * size + x) * 3 + c] = Math.min(255, Math.max(0, Math.floor(val + 0.5)));
      }
    }
  }
  return out;
}

function toBase64(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

function gpuInfo() {
  const gl = document.createElement("canvas").getContext("webgl2");
  const ext = gl && gl.getExtension("WEBGL_debug_renderer_info");
  return {
    webgl2: !!gl,
    webglRenderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : null,
    navigatorGpu: "gpu" in navigator,
  };
}

async function run(delegate) {
  log(`\n${delegate}: creating landmarker`);
  let landmarker;
  try {
    landmarker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetBuffer: modelBytes, delegate },
      runningMode: "IMAGE",
      numFaces: config.num_faces,
    });
  } catch (err) {
    log(`${delegate}: landmarker creation failed: ${err}`);
    return;
  }
  const images = [];
  for (const { name, file } of inputs) {
    const img = await decode(file);
    const result = landmarker.detect(img);
    if (!result.faceLandmarks.length) {
      images.push({ name, landmarks: null, crop: null });
      log(`${name}: no face`);
      continue;
    }
    const points = result.faceLandmarks[0].map((p) => [p.x * img.width, p.y * img.height]);
    const left = meanPoint(points, config.eye_left_indices);
    const right = meanPoint(points, config.eye_right_indices);
    const crop = warp(img, ...similarityFromEyes(left, right), config.template_size);
    images.push({ name, landmarks: points, crop: toBase64(crop) });
    log(`${name}: ok`);
  }
  landmarker.close();
  const payload = {
    meta: {
      delegate, tasksVision: TASKS_VISION, modelSha, modelHashOk,
      userAgent: navigator.userAgent, ...gpuInfo(), date: new Date().toISOString(),
    },
    images,
  };
  const blob = new Blob([JSON.stringify(payload)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `browser_${delegate.toLowerCase()}_${Date.now()}.json`;
  link.click();
  log(`${delegate}: done, downloaded ${link.download}`);
}

document.getElementById("run-cpu").addEventListener("click", () => run("CPU"));
document.getElementById("run-gpu").addEventListener("click", () => run("GPU"));
