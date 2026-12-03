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
async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}
const modelSha = await sha256Hex(modelBytes);
const modelHashOk = modelSha === config.model_sha256;
log(`tasks-vision ${TASKS_VISION}, model sha256 ${modelHashOk ? "matches" : "MISMATCH " + modelSha}`);

// Multi-point template, checked against the pinned hash.
const templateBytes = new Uint8Array(await (await fetch(`../../${config.multipoint_template_file}`)).arrayBuffer());
const templateSha = await sha256Hex(templateBytes);
const templateHashOk = templateSha === config.multipoint_template_sha256;
const template = JSON.parse(new TextDecoder().decode(templateBytes)).points;
log(`fit ${config.fit_name}, template sha256 ${templateHashOk ? "matches" : "MISMATCH " + templateSha}`);
// Same order and weights as FIT_IDX and FIT_WEIGHTS in eval/align.py.
const fitIdx = config.fit_regions.flatMap((r) => r.indices);
const fitWeights = config.fit_regions.flatMap((r) => r.indices.map(() => r.dlib_points / r.indices.length));
const fileset = await FilesetResolver.forVisionTasks(`${CDN}/wasm`);

let inputs = null;

document.getElementById("folder").addEventListener("change", async (event) => {
  const files = new Map([...event.target.files].map((f) => [f.name, f]));
  const manifest = JSON.parse(await files.get("manifest.json").text());
  inputs = manifest.map((m) => ({ name: m.input, file: files.get(m.input) }));
  log(`loaded ${inputs.length} images from the manifest`);
  document.getElementById("run").disabled = !(modelHashOk && templateHashOk);
});

// Decode exactly, without color management, to match PIL's RGB.
async function decode(file) {
  const bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d", { colorSpace: "srgb" });
  ctx.drawImage(bitmap, 0, 0);
  return ctx.getImageData(0, 0, bitmap.width, bitmap.height, { colorSpace: "srgb" });
}

// Same as similarity_from_points in eval/align.py: weighted least squares fit of
// template -> image (z = a + ib means [[a, -b], [b, a]]), inverted for the warp.
// Returns [a, b, tx, ty] mapping the image to the chip.
function similarityFromPoints(points, tmpl, idx, w) {
  let sw = 0, msx = 0, msy = 0, mdx = 0, mdy = 0;
  idx.forEach((i, k) => {
    sw += w[k];
    msx += w[k] * tmpl[i][0]; msy += w[k] * tmpl[i][1];
    mdx += w[k] * points[i][0]; mdy += w[k] * points[i][1];
  });
  msx /= sw; msy /= sw; mdx /= sw; mdy /= sw;
  // conj(s) * d summed, and |s|^2 summed, with s and d centered.
  let num_re = 0, num_im = 0, den = 0;
  idx.forEach((i, k) => {
    const sx = tmpl[i][0] - msx, sy = tmpl[i][1] - msy;
    const dx = points[i][0] - mdx, dy = points[i][1] - mdy;
    num_re += w[k] * (sx * dx + sy * dy);
    num_im += w[k] * (sx * dy - sy * dx);
    den += w[k] * (sx * sx + sy * sy);
  });
  const zr = num_re / den, zi = num_im / den;
  // image = z * chip + t
  const tr = mdx - (zr * msx - zi * msy), ti = mdy - (zr * msy + zi * msx);
  // inv = 1 / z, t' = -t * inv
  const zz = zr * zr + zi * zi;
  const ir = zr / zz, ii = -zi / zz;
  return [ir, ii, -(tr * ir - ti * ii), -(tr * ii + ti * ir)];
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
    const crop = warp(img, ...similarityFromPoints(points, template, fitIdx, fitWeights), config.template_size);
    images.push({ name, landmarks: points, crop: toBase64(crop) });
    log(`${name}: ok`);
  }
  landmarker.close();
  const payload = {
    meta: {
      delegate, pipeline: config.fit_name, templateSha, templateHashOk, tasksVision: TASKS_VISION, modelSha, modelHashOk,
      userAgent: navigator.userAgent, ...gpuInfo(), date: new Date().toISOString(),
    },
    images,
  };
  const blob = new Blob([JSON.stringify(payload)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `browser_${config.fit_name}_${delegate.toLowerCase()}_${Date.now()}.json`;
  link.click();
  log(`${delegate}: done, downloaded ${link.download}`);
}

// The landmarker is fixed to the configured delegate (CPU, docs/model-plan.md 6-5-3).
document.getElementById("run").addEventListener("click", () => run(config.delegate));
