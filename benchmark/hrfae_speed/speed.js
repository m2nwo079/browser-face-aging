// Browser side of the HRFAE-style speed check (docs/model-plan.md 10-9).
// For WebGPU and WebAssembly, FP32 and FP16: session creation, first run, one image
// (median of 20), a 15-frame timelapse (median of 5), and the max abs difference of the
// outputs vs the ONNX Runtime CPU reference written by prepare.py (whole image, border band, interior).

const ORT_VERSION = "1.22.0";
const CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const ort = await import(`${CDN}ort.webgpu.min.mjs`);
ort.env.wasm.wasmPaths = CDN;

const ASSETS = "../../ml/outputs/hrfae_speed/";
const SINGLE_RUNS = 20;
const TIMELAPSE_REPEATS = 5;
const SIZE = 128;

const logEl = document.getElementById("log");
const log = (msg) => { logEl.textContent += msg + "\n"; };

async function bytes(name) {
  const r = await fetch(ASSETS + name);
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}, run benchmark/hrfae_speed/prepare.py first`);
  return new Uint8Array(await r.arrayBuffer());
}

async function sha256Hex(data) {
  const digest = await crypto.subtle.digest("SHA-256", data);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

function quantile(xs, q) {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * s.length))];
}

// Max abs difference over the whole image, the outer border band, and the interior.
function diff(got, ref, offset, border) {
  let all = 0, edge = 0, inner = 0;
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const i = c * SIZE * SIZE + y * SIZE + x;
        const d = Math.abs(got[i] - ref[offset + i]);
        all = Math.max(all, d);
        const onEdge = y < border || x < border || y >= SIZE - border || x >= SIZE - border;
        if (onEdge) edge = Math.max(edge, d); else inner = Math.max(inner, d);
      }
    }
  }
  return { all, border: edge, interior: inner };
}

async function environment() {
  const env = {
    userAgent: navigator.userAgent,
    ort: ORT_VERSION,
    crossOriginIsolated: self.crossOriginIsolated,
    hardwareConcurrency: navigator.hardwareConcurrency,
    wasmThreads: ort.env.wasm.numThreads ?? null,
    webgpu: null,
  };
  if (navigator.gpu) {
    const adapter = await navigator.gpu.requestAdapter();
    env.webgpu = adapter
      ? { vendor: adapter.info?.vendor ?? null, architecture: adapter.info?.architecture ?? null,
          shaderF16: adapter.features.has("shader-f16") }
      : "no adapter";
  }
  return env;
}

async function measure(ep, precision, model, image, meta, refs) {
  const out = { ep, precision };
  const t0 = performance.now();
  let session;
  try {
    session = await ort.InferenceSession.create(model, { executionProviders: [ep] });
  } catch (e) {
    out.error = `session create failed: ${e.message}`;
    return out;
  }
  out.createMs = performance.now() - t0;
  const imageTensor = new ort.Tensor("float32", image, [1, 3, SIZE, SIZE]);
  const run = async (age) => {
    const r = await session.run({ image: imageTensor, age: new ort.Tensor("float32", Float32Array.of(age), [1]) });
    return r.output.data;
  };

  let t = performance.now();
  await run(meta.check_ages[0]);
  // First run includes WebGPU shader compilation.
  out.firstRunMs = performance.now() - t;

  const per = SIZE * SIZE * 3;
  out.checks = [];
  for (const [k, age] of meta.check_ages.entries()) {
    const got = await run(age);
    out.checks.push({
      age,
      vsSamePrecisionCpu: diff(got, refs[precision], k * per, meta.border),
      vsFp32Cpu: diff(got, refs.fp32, k * per, meta.border),
    });
  }
  const worst = (key) => Math.max(...out.checks.map((c) => c.vsSamePrecisionCpu[key]));
  out.maxDiff = { all: worst("all"), border: worst("border"), interior: worst("interior") };
  out.limit = meta.limits[precision];
  out.outputPass = out.maxDiff.all <= out.limit;

  const single = [];
  for (let i = 0; i < SINGLE_RUNS; i++) {
    t = performance.now();
    await run(0);
    single.push(performance.now() - t);
  }
  out.singleMedianMs = median(single);
  out.singleP90Ms = quantile(single, 0.9);

  const ages = Array.from({ length: meta.timelapse_frames }, (_, i) => -1 + (2 * i) / (meta.timelapse_frames - 1));
  const lapse = [];
  for (let r = 0; r < TIMELAPSE_REPEATS; r++) {
    t = performance.now();
    for (const a of ages) await run(a);
    lapse.push(performance.now() - t);
  }
  out.timelapseMedianMs = median(lapse);
  out.timelapseAllMs = lapse;
  await session.release();
  return out;
}

let results = null;

document.getElementById("run").addEventListener("click", async () => {
  logEl.textContent = "";
  const meta = JSON.parse(new TextDecoder().decode(await bytes("meta.json")));
  const files = {};
  for (const name of [meta.models.fp32, meta.models.fp16, "input.bin"]) {
    files[name] = await bytes(name);
    const ok = (await sha256Hex(files[name])) === meta.sha256[name];
    log(`${name}: sha256 ${ok ? "matches meta.json" : "MISMATCH"}`);
    if (!ok) return;
  }
  const image = new Float32Array(files["input.bin"].buffer);
  const refs = {
    fp32: new Float32Array((await bytes("ref_fp32.bin")).buffer),
    fp16: new Float32Array((await bytes("ref_fp16.bin")).buffer),
  };
  const env = await environment();
  log(`environment: ${JSON.stringify(env)}`);

  const runs = [];
  for (const ep of ["webgpu", "wasm"]) {
    for (const precision of ["fp32", "fp16"]) {
      if (ep === "webgpu" && !navigator.gpu) {
        runs.push({ ep, precision, error: "navigator.gpu not available" });
        log(`${ep} ${precision}: navigator.gpu not available`);
        continue;
      }
      log(`${ep} ${precision}: running...`);
      const r = await measure(ep, precision, files[meta.models[precision]], image, meta, refs);
      runs.push(r);
      if (r.error) { log(`  ${r.error}`); continue; }
      log(`  create ${r.createMs.toFixed(0)} ms, first run ${r.firstRunMs.toFixed(0)} ms`);
      log(`  one image: median ${r.singleMedianMs.toFixed(1)} ms, p90 ${r.singleP90Ms.toFixed(1)} ms (n ${SINGLE_RUNS})`);
      log(`  15-frame timelapse: median ${r.timelapseMedianMs.toFixed(0)} ms (n ${TIMELAPSE_REPEATS})`);
      log(`  max abs diff vs CPU ${precision}: all ${r.maxDiff.all.toExponential(2)}, border ${r.maxDiff.border.toExponential(2)}, `
        + `interior ${r.maxDiff.interior.toExponential(2)}  limit ${r.limit}  ${r.outputPass ? "PASS" : "FAIL"}`);
    }
  }
  results = { page: "benchmark/hrfae_speed", date: new Date().toISOString(), meta, environment: env, runs };
  document.getElementById("save").disabled = false;
  log("done");
});

document.getElementById("save").addEventListener("click", () => {
  const browser = /Chrome\//.test(navigator.userAgent) ? "chrome" : /Safari\//.test(navigator.userAgent) ? "safari" : "browser";
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(results, null, 1)], { type: "application/json" }));
  link.download = `hrfae_speed_${browser}.json`;
  link.click();
});
