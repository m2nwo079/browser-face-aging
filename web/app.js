import {
  APP_NAME,
  AGE_MIN,
  AGE_MAX,
  MODEL_SIZE,
  SLIDER_THROTTLE_MS,
  TIMELAPSE_DURATION_MS,
  normalizeAge,
} from "./config.js";
import { createSession } from "./inference.js";

const $ = (id) => document.getElementById(id);
const els = {
  name: $("app-name"),
  pick: $("pick"),
  file: $("file"),
  camera: $("camera"),
  before: $("before"),
  beforeClip: $("before-clip"),
  after: $("after"),
  status: $("status"),
  age: $("age"),
  ageValue: $("age-value"),
  divider: $("divider"),
  compare: document.querySelector(".compare"),
  play: $("play"),
};

const MESSAGES = {
  loading: (p) => `Loading model… ${Math.round(p * 100)}%`,
  empty: "Choose a photo to start.",
  ready: "Ready. Move the slider to change the age.",
  processing: "Processing…",
  result: "",
  noFace: "We could not find a face. Try a clear, front-facing photo.",
  badFile: "This file is not a supported image. Try a JPEG or PNG.",
  runtime: "Something went wrong while processing. Please try again.",
};

let session = null;
let imageTensor = null;
let busy = false;
let pendingAge = null;
let lastRun = 0;

document.title = APP_NAME;
els.name.textContent = APP_NAME;
els.age.min = AGE_MIN;
els.age.max = AGE_MAX;
els.age.value = AGE_MIN;
showAge(AGE_MIN);
setSplit(50);

function setStatus(text, isError = false) {
  els.status.textContent = text;
  els.status.classList.toggle("error", isError);
}

function showAge(age) {
  els.ageValue.textContent = age;
  els.age.setAttribute("aria-valuetext", `${age} years`);
}

function setControls(enabled) {
  els.age.disabled = !enabled;
  els.divider.disabled = !enabled;
  els.play.disabled = !enabled;
}

function setSplit(percent) {
  els.compare.style.setProperty("--split", `${percent}%`);
  els.beforeClip.style.clipPath = `inset(0 ${100 - percent}% 0 0)`;
}

// Center-crop to a square and resize to the model input size.
function drawSquare(img, canvas) {
  const side = Math.min(img.width, img.height);
  const sx = (img.width - side) / 2;
  const sy = (img.height - side) / 2;
  canvas.getContext("2d").drawImage(img, sx, sy, side, side, 0, 0, MODEL_SIZE, MODEL_SIZE);
}

function canvasToTensor(canvas) {
  const { data } = canvas.getContext("2d").getImageData(0, 0, MODEL_SIZE, MODEL_SIZE);
  const plane = MODEL_SIZE * MODEL_SIZE;
  const t = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      t[i + c * plane] = data[i * 4 + c] / 127.5 - 1;
    }
  }
  return t;
}

function tensorToCanvas(t, canvas) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(MODEL_SIZE, MODEL_SIZE);
  const plane = MODEL_SIZE * MODEL_SIZE;
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      img.data[i * 4 + c] = (t[i + c * plane] + 1) * 127.5;
    }
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

// Placeholder until a face detection library is chosen.
async function detectFace() {
  return true;
}

async function infer(age) {
  const out = await session.run(imageTensor, new Float32Array([normalizeAge(age)]));
  tensorToCanvas(out, els.after);
}

// Throttled: keep only the latest requested age while a run is in flight.
async function requestInfer(age) {
  pendingAge = age;
  if (busy) return;
  busy = true;
  try {
    while (pendingAge !== null) {
      const wait = lastRun + SLIDER_THROTTLE_MS - performance.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      const next = pendingAge;
      pendingAge = null;
      setStatus(MESSAGES.processing);
      await infer(next);
      lastRun = performance.now();
    }
    setStatus(MESSAGES.result);
  } catch (err) {
    console.error(err);
    setStatus(MESSAGES.runtime, true);
  } finally {
    busy = false;
  }
}

async function loadPhoto(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    setStatus(MESSAGES.badFile, true);
    return;
  }
  let img;
  try {
    img = await createImageBitmap(file);
  } catch {
    setStatus(MESSAGES.badFile, true);
    return;
  }
  drawSquare(img, els.before);
  drawSquare(img, els.beforeClip);
  img.close();
  els.before.hidden = false;
  els.pick.classList.add("loaded");

  if (!(await detectFace(els.before))) {
    setStatus(MESSAGES.noFace, true);
    setControls(false);
    return;
  }
  imageTensor = canvasToTensor(els.before);
  if (!session) {
    setStatus(MESSAGES.loading(0));
    return;
  }
  setControls(true);
  setStatus(MESSAGES.ready);
  requestInfer(Number(els.age.value));
}

function playTimelapse() {
  const from = AGE_MIN;
  const to = Number(els.age.value);
  // Reduced motion: skip the animation and show the final frame.
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    requestInfer(to);
    return;
  }
  els.play.disabled = true;
  const start = performance.now();
  function step(now) {
    const p = Math.min(1, (now - start) / TIMELAPSE_DURATION_MS);
    const age = Math.round(from + (to - from) * p);
    showAge(age);
    requestInfer(age);
    if (p < 1) {
      requestAnimationFrame(step);
    } else {
      showAge(to);
      els.play.disabled = false;
    }
  }
  requestAnimationFrame(step);
}

els.file.addEventListener("change", () => loadPhoto(els.file.files[0]));
els.camera.addEventListener("change", () => loadPhoto(els.camera.files[0]));
els.age.addEventListener("input", () => {
  const age = Number(els.age.value);
  showAge(age);
  if (imageTensor) requestInfer(age);
});
els.divider.addEventListener("input", () => setSplit(Number(els.divider.value)));
els.play.addEventListener("click", playTimelapse);

// Warm up while the user is choosing a photo.
setStatus(MESSAGES.loading(0));
createSession((p) => setStatus(MESSAGES.loading(p)))
  .then((s) => {
    session = s;
    if (imageTensor) {
      setControls(true);
      setStatus(MESSAGES.ready);
      requestInfer(Number(els.age.value));
    } else {
      setStatus(MESSAGES.empty);
    }
  })
  .catch((err) => {
    console.error(err);
    setStatus(MESSAGES.runtime, true);
  });
