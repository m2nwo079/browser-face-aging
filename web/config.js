// App name is not final. Change it only here.
export const APP_NAME = "Browser Face Aging";

// Placeholder range until the model's supported range is confirmed.
export const AGE_MIN = 20;
export const AGE_MAX = 69;

export const MODEL_SIZE = 128;

// Minimum delay between slider-driven inferences.
export const SLIDER_THROTTLE_MS = 80;

export const TIMELAPSE_DURATION_MS = 2000;

// Placeholder normalization from docs/model-plan.md. Not final.
export function normalizeAge(age) {
  return ((age - 20) / 60) * 2 - 1;
}
