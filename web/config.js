// App name is not final. Change it only here.
export const APP_NAME = "Browser Face Aging";

// Service age range, fixed at 20-69 (docs/model-plan.md 10-15). The model contract below stays 20-89.
export const AGE_MIN = 20;
export const AGE_MAX = 69;

export const MODEL_SIZE = 128;

// Minimum delay between slider-driven inferences.
export const SLIDER_THROTTLE_MS = 80;

export const TIMELAPSE_DURATION_MS = 2000;

// Final model contract (CLAUDE.md), mirrors ml/age.py: clamp to 20-89, then map to [-1, 1].
export function normalizeAge(age) {
  const clamped = Math.min(Math.max(age, 20), 89);
  return (clamped - 54.5) / 34.5;
}
