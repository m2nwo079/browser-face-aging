"""The only place that converts between real ages and the model's age input.

Contract: age_norm = (clamp(age, 20, 89) - 54.5) / 34.5, so 20 -> -1 and 89 -> 1.
Do not write age math anywhere else; import these functions.
"""

AGE_MIN = 20
AGE_MAX = 89
_CENTER = (AGE_MIN + AGE_MAX) / 2
_HALF_RANGE = (AGE_MAX - AGE_MIN) / 2


def normalize(age):
    """Real age (float or tensor) -> model input in [-1, 1]. Clamps to 20-89 first."""
    if hasattr(age, "clamp"):
        age = age.clamp(AGE_MIN, AGE_MAX)
    else:
        age = min(max(age, AGE_MIN), AGE_MAX)
    return (age - _CENTER) / _HALF_RANGE


def denormalize(age_norm):
    """Model input in [-1, 1] -> real age. Use this before comparing with age estimators like DEX."""
    return age_norm * _HALF_RANGE + _CENTER


if __name__ == "__main__":
    assert normalize(20) == -1 and normalize(89) == 1 and normalize(54.5) == 0
    assert normalize(5) == -1 and normalize(120) == 1
    assert denormalize(normalize(37)) == 37
    import torch

    t = torch.tensor([10.0, 20.0, 54.5, 95.0])
    assert torch.allclose(normalize(t), torch.tensor([-1.0, -1.0, 0.0, 1.0]))
    print("ok")
