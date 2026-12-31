"""Property and guard tests for mask restoration, error propagation, and numerical stability."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from _runner_cases import write_release_bundle
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from PIL import Image

from flexray_mlx import medmlx
from flexray_mlx._bundle import CHANNELS
from flexray_mlx._io import load_grayscale_array, restore_mask
from flexray_mlx._types import FloatArray
from flexray_mlx.tta import predict_with_tta


def _write_png(path: Path, height: int = 8, width: int = 10) -> Path:
    pixels = np.linspace(0, 255, height * width, dtype=np.uint8).reshape(height, width)
    Image.fromarray(pixels, mode="L").save(path, format="PNG")
    return path


@given(
    grid_h=st.integers(min_value=1, max_value=16),
    grid_w=st.integers(min_value=1, max_value=16),
    scale_h=st.integers(min_value=1, max_value=4),
    scale_w=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=50, deadline=None)
def test_restore_mask_integer_scale_exact_block_coverage(
    grid_h: int,
    grid_w: int,
    scale_h: int,
    scale_w: int,
    seed: int,
) -> None:
    """When unpadded source is an integer multiple of grid, every model pixel covers m_h*m_w."""
    rng = np.random.default_rng(seed)
    probs = rng.uniform(0.0, 1.0, size=(CHANNELS, grid_h, grid_w)).astype(np.float32)
    mask = restore_mask(
        probs,
        channel=0,
        pad_to_square=False,
        source_size=(scale_w * grid_w, scale_h * grid_h),
        threshold=0.5,
    )
    arr = np.asarray(mask)
    # Every (scale_h, scale_w) block is constant and equals the model decision at (gy, gx).
    decisions = (probs[0] >= 0.5).astype(np.uint8)
    blocks = arr.reshape(grid_h, scale_h, grid_w, scale_w)
    assert np.array_equal(blocks, decisions[:, None, :, None] * np.ones((1, scale_h, 1, scale_w)))


def test_output_aliasing_input_is_rejected_even_with_overwrite(tmp_path: Path) -> None:
    """Output paths cannot alias the input radiograph even when overwrite=True."""
    output = tmp_path / "out"
    output.mkdir()
    aliased_input = _write_png(output / medmlx.DISPLAY_NAME)
    before = aliased_input.read_bytes()

    with pytest.raises(InvalidInputError):
        medmlx.run(image_path=aliased_input, output_dir=output, overwrite=True)

    assert aliased_input.read_bytes() == before


def test_load_models_preserves_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RuntimeError from MLX/Metal propagates verbatim instead of wrapping as AssetNotReadyError."""
    weights = write_release_bundle(tmp_path / "weights", state_dict={})
    image = _write_png(tmp_path / "input.png")

    class FakeModel:
        def __init__(self, _bundle: Path) -> None:
            raise RuntimeError("metal command buffer failed")

    import flexray_mlx.mlx_model as mlx_model_mod

    monkeypatch.setattr(mlx_model_mod, "FleXrayMlxModel", FakeModel)
    with pytest.raises(RuntimeError, match="metal command buffer failed") as exc_info:
        medmlx.run(image_path=image, weights_path=weights, output_dir=tmp_path / "out")
    assert type(exc_info.value) is RuntimeError


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    min_val=st.floats(min_value=-50.0, max_value=-0.01, allow_nan=False, allow_infinity=False),
    max_val=st.floats(min_value=0.01, max_value=50.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=60, deadline=None)
def test_tta_gamma_guard_prevents_nan_on_negative_inputs(
    seed: int, min_val: float, max_val: float
) -> None:
    """Negative standardized/shifted inputs remain finite under TTA gamma without warnings."""
    rng = np.random.default_rng(seed)
    image = rng.uniform(min_val, max_val, size=(1, 1, 8, 8)).astype(np.float32)
    image[0, 0, 0, 0] = np.float32(min_val)
    image[0, 0, 0, 1] = np.float32(max_val)

    def zero_forward(batch: FloatArray) -> FloatArray:
        return np.zeros((batch.shape[0], CHANNELS, *batch.shape[2:]), dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        logits, probs = predict_with_tta(zero_forward, image, tta_samples=8, seed=seed)
    assert np.isfinite(logits).all()
    assert np.isfinite(probs).all()
    assert bool(((probs >= 0.0) & (probs <= 1.0)).all())


@given(
    batch=st.integers(min_value=1, max_value=6),
    val=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    eps=st.floats(min_value=1e-8, max_value=1e-2, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50, deadline=None)
def test_standardize_1x1_singleton_guard_returns_finite_zeros(
    batch: int, val: float, eps: float
) -> None:
    """1x1 samples in standardize mode yield finite zeros with no ddof=1 RuntimeWarning."""
    prep = medmlx.ImagePreprocessing(normalization_scheme="standardize", eps=eps)
    arr = np.full((batch, 1, 1, 1), np.float32(val), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = prep.normalize(arr)
    assert out.shape == (batch, 1, 1, 1)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert np.array_equal(out, np.zeros_like(out))


@given(
    batch=st.integers(min_value=1, max_value=4),
    height=st.integers(min_value=2, max_value=8),
    width=st.integers(min_value=1, max_value=8),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=40, deadline=None)
def test_standardize_multipixel_uses_ddof1_reference(
    batch: int, height: int, width: int, seed: int
) -> None:
    """Multi-pixel standardize inputs preserve exact ddof=1 sample-std normalization."""
    rng = np.random.default_rng(seed)
    arr = rng.normal(0.0, 10.0, size=(batch, 1, height, width)).astype(np.float32)
    prep = medmlx.ImagePreprocessing(normalization_scheme="standardize", eps=1e-8)
    actual = prep.normalize(arr)

    assert np.isfinite(actual).all()
    assert actual.shape == arr.shape and actual.dtype == np.float32
    # For each sample, ddof=1 sample std yields sample-std ~ 1 on non-constant inputs.
    for sample_in, sample_out in zip(arr, actual, strict=True):
        std_ddof1 = float(sample_in.std(dtype=np.float64, ddof=1))
        if std_ddof1 > 1e-4:
            np.testing.assert_allclose(sample_out.mean(dtype=np.float64), 0.0, atol=1e-5)
            np.testing.assert_allclose(
                sample_out.std(dtype=np.float64, ddof=1),
                std_ddof1 / (std_ddof1 + 1e-8),
                atol=1e-5,
            )


@pytest.mark.mlx
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_load_tensors_rejects_non_finite_weights(tmp_path: Path, bad_value: float) -> None:
    """FleXrayMlxModel rejects safetensors weights with non-finite entries via load_tensors."""
    from _reference_cases import full_state_dict

    state = full_state_dict(1729)
    state["output_conv.bias"][0] = np.float32(bad_value)
    root = write_release_bundle(tmp_path / "weights", state_dict=state)
    with pytest.raises(AssetNotReadyError, match="non-finite"):
        medmlx.run(
            image_path=_write_png(tmp_path / "chest.png"),
            weights_path=root,
            output_dir=tmp_path / "out",
        )


def test_16_bit_images_keep_their_gray_values_or_are_refused(tmp_path: Path) -> None:
    """Gray keeps its values in either byte order; 16-bit color would lose its low byte."""
    values = np.arange(64, dtype=np.uint16).reshape(8, 8) * 65
    for mode, order in (("I;16", "<u2"), ("I;16B", ">u2")):
        gray = tmp_path / f"{order[1:]}-{mode[-1]}.tif"
        Image.frombytes(mode, (8, 8), values.astype(order).tobytes()).save(gray)
        np.testing.assert_array_equal(load_grayscale_array(gray), values)

    path = tmp_path / "color16.png"
    path.write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000011002000000c0e78f9d"
        "0000000f49444154789c63103209ab98b507000627026b0eded57a0000000049454e44ae426082"
    ))
    with pytest.raises(InvalidInputError, match="more than 8 bits"):
        load_grayscale_array(path)
