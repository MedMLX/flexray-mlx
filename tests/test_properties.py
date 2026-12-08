"""Property-based tests for geometry, publication safety, error propagation, and guards."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np
import pytest
from _runner_cases import RELEASE_PREPROCESSING, write_release_bundle
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from PIL import Image

from flexray_mlx import medmlx
from flexray_mlx._random import TorchRandom
from flexray_mlx._types import FloatArray
from flexray_mlx.tta import augment_sample, predict_with_tta

_OUTPUT_FILES = (
    medmlx.DISPLAY_NAME,
    medmlx.MASK_NAME,
    medmlx.PROBABILITIES_NAME,
    medmlx.PREDICTION_NAME,
)


def _centres(size: int, canvas: int, grid: int) -> list[int]:
    offset = (canvas - size) // 2
    return [((2 * (i + offset) + 1) * grid) // (2 * canvas) for i in range(size)]


def _write_png(path: Path, height: int = 8, width: int = 10) -> Path:
    pixels = np.linspace(0, 255, height * width, dtype=np.uint8).reshape(height, width)
    Image.fromarray(pixels, mode="L").save(path, format="PNG")
    return path


# --- ab6f9d9: restore_mask exact center inverse -----------------------------------------


@given(
    width=st.integers(min_value=1, max_value=48),
    height=st.integers(min_value=1, max_value=48),
    grid_w=st.integers(min_value=1, max_value=24),
    grid_h=st.integers(min_value=1, max_value=24),
    pad_to_square=st.booleans(),
    threshold=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=80, deadline=None)
def test_restore_mask_exact_center_mapping_invariants(
    width: int,
    height: int,
    grid_w: int,
    grid_h: int,
    pad_to_square: bool,
    threshold: float,
    seed: int,
) -> None:
    """Center mapping stays in bounds, monotone, footprint-exact, and binary uint8."""
    rng = np.random.default_rng(seed)
    probs = rng.uniform(0.0, 1.0, size=(medmlx.CHANNELS, grid_h, grid_w)).astype(np.float32)
    channel = seed % medmlx.CHANNELS

    mask = medmlx.restore_mask(
        probs,
        channel=channel,
        pad_to_square=pad_to_square,
        source_size=(width, height),
        threshold=threshold,
    )
    assert mask.size == (width, height)
    arr = np.asarray(mask)
    assert arr.shape == (height, width)
    assert arr.dtype == np.uint8
    assert set(np.unique(arr).tolist()).issubset({0, 1})

    side = max(width, height)
    canvas_w, canvas_h = (side, side) if pad_to_square else (width, height)
    rows = _centres(height, canvas_h, grid_h)
    cols = _centres(width, canvas_w, grid_w)

    # In-bounds, monotonicity, and footprint containment on both axes.
    for axis_size, canvas, grid, indices in (
        (height, canvas_h, grid_h, rows),
        (width, canvas_w, grid_w, cols),
    ):
        offset = (canvas - axis_size) // 2
        assert all(0 <= idx < grid for idx in indices)
        assert all(indices[i] <= indices[i + 1] for i in range(len(indices) - 1))
        for i, idx in enumerate(indices):
            center2 = (2 * (i + offset) + 1) * grid
            assert 2 * idx * canvas <= center2 < 2 * (idx + 1) * canvas

    decisions = (probs[channel] >= threshold).astype(np.uint8)
    expected = decisions[np.asarray(rows)[:, None], np.asarray(cols)]
    assert np.array_equal(arr, expected)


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
    probs = rng.uniform(0.0, 1.0, size=(medmlx.CHANNELS, grid_h, grid_w)).astype(np.float32)
    mask = medmlx.restore_mask(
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


@given(
    grid=st.integers(min_value=4, max_value=32),
    scale=st.integers(min_value=1, max_value=4),
    trim=st.integers(min_value=0, max_value=3),
)
@settings(max_examples=40, deadline=None)
def test_restore_mask_square_padded_interior_covers_exact_scale_squared(
    grid: int, scale: int, trim: int
) -> None:
    """As in ab6f9d9 (768=3*256 -> 9 px/cell), padded interior cells cover scale^2 pixels."""
    canvas = scale * grid
    short_side = max(1, canvas - trim)
    rows = _centres(short_side, canvas, grid)
    cols = _centres(canvas, canvas, grid)
    offset = (canvas - short_side) // 2
    for gy in range(grid):
        # Model pixel gy whose entire [scale*gy, scale*(gy+1)) footprint lies inside the source.
        if offset <= scale * gy and scale * (gy + 1) <= offset + short_side:
            assert sum(1 for r in rows if r == gy) == scale
    for gx in range(grid):
        assert sum(1 for c in cols if c == gx) == scale


# --- 06d0dd0 & bc33c16: publication rollback & symlink/aliasing protection ---------------


@given(
    existing_mask=st.integers(min_value=0, max_value=15),
    fail_index=st.integers(min_value=0, max_value=3),
)
@settings(max_examples=24, deadline=None)
def test_publication_failure_restores_all_prior_outputs_and_cleans_staging(
    existing_mask: int, fail_index: int
) -> None:
    """Any rename failure during publication restores pre-existing files and unlinks new ones."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        weights = write_release_bundle(root / "weights", state_dict={})
        image = _write_png(root / "input.png")
        output = root / "out"
        output.mkdir()

        prior: dict[Path, bytes] = {}
        for idx, name in enumerate(_OUTPUT_FILES):
            if existing_mask & (1 << idx):
                payload = f"prior-{name}-{idx}".encode()
                (output / name).write_bytes(payload)
                prior[output / name] = payload

        fail_target = output / _OUTPUT_FILES[fail_index]
        predicted = np.full((medmlx.CHANNELS, *medmlx.MODEL_GRID), 0.25, dtype=np.float32)
        real_replace = os.replace
        tripped = False

        def failing_replace(src: Path, dst: Path) -> None:
            nonlocal tripped
            if dst == fail_target and not tripped:
                tripped = True
                raise OSError("injected publish failure")
            real_replace(src, dst)

        def fake_predict(*_args: object, **_kwargs: object) -> FloatArray:
            return predicted.copy()

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(medmlx, "_predict", fake_predict)
            mp.setattr(os, "replace", failing_replace)
            with pytest.raises(OSError, match="injected publish failure"):
                medmlx.run(
                    image_path=image,
                    weights_path=weights,
                    output_dir=output,
                    overwrite=True,
                )

        for name in _OUTPUT_FILES:
            path = output / name
            if path in prior:
                assert path.read_bytes() == prior[path]
            else:
                assert not path.exists() and not path.is_symlink()
        assert not list(output.glob(".medmlx-*"))
        assert not list(output.glob(".flexray-mlx-*"))


@given(
    target_index=st.integers(min_value=0, max_value=3),
    dangling=st.booleans(),
)
@settings(max_examples=16, deadline=None)
def test_output_symlinks_rejected_without_overwrite_and_targets_untouched(
    target_index: int, dangling: bool
) -> None:
    """Existing or dangling output symlinks are refused without overwrite and never modified."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        image = _write_png(root / "input.png")
        output = root / "out"
        output.mkdir()
        victim = root / "victim.txt"
        if not dangling:
            victim.write_text("untouched", encoding="utf-8")
        symlink = output / _OUTPUT_FILES[target_index]
        symlink.symlink_to(victim)

        with pytest.raises(InvalidInputError):
            medmlx.run(image_path=image, output_dir=output, overwrite=False)

        assert symlink.is_symlink()
        if not dangling:
            assert victim.read_text(encoding="utf-8") == "untouched"


@given(target_index=st.integers(min_value=0, max_value=3))
@settings(max_examples=8, deadline=None)
def test_output_aliasing_input_is_rejected_even_with_overwrite(target_index: int) -> None:
    """Output paths cannot alias the input radiograph even when overwrite=True."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        output = root / "out"
        output.mkdir()
        aliased_input = _write_png(output / _OUTPUT_FILES[target_index])
        before = aliased_input.read_bytes()

        with pytest.raises(InvalidInputError):
            medmlx.run(image_path=aliased_input, output_dir=output, overwrite=True)

        assert aliased_input.read_bytes() == before


# --- 050074d: MLX RuntimeError propagation vs AssetNotReadyError wrapping ---------------


@given(
    message=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters=" -_"),
        min_size=1,
        max_size=40,
    ),
    is_runtime_error=st.booleans(),
)
@settings(max_examples=20, deadline=None)
def test_load_models_preserves_runtime_error_and_wraps_bundle_errors(
    message: str, is_runtime_error: bool
) -> None:
    """RuntimeError (Metal/MLX runtime) propagates verbatim; ValueError wraps as AssetNotReady."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        weights = write_release_bundle(root / "weights", state_dict={})
        image = _write_png(root / "input.png")
        output = root / "out"

        class FakeModel:
            def __init__(self, _bundle: Path) -> None:
                if is_runtime_error:
                    raise RuntimeError(message)
                raise ValueError(message)

        import flexray_mlx.mlx_model as mlx_model_mod

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mlx_model_mod, "FleXrayMlxModel", FakeModel)
            if is_runtime_error:
                with pytest.raises(RuntimeError) as exc_info:
                    medmlx.run(image_path=image, weights_path=weights, output_dir=output)
                assert type(exc_info.value) is RuntimeError
                assert str(exc_info.value) == message
            else:
                with pytest.raises(AssetNotReadyError, match="do not match the released network"):
                    medmlx.run(image_path=image, weights_path=weights, output_dir=output)


# --- tta.py:250 negative gamma & medmlx.py:504 ddof=1 singleton guards ------------------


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
        return np.zeros((batch.shape[0], medmlx.CHANNELS, *batch.shape[2:]), dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        logits, probs = predict_with_tta(zero_forward, image, tta_samples=8, seed=seed)
    assert np.isfinite(logits).all()
    assert np.isfinite(probs).all()
    assert bool(((probs >= 0.0) & (probs <= 1.0)).all())


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    height=st.integers(min_value=3, max_value=12),
    width=st.integers(min_value=3, max_value=12),
)
@settings(max_examples=50, deadline=None)
def test_tta_gamma_guard_preserves_nonnegative_inputs_bitwise(
    seed: int, height: int, width: int
) -> None:
    """Non-negative [0, 1] inputs produce bitwise identical output with the guard."""
    rng = np.random.default_rng(seed)
    sample = rng.uniform(0.0, 1.0, size=(1, height, width)).astype(np.float32)
    r_guarded = TorchRandom(seed)
    out_guarded, flip_guarded = augment_sample(sample.copy(), r_guarded)

    # Replay the exact pre-guard logic on the same RNG seed for comparison.
    r_ref = TorchRandom(seed)
    ref = sample.copy()
    flip_ref = r_ref.chance(0.5)
    if flip_ref:
        ref = ref[..., ::-1]
    if r_ref.chance(0.5):
        ref = np.float32(1.0) - ref
    choice = r_ref.uniform()
    if choice < 0.1:
        from flexray_mlx.tta import clahe

        ref = clahe(ref, clip_limit=r_ref.uniform(1.0, 2.0), grid_size=(8, 8))
    elif choice < 0.35:
        gamma, gain = r_ref.uniform(0.9, 1.1), r_ref.uniform(0.9, 1.1)
        ref = np.clip(np.float32(gain) * np.power(ref, np.float32(gamma)), 0, 1)
    if r_ref.chance(0.25):
        ref = cast(FloatArray, np.clip(ref * np.float32(r_ref.uniform(0.7, 1.3)), 0, 1))
    if r_ref.chance(0.5):
        from flexray_mlx.tta import adjust_sharpness

        ref = adjust_sharpness(ref, r_ref.uniform(0.7, 1.3))
    if r_ref.chance(0.25):
        ref = cast(FloatArray, ref + r_ref.normal(ref.shape) * np.float32(0.01))

    assert flip_guarded == flip_ref
    assert np.array_equal(out_guarded.view(np.uint32), ref.view(np.uint32))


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


def test_run_decodes_input_image_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run() opens and decodes the source radiograph once for preview and preprocessing."""
    image = _write_png(tmp_path / "chest.png", height=17, width=23)
    weights = write_release_bundle(tmp_path / "weights", state_dict={})
    output = tmp_path / "out"

    real_open = Image.open
    open_calls = 0

    def counting_open(
        fp: str | os.PathLike[str], *args: object, **kwargs: object
    ) -> Image.Image:
        nonlocal open_calls
        if Path(fp).resolve() == image.resolve():
            open_calls += 1
        return real_open(fp)

    captured_prepared: list[FloatArray] = []
    predicted = np.full((medmlx.CHANNELS, *medmlx.MODEL_GRID), 0.25, dtype=np.float32)

    def fake_predict(
        _bundles: object, prepared: FloatArray, **_kwargs: object
    ) -> FloatArray:
        captured_prepared.append(prepared.copy())
        return predicted.copy()

    monkeypatch.setattr(Image, "open", counting_open)
    monkeypatch.setattr(medmlx, "_predict", fake_predict)

    result = medmlx.run(image_path=image, weights_path=weights, output_dir=output)
    assert open_calls == 1
    expected_preview = np.asarray(medmlx.display_image(image))
    with real_open(result["outputs"]["preview"]) as preview:
        assert np.array_equal(np.asarray(preview), expected_preview)
    expected_prepared = medmlx.ImagePreprocessing.from_metadata(
        RELEASE_PREPROCESSING
    ).prepare(image)
    assert np.array_equal(captured_prepared[0], expected_prepared)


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
