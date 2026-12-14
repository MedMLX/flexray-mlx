"""File preprocessing and Torch-CPU-compatible normalization for FleXray."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, SupportsFloat, SupportsIndex, SupportsInt, cast

import numpy as np
from PIL import Image, ImageOps

from flexray_mlx._io import (
    check_pixel_values,
    load_grayscale_array,
    scale_numpy_integer_range,
)
from flexray_mlx._numerics import fma32
from flexray_mlx._types import FloatArray, RealArray

if TYPE_CHECKING:
    from flexray_mlx._types import Normalization

DEFAULT_IMAGE_SIZE = (256, 256)
DEFAULT_NORMALIZATION_EPS = 1.0e-8
DEFAULT_NORMALIZATION_PERCENTILES = (0.5, 99.5)
NORMALIZATION_SCHEMES = frozenset({"none", "minmax", "percentile_minmax", "standardize"})
type NormalizationScheme = Literal["none", "minmax", "percentile_minmax", "standardize"]


@dataclass(frozen=True)
class ImagePreprocessing:
    """The released ``preprocessing.json`` contract for file inputs.

    Mirrors upstream ``ImagePreprocessing`` with Torch tensors replaced by
    float32 NumPy arrays shaped ``1x1xHxW``. ``prepare`` scales the file to float
    intensities, zero-pads to a square (if ``pad_to_square``), resizes with
    Pillow bilinear interpolation, then normalizes.

    Attributes:
        image_size: Model grid as ``(height, width)`` in pixels.
        color_mode: Only ``"grayscale"`` is supported.
        pad_to_square: Center-pad the shorter side with zeros before resizing.
        scale: ``"zero_one"`` scales integer files of 16 bits or fewer by their
            dtype range and wider integers by min-max, and passes floats through;
            ``"none"`` casts everything to float32.
        mean: Optional scalar subtracted after ``normalization_scheme``.
        std: Optional positive scalar divisor applied after ``mean``.
        normalization_scheme: ``"none"``, ``"minmax"``, ``"percentile_minmax"``
            or ``"standardize"``, applied per sample.
        percentiles: ``(lower, upper)`` in percent; required for, and only valid
            with, ``"percentile_minmax"``.
        eps: Positive stabilizer for the per-sample schemes: a floor on the value
            range for the min-max schemes, added to the std for ``"standardize"``.
    """

    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    color_mode: str = "grayscale"
    pad_to_square: bool = True
    scale: str = "zero_one"
    mean: float | None = None
    std: float | None = None
    normalization_scheme: str = "none"
    percentiles: tuple[float, float] | None = None
    eps: float = DEFAULT_NORMALIZATION_EPS

    def __post_init__(self) -> None:
        """Validate image geometry, scaling, and normalization settings."""
        _validate_image_size(self.image_size)
        if self.color_mode != "grayscale":
            raise ValueError(
                "FleXray inference currently supports only grayscale preprocessing; "
                f"got color_mode={self.color_mode!r}."
            )
        if self.scale not in {"zero_one", "none"}:
            raise ValueError(
                f"preprocessing scale must be 'zero_one' or 'none', got {self.scale!r}."
            )
        _validate_normalization(
            scheme=self.normalization_scheme,
            percentiles=self.percentiles,
            eps=self.eps,
            mean=self.mean,
            std=self.std,
        )

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, object] | None) -> ImagePreprocessing:
        """Build preprocessing from ``preprocessing.json`` metadata."""

        data = dict(metadata or {})
        size_value = cast(
            Sequence[SupportsInt], data.get("image_size", data.get("size", DEFAULT_IMAGE_SIZE))
        )
        image_size = _validate_image_size(size_value)
        color_mode = str(data.get("color_mode", "grayscale")).lower()
        if color_mode != "grayscale":
            raise ValueError(
                "FleXray inference currently supports only grayscale preprocessing; "
                f"got color_mode={color_mode!r}."
            )
        scale = str(data.get("scale", "zero_one")).lower()
        if scale not in {"zero_one", "none"}:
            raise ValueError(f"preprocessing scale must be 'zero_one' or 'none', got {scale!r}.")
        normalization = _normalization_values(data)
        return cls(
            image_size=image_size,
            color_mode=color_mode,
            pad_to_square=bool(data.get("pad_to_square", True)),
            scale=scale,
            mean=normalization["mean"],
            std=normalization["std"],
            normalization_scheme=normalization["scheme"],
            percentiles=normalization["percentiles"],
            eps=normalization["eps"],
        )

    def content_box(self, height: int, width: int) -> tuple[int, int, int, int]:
        """``(top, left, bottom, right)`` of the input footprint on the prepared canvas.

        Coordinates are model-grid pixels with exclusive ``bottom`` and ``right``.
        The box approximates the resized source footprint, not a guarantee that
        outside pixels are zero: bilinear interpolation can mix the boundary and
        normalization can change padding values. ``height`` and ``width`` are
        the source image size in pixels.

        Raises:
            ValueError: ``height`` or ``width`` is not positive.
        """

        if height <= 0 or width <= 0:
            raise ValueError("Input height and width must be positive.")
        side = max(height, width)
        canvas_height = side if self.pad_to_square else height
        canvas_width = side if self.pad_to_square else width
        top = (canvas_height - height) // 2
        left = (canvas_width - width) // 2
        scale_y = self.image_size[0] / canvas_height
        scale_x = self.image_size[1] / canvas_width
        out_top = min(round(top * scale_y), self.image_size[0] - 1)
        out_left = min(round(left * scale_x), self.image_size[1] - 1)
        bottom = max(out_top + 1, round((top + height) * scale_y))
        right = max(out_left + 1, round((left + width) * scale_x))
        return out_top, out_left, bottom, right

    def prepare(self, path: str | Path) -> FloatArray:
        """Load one image or DICOM file as a normalized float32 ``1x1xHxW`` array.

        ``H`` and ``W`` are ``image_size``. Non-finite values that reach the
        preprocessing check become 0 with a ``RuntimeWarning``; a constant image
        also warns. DICOM min-max scaling occurs first and may turn non-finite
        decoded values into a constant zero image before that check.
        """

        array = load_grayscale_array(path)
        if array.size == 0:
            raise ValueError("Image inputs must be non-empty.")
        if array.ndim != 2:
            raise ValueError(f"Image inputs must have shape HxW; got {array.shape}.")
        return prepare_grayscale_array(self, array, source_dtype=array.dtype)

    def normalize(self, batch: FloatArray) -> FloatArray:
        """Apply the configured per-sample or scalar normalization to ``BxCxHxW``.

        Each sample is normalized over all of its channels and pixels. The
        per-sample schemes and the scalar ``mean``/``std`` are mutually exclusive
        (enforced at construction), so at most one of them takes effect.
        """

        normalized = batch
        if self.normalization_scheme == "standardize":
            dims = tuple(range(1, normalized.ndim))
            mean = _standardize_mean(normalized)
            # Torch defaults to correction=1 and accumulates CPU variance in double.
            # Guard 1x1 (single-pixel) samples where ddof=1 would divide by 0 -> NaN.
            if math.prod(normalized.shape[1:]) <= 1:
                std = np.zeros_like(mean)
            else:
                std = normalized.std(axis=dims, keepdims=True, dtype=np.float64, ddof=1).astype(
                    np.float32
                )
            normalized = (normalized - mean) / (std + np.float32(self.eps))
        elif self.normalization_scheme == "minmax":
            batch_size = normalized.shape[0]
            flat = normalized.reshape(batch_size, -1)
            view_shape = (batch_size,) + (1,) * (normalized.ndim - 1)
            lower = flat.min(axis=1).reshape(view_shape)
            upper = flat.max(axis=1).reshape(view_shape)
            normalized = (normalized - lower) / np.maximum(upper - lower, np.float32(self.eps))
        elif self.normalization_scheme == "percentile_minmax":
            normalized = _percentile_minmax(
                normalized,
                percentiles=self.percentiles or DEFAULT_NORMALIZATION_PERCENTILES,
                eps=self.eps,
            )
        if self.mean is not None:
            normalized = normalized - np.float32(self.mean)
        if self.std is not None:
            normalized = normalized / np.float32(self.std)
        return np.ascontiguousarray(normalized, dtype=np.float32)


def prepare_grayscale_array(
    preprocessing: ImagePreprocessing, array: RealArray, *, source_dtype: np.dtype[np.generic]
) -> FloatArray:
    """Scale, pad, resize, and normalize one decoded 2D grayscale image."""
    if array.size == 0:
        raise ValueError("Image inputs must be non-empty.")
    if preprocessing.scale == "zero_one":
        values = scale_numpy_integer_range(array, source_dtype=source_dtype)
    else:
        values = np.asarray(array, dtype=np.float32)
    values = check_pixel_values(np.array(values, copy=True)[None, None])[0, 0]
    prepared = Image.fromarray(values)
    if preprocessing.pad_to_square:
        prepared = _pad_to_square(prepared)
    height, width = preprocessing.image_size
    resized = prepared.resize((width, height), resample=Image.Resampling.BILINEAR)
    return preprocessing.normalize(np.array(resized, dtype=np.float32, copy=True)[None, None])


def _standardize_mean(batch: FloatArray) -> FloatArray:
    """Torch CPU cascade sum with four float32 lanes, then division by sample size.

    Mirrors SumKernel.cpp's four ILP accumulators and four cascade levels. The
    fixed lane order avoids large-offset cancellation differences from NumPy's
    pairwise mean. All samples and chunks are accumulated together in NumPy.
    PyTorch's BSD notice is in root THIRD_PARTY_NOTICES.md.
    """

    flat = np.ascontiguousarray(batch).reshape(batch.shape[0], -1)
    count = flat.shape[1]
    lanes = 4 if count >= 4 else 1
    vectors = count // lanes
    groups = vectors // 4
    values = flat[:, : groups * 4 * lanes].reshape(len(flat), groups, 4, lanes)
    step = 1 << max(4, (max(groups, 1) - 1).bit_length() // 4)
    accumulators: list[FloatArray] = []
    for level in range(4):
        complete = values.shape[1] // step if level < 3 else 0
        tail = values[:, complete * step :]
        accumulator = np.zeros((len(flat), 4, lanes), dtype=np.float32)
        if tail.shape[1]:
            accumulator = cast(FloatArray, np.add.accumulate(tail, axis=1))[:, -1]
        accumulators.append(accumulator)
        values = values[:, : complete * step].reshape(len(flat), complete, step, 4, lanes)
        values = cast(FloatArray, np.add.accumulate(values, axis=2))[:, :, -1]
    partial = accumulators[0]
    for accumulator in accumulators[1:]:
        partial = partial + accumulator
    for index in range(groups * 4, vectors):
        partial[:, 0] += flat[:, index * lanes : (index + 1) * lanes]
    for index in range(1, 4):
        partial[:, 0] += partial[:, index]
    total = np.zeros(len(flat), dtype=np.float32)
    for index in range(vectors * lanes, count):
        total += flat[:, index]
    for index in range(lanes):
        total += partial[:, 0, index]
    return (total / np.float32(count)).reshape((len(flat),) + (1,) * (batch.ndim - 1))


def _validate_image_size(size: Sequence[SupportsInt]) -> tuple[int, int]:
    """Require positive height and width and return them as integers."""
    if len(size) != 2:
        raise ValueError(f"Image size must be an H W pair, got {tuple(size)}.")
    height, width = int(size[0]), int(size[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"Image size dimensions must be positive, got {(height, width)}.")
    return height, width


def _normalization_values(data: Mapping[str, object]) -> Normalization:
    """Canonicalize ``preprocessing.json`` normalization fields.

    Accepts the current ``normalization: {scheme, percentiles, eps}`` mapping (with
    top-level ``mean``/``std``) and the legacy forms that carry only scalar
    ``mean``/``std``, either top-level or inside ``normalization``.
    """
    normalization = data.get("normalization")
    if isinstance(normalization, Mapping):
        normalization = cast(Mapping[str, object], normalization)
        if "scheme" in normalization:
            unknown = sorted(set(normalization).difference({"scheme", "percentiles", "eps"}))
            if unknown:
                raise ValueError(f"Unsupported preprocessing normalization keys: {unknown}.")
            scheme = normalization.get("scheme")
            percentiles = normalization.get("percentiles")
            eps = normalization.get("eps", DEFAULT_NORMALIZATION_EPS)
            mean = data.get("mean")
            std = data.get("std")
        else:
            scheme = "none"
            percentiles = None
            eps = DEFAULT_NORMALIZATION_EPS
            mean = normalization.get("mean", data.get("mean"))
            std = normalization.get("std", data.get("std"))
    elif normalization is None:
        scheme = "none"
        percentiles = None
        eps = DEFAULT_NORMALIZATION_EPS
        mean = data.get("mean")
        std = data.get("std")
    else:
        raise TypeError("preprocessing normalization must be a mapping.")
    canonical_mean = (
        None if mean is None else float(cast(str | SupportsFloat | SupportsIndex, mean))
    )
    canonical_std = None if std is None else float(cast(str | SupportsFloat | SupportsIndex, std))
    canonical_percentiles = (
        None if percentiles is None else _validate_percentiles(cast(Sequence[float], percentiles))
    )
    canonical_eps = _validate_eps(eps)
    _validate_normalization(
        scheme=scheme,
        percentiles=canonical_percentiles,
        eps=canonical_eps,
        mean=canonical_mean,
        std=canonical_std,
    )
    return {
        "scheme": cast(str, scheme),
        "percentiles": canonical_percentiles,
        "eps": canonical_eps,
        "mean": canonical_mean,
        "std": canonical_std,
    }


def _validate_normalization(
    *,
    scheme: object,
    percentiles: Sequence[float] | None,
    eps: object,
    mean: float | None,
    std: float | None,
) -> None:
    """Reject unsupported, incompatible, or non-finite normalization settings."""
    if not isinstance(scheme, str) or scheme not in NORMALIZATION_SCHEMES:
        raise ValueError(
            "preprocessing normalization scheme must be one of "
            f"{sorted(NORMALIZATION_SCHEMES)}; got {scheme!r}."
        )
    _validate_eps(eps)
    if scheme == "percentile_minmax":
        if percentiles is None:
            raise ValueError("percentile_minmax preprocessing requires two percentiles.")
        _validate_percentiles(percentiles)
    elif percentiles is not None:
        raise ValueError("preprocessing percentiles are valid only for percentile_minmax.")
    if scheme != "none" and (mean is not None or std is not None):
        raise ValueError(
            "Per-sample preprocessing normalization cannot be combined with legacy scalar mean/std."
        )
    if mean is not None and not math.isfinite(mean):
        raise ValueError("preprocessing mean must be finite.")
    if std is not None and (not math.isfinite(std) or std <= 0.0):
        raise ValueError("preprocessing std must be a positive finite number.")


def _validate_percentiles(values: object) -> tuple[float, float]:
    """Require two finite increasing percentiles in the range zero to 100."""
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise TypeError("preprocessing percentiles must be a two-value sequence.")
    values = cast(Sequence[str | SupportsFloat | SupportsIndex], values)
    if len(values) != 2:
        raise ValueError("preprocessing percentiles must contain two values.")
    if any(isinstance(value, bool) for value in values):
        raise TypeError("preprocessing percentiles must contain two numbers.")
    try:
        lower, upper = float(values[0]), float(values[1])
    except (TypeError, ValueError) as exc:
        raise TypeError("preprocessing percentiles must contain two numbers.") from exc
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError("preprocessing percentiles must be finite.")
    if not 0.0 <= lower < upper <= 100.0:
        raise ValueError("preprocessing percentiles must satisfy 0 <= lower < upper <= 100.")
    return lower, upper


def _validate_eps(value: object) -> float:
    """Require and return a positive finite normalization stabilizer."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError("preprocessing normalization eps must be a number.")
    eps = float(value)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("preprocessing normalization eps must be a positive finite number.")
    return eps


def _percentile_minmax(
    batch: FloatArray, *, percentiles: tuple[float, float], eps: float
) -> FloatArray:
    """Per-sample percentile clipping and scaling with ``torch.quantile`` semantics."""

    batch_size = batch.shape[0]
    flat = batch.reshape(batch_size, -1)
    fractions = np.asarray([percentiles[0] / 100.0, percentiles[1] / 100.0], dtype=np.float32)
    bounds = torch_quantile_linear(flat, fractions)
    view_shape = (batch_size,) + (1,) * (batch.ndim - 1)
    lower = bounds[0].reshape(view_shape)
    upper = bounds[1].reshape(view_shape)
    clipped = np.maximum(batch, lower)
    np.minimum(clipped, upper, out=clipped)
    clipped -= lower
    clipped /= np.maximum(upper - lower, np.float32(eps))
    return clipped


def torch_quantile_linear(rows: FloatArray, fractions: FloatArray) -> FloatArray:
    """Reproduce ``torch.quantile(rows, fractions, dim=1)`` for finite float32 rows.

    Torch forms the ranks in float32 and interpolates with ``lerp``, whose CPU
    kernel compiles to fused multiply-adds; this follows that arithmetic so the
    result matches Torch's float32 CPU output on the recorded test inputs.
    ``rows`` is ``(samples, values)`` and ``fractions`` are quantile levels in
    [0, 1]. Returns ``(len(fractions), samples)``.
    """

    ranks = fractions.astype(np.float32) * np.float32(rows.shape[1] - 1)
    below = ranks.astype(np.int64)
    weights = ranks - below.astype(np.float32)
    above = np.ceil(ranks).astype(np.int64)
    # Partition only the requested ranks. A negative zero can tie a positive
    # zero with different bits, so preserve the original sort order in that case.
    if np.any(np.signbit(rows) & (rows == 0)):
        ordered = np.sort(rows, axis=1)
    else:
        ordered = np.partition(rows, np.concatenate((below, above)), axis=1)
    start = ordered[:, below]
    end = ordered[:, above]
    weight = np.broadcast_to(weights, start.shape)
    small = np.abs(weight) < 0.5
    diff = end - start
    interpolated = np.where(
        small,
        fma32(weight, diff, start),
        fma32(-diff, np.float32(1.0) - weight, end),
    )
    return np.ascontiguousarray(interpolated.T)


def _pad_to_square(image: Image.Image) -> Image.Image:
    """Center the image on a zero-filled square; an odd remainder goes right/bottom."""

    width, height = image.size
    side = max(width, height)
    if width == height:
        return image
    pad_left = (side - width) // 2
    pad_right = side - width - pad_left
    pad_top = (side - height) // 2
    pad_bottom = side - height - pad_top
    return ImageOps.expand(image, border=(pad_left, pad_top, pad_right, pad_bottom), fill=0)
