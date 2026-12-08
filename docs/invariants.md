# FleXray MLX Invariants

Formal and property-based invariants verified by `tests/proofs/flexray.smt2` (Z3 `QF_LIA`) and `tests/test_properties.py` (Hypothesis).

## 1. Source-grid mask restoration (`restore_mask`)

For a source image of size `(width, height)`, optional square padding produces a canvas `(canvas_w, canvas_h)` with `offset = (canvas - size) // 2` along each axis. Each source pixel `i` in `[0, size)` maps to model pixel:

```
idx(i) = ((2 * (i + offset) + 1) * grid) // (2 * canvas)
```

Invariants:
- **Padding bounds:** `0 <= offset` and `offset + size <= canvas`.
- **Index bounds & monotonicity:** `0 <= idx(i) < grid` and `i1 <= i2 => idx(i1) <= idx(i2)`.
- **Unique footprint containment:** `idx(i)` is the unique integer `k` satisfying `2 * k * canvas <= (2 * (i + offset) + 1) * grid < 2 * (k + 1) * canvas`.
- **Identity bijection (`canvas = grid = 256`):** `idx(c) == c` on `[0, 256)` (injective and surjective).
- **Exact block bijection (`canvas = m * 256`):** `idx(c) == k <=> m * k <= c < m * (k + 1)` on `[0, m * 256)` (each interior model cell covers `m * m` source pixels, e.g., 9 pixels for a `671x768` radiograph on `256x256`).
- **2D stride bijection:** `(r, c) -> r * 256 + c` maps `[0, 256) x [0, 256)` bijectively onto `[0, 65536)`.
- **Threshold-before-resampling:** `restore_mask` thresholds `probabilities[channel]` to binary `{0, 1}` `uint8` on the model grid before indexing via `(rows, columns)`.

## 2. Publication atomicity and path safety

- `medmlx_core.files.output_targets` rejects existing outputs (including dangling symlinks) when `overwrite=False` without touching targets or symlink targets, and rejects output paths aliasing the input radiograph or bundle assets even when `overwrite=True`.
- `medmlx_core.files.publish` stages writes in a private temporary folder, backs up overwritten targets via non-following hard links, and restores every prior file (while unlinking newly created ones and removing staging directories) if any rename fails.

## 3. Weight loading and error propagation

- `FleXrayMlxModel` loads `model.safetensors` via `medmlx_core.weights.load_tensors` with OIHW shape checks, dtype validation, and single-eval finiteness checks before transposing 4D convolution weights to OHWI.
- `RuntimeError` from MLX/Metal execution propagates unchanged out of model loading/inference; malformed or mismatched bundle errors wrap as `AssetNotReadyError`.

## 4. Numerical edge guards

- **TTA gamma (`flexray_mlx/tta.py`):** inputs are clamped with `np.maximum(image, 0.0)` before fractional `np.power(image, gamma)`, preventing `NaN` on negative standardized/shifted inputs while keeping all non-negative inputs bitwise identical.
- **Standardize `ddof=1` (`flexray_mlx/medmlx.py`):** when a sample has `<= 1` pixel (`1x1`), `std` is set to `0.0` (yielding finite zeros without a `RuntimeWarning`); all multi-pixel samples (`>= 2` pixels) retain exact `ddof=1` float64 sample-std arithmetic.
