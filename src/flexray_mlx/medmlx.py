"""MedMLX runner for pinned FleXray v1.0.2 radiograph segmentation.

The reference is upstream fxr at bf6d01426fd3ae012aff9253ec9c9952c58bc960
(MIT): UNet, file preprocessing, DICOM decoding, multilabel probabilities and
TTA. NumPy/Pillow implement the inference helpers without Torch at runtime.
The runner exports upstream model-grid probabilities and a selected source-grid
mask, with nearest-neighbor restoration of upstream's thresholded decisions.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast

import numpy as np
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import (
    AssetNotReadyError,
    InvalidInputError,
    ModelExecutionError,
)
from medmlx_core.files import input_file, output_targets, publish
from medmlx_core.outputs import artifact
from medmlx_core.runtime import import_mlx
from medmlx_core.weights import model_folder, weights_revision
from PIL import Image, UnidentifiedImageError

from flexray_mlx._bundle import (
    BUNDLE_FILES,
    WEIGHTS_HINT,
    missing_asset,
    read_json,
)
from flexray_mlx._bundle import (
    CHANNELS as CHANNELS,
)
from flexray_mlx._bundle import (
    MEMBERS as MEMBERS,
)
from flexray_mlx._bundle import (
    AdmittedBundle as AdmittedBundle,
)
from flexray_mlx._bundle import (
    admit_bundle as admit_bundle,
)
from flexray_mlx._io import (
    DICOM_SUFFIXES as DICOM_SUFFIXES,
)
from flexray_mlx._io import (
    display_image as display_image,
)
from flexray_mlx._io import (
    display_image_from_array,
    load_grayscale_array,
)
from flexray_mlx._io import (
    is_dicom_path as is_dicom_path,
)
from flexray_mlx._io import (
    load_dicom_grayscale as load_dicom_grayscale,
)
from flexray_mlx._io import (
    restore_mask as restore_mask,
)
from flexray_mlx._io import (
    scale_to_unit_range as scale_to_unit_range,
)
from flexray_mlx._numerics import (
    fma32 as fma32,
)
from flexray_mlx._numerics import (
    multilabel_probabilities as multilabel_probabilities,
)
from flexray_mlx._numerics import (
    sleef_expf as sleef_expf,
)
from flexray_mlx._preprocessing import (
    DEFAULT_IMAGE_SIZE as DEFAULT_IMAGE_SIZE,
)
from flexray_mlx._preprocessing import (
    DEFAULT_NORMALIZATION_EPS as DEFAULT_NORMALIZATION_EPS,
)
from flexray_mlx._preprocessing import (
    DEFAULT_NORMALIZATION_PERCENTILES as DEFAULT_NORMALIZATION_PERCENTILES,
)
from flexray_mlx._preprocessing import (
    NORMALIZATION_SCHEMES,
    prepare_grayscale_array,
)
from flexray_mlx._preprocessing import (
    ImagePreprocessing as ImagePreprocessing,
)
from flexray_mlx._preprocessing import (
    NormalizationScheme as NormalizationScheme,
)
from flexray_mlx._preprocessing import (
    torch_quantile_linear as torch_quantile_linear,
)
from flexray_mlx._types import FloatArray, RunResult
from flexray_mlx.tta import (
    Forward,
    TtaSettings,
    mean_probabilities,
    prepared_views,
    tta_probabilities,
    view_probabilities,
)

MODEL: ModelDeclaration = {
    "id": "flexray",
    "label": "FleXray",
    "task": "segmentation",
    "run": "flexray_mlx.medmlx:run",
    "validate_arguments": "flexray_mlx.medmlx:validate_arguments",
    "input_requirements": [{"images": {"image_path": {"modality": "X-ray"}}}],
    "cohort": "flexray_mlx.medmlx:load_model",
    # Measured MLX peak for a 1929x2207 chest radiograph, single model; larger inputs need more.
    "peak_memory_gb": 1.2,
    "summary": (
        "Anatomy segmentation of one 2D radiograph: 61 independent sigmoid "
        "channels, one selected mask restored to the source pixel grid."
    ),
    "example_arguments": {
        "image_path": "chest_xray.png",
        "output_dir": "flexray_out",
    },
}

MODEL_GRID = (256, 256)
PREDICTION_SCHEMA = "flexray_mlx.prediction.v2"
DISPLAY_NAME = "source_image.png"
MASK_NAME = "source_image_label.png"
PROBABILITIES_NAME = "probabilities.npy"
PREDICTION_NAME = "prediction.json"
# Output roles and their file names inside ``output_dir``.
_FILES = {
    "mask": MASK_NAME,
    "preview": DISPLAY_NAME,
    "probabilities": PROBABILITIES_NAME,
    "metadata": PREDICTION_NAME,
}

type MemberResidency = Literal["all", "one"]
MEMBER_RESIDENCY = ("all", "one")


def _load_models(bundles: Sequence[Path]) -> tuple[Forward, ...]:
    """Admit MLX once and load each member once, to share every augmented view.

    Each member's tensor names and shapes are checked while it loads, so a
    checkpoint that does not match the released network fails here, before
    inference.
    """
    from yaml import YAMLError

    import_mlx()
    from flexray_mlx.mlx_model import FleXrayMlxModel

    models: list[Forward] = []
    for bundle in bundles:
        try:
            models.append(FleXrayMlxModel(bundle))
        # Unreadable or malformed bundle files only; a config that is not a mapping
        # surfaces as KeyError, TypeError or AttributeError. MLX/Metal RuntimeErrors
        # propagate unchanged instead of being reported as incompatible weights.
        except (
            OSError,
            KeyError,
            TypeError,
            AttributeError,
            ValueError,
            YAMLError,
        ) as error:
            raise AssetNotReadyError(
                f"FleXray weights in {bundle} do not match the released network: {error}",
                reason=f"incompatible {bundle}",
                hint=WEIGHTS_HINT,
            ) from error
    return tuple(models)


@dataclass(slots=True)
class _Resident:
    """Keep the selected bundle and its networks across calls."""

    root: Path | None = None
    bundle: AdmittedBundle | None = None
    revision: str | None = None
    identity: tuple[tuple[int, ...], ...] = ()
    models: tuple[Forward, ...] | None = None

    def admit(self, root: Path, ensemble: bool) -> AdmittedBundle:
        """Reject replacements of the selected weights, metadata or managed revision."""
        bundle = self.bundle or admit_bundle(root, ensemble=ensemble)
        files = (
            root / "ensemble.json",
            *(directory / name for directory in bundle.bundles for name in BUNDLE_FILES),
        )
        records: list[tuple[int, ...]] = []
        for path in files:
            try:
                stat = path.stat()
            except OSError as error:
                raise missing_asset(path) from error
            records.append(
                (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            )
        revision = weights_revision(root)
        if self.bundle is None:
            self.root, self.bundle = root, bundle
            self.identity, self.revision = tuple(records), revision
        elif self.identity != tuple(records) or self.revision != revision:
            raise AssetNotReadyError("FleXray assets changed. Load the model again.")
        return bundle


def _execute[T](call: Callable[[], T]) -> T:
    """Run inference work, reporting ``ValueError``/``RuntimeError`` as ``ModelExecutionError``."""
    try:
        return call()
    except (ValueError, RuntimeError) as error:
        raise ModelExecutionError(f"FleXray inference failed: {error}") from error


def _predict(
    bundles: Sequence[Path],
    prepared: FloatArray,
    *,
    preprocessing: ImagePreprocessing,
    settings: TtaSettings,
    member_residency: str = "all",
    resident: _Resident | None = None,
) -> FloatArray:
    """Run every member's MLX U-Net on every view; return ``61x256x256``.

    ``"all"`` loads every member first and evaluates pass by pass. ``"one"``
    keeps one member resident at a time. A single view can be summed directly
    in member order. Multiple views use a temporary spool to preserve the same
    pass-major order and identical float32 results.
    """
    if member_residency == "all" or len(bundles) == 1:
        if resident is None or resident.models is None:
            models = _load_models(bundles)
            if resident is not None:
                resident.models = models
        else:
            models = resident.models
        probabilities = _execute(
            lambda: tta_probabilities(
                models,
                prepared,
                tta_samples=settings.samples,
                seed=settings.seed,
                normalizer=preprocessing.normalize,
            )
        )
        return probabilities[0]
    views = _execute(lambda: list(prepared_views(prepared, settings, preprocessing.normalize)))
    if len(views) == 1:
        view, flipped = views[0]

        def terms() -> Iterator[FloatArray]:
            for bundle in bundles:
                (model,) = _load_models((bundle,))
                yield _execute(partial(view_probabilities, model, view, flipped))
                del model

        return mean_probabilities(terms(), len(bundles))[0]

    with TemporaryDirectory(prefix="flexray-mlx-spool-") as spool:
        term = [
            [Path(spool) / f"{view}-{member}.npy" for member in range(len(bundles))]
            for view in range(len(views))
        ]
        for member, bundle in enumerate(bundles):
            (model,) = _load_models((bundle,))
            for index, (view, flipped) in enumerate(views):
                values = _execute(partial(view_probabilities, model, view, flipped))
                np.save(term[index][member], values)
            # Release this member before the next one loads.
            del model
        probabilities = mean_probabilities(
            (cast(FloatArray, np.load(path, allow_pickle=False)) for row in term for path in row),
            len(views) * len(bundles),
        )
    return probabilities[0]


def _input_errors() -> tuple[type[BaseException], ...]:
    """Exceptions meaning an unreadable input; pydicom's parse error only if installed."""
    errors: tuple[type[BaseException], ...] = (
        EOFError,
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    )
    try:
        from pydicom.errors import InvalidDicomError
    except ImportError:
        return errors
    return (*errors, InvalidDicomError)


def _check_options(ensemble: object, member_residency: object) -> None:
    """Validate the options fixed for a single run or a whole cohort."""
    if not isinstance(ensemble, bool):
        raise InvalidInputError(f"FleXray ensemble must be true or false, got {ensemble!r}")
    if member_residency not in MEMBER_RESIDENCY:
        raise InvalidInputError(f"FleXray member_residency must be one of {MEMBER_RESIDENCY}")


def _validate_case_options(
    *,
    label_name: object,
    threshold: object,
    tta_samples: object,
    tta_seed: object,
    normalization_scheme: object,
) -> tuple[float, TtaSettings]:
    """Validate pure per-case options and return normalized threshold and TTA settings."""
    if not isinstance(label_name, str):
        raise InvalidInputError(f"FleXray label_name must be a string, got {label_name!r}")
    if isinstance(threshold, bool) or not isinstance(threshold, int | float):
        raise InvalidInputError("FleXray threshold must be between 0 and 1")
    if not 0.0 <= threshold <= 1.0:
        raise InvalidInputError("FleXray threshold must be between 0 and 1")
    if isinstance(tta_samples, bool) or not isinstance(tta_samples, int):
        raise InvalidInputError("tta_samples must be a non-negative integer")
    seed: int | None
    if tta_seed is None:
        seed = None
    elif isinstance(tta_seed, bool) or not isinstance(tta_seed, int):
        raise InvalidInputError("tta_seed must be an integer or None")
    else:
        seed = tta_seed
    try:
        settings = TtaSettings(tta_samples, seed)
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    if normalization_scheme is not None and (
        not isinstance(normalization_scheme, str)
        or normalization_scheme not in NORMALIZATION_SCHEMES
    ):
        raise InvalidInputError(
            f"normalization_scheme must be one of {sorted(NORMALIZATION_SCHEMES)}, or None"
        )
    return float(threshold), settings


def validate_arguments(
    *,
    label_name: object = "lungs",
    ensemble: object = False,
    threshold: object = 0.5,
    tta_samples: object = 1,
    tta_seed: object = None,
    normalization_scheme: object = None,
    member_residency: object = "all",
    **_: object,
) -> None:
    """Validate pure FleXray runner options without touching files or MLX."""
    _check_options(ensemble, member_residency)
    _validate_case_options(
        label_name=label_name,
        threshold=threshold,
        tta_samples=tta_samples,
        tta_seed=tta_seed,
        normalization_scheme=normalization_scheme,
    )
    if isinstance(label_name, str) and not label_name.strip():
        raise InvalidInputError("FleXray label_name must be a non-empty string")


class FleXrayModel:
    """Segment radiographs serially with one fixed set of weights until closed.

    Weights are resolved after the first image decodes. An ensemble with
    ``member_residency="one"`` reloads each member per image to bound memory.
    """

    def __init__(
        self, *, weights_path: str | Path | None, ensemble: bool, member_residency: MemberResidency
    ) -> None:
        _check_options(ensemble, member_residency)
        self._weights_path = weights_path
        self._ensemble = ensemble
        self._member_residency: MemberResidency = member_residency
        self._resident: _Resident | None = _Resident()

    def __enter__(self) -> FleXrayModel:
        if self._resident is None:
            raise RuntimeError("FleXray model is closed")
        return self

    def __exit__(self, *_exception: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the networks. Later calls to run raise RuntimeError."""
        if self._resident is not None:
            # A caller retaining a rejected case's traceback still holds the state.
            self._resident.models = None
            self._resident = None

    def run(
        self,
        *,
        image_path: str | Path,
        output_dir: str | Path,
        label_name: str = "lungs",
        threshold: float = 0.5,
        tta_samples: int = 1,
        tta_seed: int | None = None,
        normalization_scheme: NormalizationScheme | None = None,
        overwrite: bool = False,
    ) -> RunResult:
        """Segment one image with the per-image settings and outputs of :func:`run`."""
        if self._resident is None:
            raise RuntimeError("FleXray model is closed")
        return _run_case(
            image_path=image_path, output_dir=output_dir, label_name=label_name,
            threshold=threshold, tta_samples=tta_samples, tta_seed=tta_seed,
            normalization_scheme=normalization_scheme, overwrite=overwrite,
            weights_path=self._weights_path, ensemble=self._ensemble,
            member_residency=self._member_residency, resident=self._resident,
        )


def load_model(
    *,
    weights_path: str | Path | None = None,
    ensemble: bool = False,
    member_residency: MemberResidency = "all",
) -> FleXrayModel:
    """Reuse FleXray across radiographs or a MedMLX cohort. Close after the last image."""
    return FleXrayModel(
        weights_path=weights_path, ensemble=ensemble, member_residency=member_residency
    )


def run(
    *,
    image_path: str | Path,
    weights_path: str | Path | None = None,
    output_dir: str | Path,
    label_name: str = "lungs",
    ensemble: bool = False,
    threshold: float = 0.5,
    tta_samples: int = 1,
    tta_seed: int | None = None,
    normalization_scheme: NormalizationScheme | None = None,
    overwrite: bool = False,
    member_residency: MemberResidency = "all",
) -> RunResult:
    """Segment one conventional 2D radiograph with the released FleXray network.

    The model natively predicts on a 256x256 grid after the bundle's preprocessing
    (normally zero-padding the image to a square). All 61 independent sigmoid
    channels (background plus 60 structures) are saved on that model grid. The
    selected structure's binary
    mask is thresholded on the model grid, resized with nearest neighbor to the padded
    canvas and unpadded, so it keeps the source image's pixel dimensions.

    Args:
        image_path: One radiograph: a raster image Pillow reads (PNG, TIFF, ...)
            or a single-frame 2D DICOM file. DICOM detection uses ``.dcm`` or
            ``.dicom`` (case-insensitive), or ``DICM`` at byte offset 128 for a
            file without a suffix.
        weights_path: Optional model folder. Omit to download ``MedMLX/flexray-mlx``
            at the revision pinned by ``medmlx-core``, which holds ``ensemble.json``
            and a ``members/<name>/`` bundle (``config.yml``, ``model.safetensors``,
            ``label_schema.json``, ``preprocessing.json``) for each of the five
            members.
        output_dir: Directory for the outputs; created if missing.
        label_name: Structure to threshold into the mask, e.g. ``lungs``,
            ``heart``, ``rib_5`` or ``background`` (any name in the label schema).
        ensemble: Average the probabilities of all five released members
            instead of running only the ``flux0375`` flagship (default False).
            Requires all five member bundles: ``flux0375``, ``flux000``,
            ``flux025``, ``flux050``, ``flux075``, all present in the default
            download.
        threshold: Probability cutoff in [0, 1] for the selected structure; pixels
            at or above it are foreground.
        tta_samples: Non-negative integer total passes per member; 0 or 1 means
            one plain pass.
        tta_seed: Integer in ``[-2**63, 2**64 - 1]`` for the isolated stream that
            reproduces Torch CPU augmentation draws; None is unseeded, as in fxr.
        normalization_scheme: Override the bundle's normalization with ``none``,
            ``minmax``, ``percentile_minmax`` or ``standardize``. None keeps the
            bundle contract. Standardize uses sample std and adds bundle epsilon.
        overwrite: Replace existing outputs instead of refusing; they are replaced
            only after every new output is written. Output paths must remain
            separate from each other, the input radiograph and the documented
            model bundle files, including their file aliases.
        member_residency: ``"all"`` (default) loads every ensemble member before
            inference. ``"one"`` keeps one member's weights resident at a time and
            uses temporary files only for multiple views. Both policies use
            the same float32 summation order.

    Returns:
        ``outputs`` maps ``mask`` to ``source_image_label.png`` (uint8 0/1 on the
        source pixel grid), ``preview`` to ``source_image.png`` (the 8-bit
        grayscale source), ``probabilities`` to ``probabilities.npy`` (float32
        ``61x256x256`` on the model grid) and ``metadata`` to
        ``prediction.json``. ``artifacts`` describes them, all in ``pixel`` space
        (none has an affine): ``mask`` is a ``binary_mask`` with one label (value 1,
        named ``label_name``) and ``preview`` is a ``preview``, both on the
        grid of ``image_path``; ``probabilities`` is a ``scalar_field`` on the model
        grid; ``metadata`` is a ``report``. ``details`` holds the selected label and channel,
        threshold, members, TTA settings, normalization scheme, source size as
        ``[width, height]``, the content box as ``[top, left, bottom, right]`` in
        model-grid pixels (exclusive bottom/right) and the mask pixel count.

    Raises:
        InvalidInputError: Missing or unreadable input, a non-2D DICOM, an
            unknown label, an out-of-range threshold, invalid TTA,
            normalization or residency settings, outputs that alias an input, model asset or
            each other, or existing outputs without ``overwrite``.
        AssetNotReadyError: Missing or unreadable assets, an incompatible bundle
            layout or network, or inconsistent member metadata.
        MissingDependencyError: MLX is unavailable.
        ModelExecutionError: Inference failed, or the network returned
            non-finite or wrongly shaped probabilities. Raised before any
            output file is written.
    """

    return _run_case(
        image_path=image_path, output_dir=output_dir, label_name=label_name,
        threshold=threshold, tta_samples=tta_samples, tta_seed=tta_seed,
        normalization_scheme=normalization_scheme, overwrite=overwrite,
        weights_path=weights_path, ensemble=ensemble, member_residency=member_residency,
    )


def _path_ids(paths: Sequence[Path]) -> set[Path | tuple[int, int]]:
    """Identify resolved paths and existing hard links afresh for each radiograph."""
    identities: set[Path | tuple[int, int]] = set()
    for path in paths:
        identities.add(path.resolve())
        if path.exists():
            info = path.stat()
            identities.add((info.st_dev, info.st_ino))
    return identities


def _run_case(
    *,
    image_path: str | Path,
    output_dir: str | Path,
    label_name: str,
    threshold: float,
    tta_samples: int,
    tta_seed: int | None,
    normalization_scheme: NormalizationScheme | None,
    overwrite: bool,
    weights_path: str | Path | None,
    ensemble: bool,
    member_residency: MemberResidency,
    resident: _Resident | None = None,
) -> RunResult:
    """Check every case before loading weights, running inference or publishing files."""
    source_path = input_file("image_path", image_path).resolve()
    if resident is None:
        _check_options(ensemble, member_residency)
    threshold, settings = _validate_case_options(
        label_name=label_name,
        threshold=threshold,
        tta_samples=tta_samples,
        tta_seed=tta_seed,
        normalization_scheme=normalization_scheme,
    )
    targets = output_targets(output_dir, _FILES, overwrite=overwrite, inputs=[source_path])
    destinations = tuple(targets.values())
    try:
        grayscale = load_grayscale_array(source_path)
        source = display_image_from_array(grayscale)
    except InvalidInputError:
        # InvalidInputError is a ValueError; do not re-wrap it as unreadable input.
        raise
    except _input_errors() as error:
        raise InvalidInputError(f"Unreadable FleXray radiograph {source_path}: {error}") from error

    # Every argument and input is valid; admit MLX before downloading weights.
    import_mlx()
    weights_root = (
        resident.root if resident is not None and resident.root is not None
        else model_folder("flexray", weights_path).absolute()
    )
    model_assets = (
        weights_root / "ensemble.json",
        *(weights_root / "members" / member / name for member in MEMBERS for name in BUNDLE_FILES),
    )
    if not _path_ids(destinations).isdisjoint(_path_ids(model_assets)):
        raise InvalidInputError("FleXray outputs must be separate from each model asset")
    admitted = (
        admit_bundle(weights_root, ensemble=ensemble)
        if resident is None else resident.admit(weights_root, ensemble)
    )
    labels = admitted.labels
    if label_name not in labels:
        raise InvalidInputError(f"Unknown FleXray anatomy label: {label_name}")
    metadata = read_json(admitted.bundles[0] / "preprocessing.json")
    try:
        preprocessing = ImagePreprocessing.from_metadata(cast(Mapping[str, object], metadata))
    except (TypeError, ValueError) as error:
        raise AssetNotReadyError(
            f"Unsupported FleXray preprocessing.json: {error}",
            reason="unsupported preprocessing.json",
            hint=WEIGHTS_HINT,
        ) from error
    if normalization_scheme is not None:
        preprocessing = replace(
            preprocessing,
            normalization_scheme=normalization_scheme,
            mean=None,
            std=None,
            percentiles=(
                preprocessing.percentiles or DEFAULT_NORMALIZATION_PERCENTILES
                if normalization_scheme == "percentile_minmax"
                else None
            ),
        )
    try:
        prepared = prepare_grayscale_array(preprocessing, grayscale, source_dtype=grayscale.dtype)
    except _input_errors() as error:
        raise InvalidInputError(f"Unreadable FleXray radiograph {source_path}: {error}") from error
    del grayscale
    probabilities = _predict(
        admitted.bundles,
        prepared,
        preprocessing=preprocessing,
        settings=settings,
        member_residency=member_residency,
        resident=resident,
    )
    if probabilities.shape != (CHANNELS, *MODEL_GRID) or not np.isfinite(probabilities).all():
        raise ModelExecutionError("FleXray returned invalid full-channel probabilities")
    preview = BytesIO()
    source.save(preview, format="PNG")
    channel = labels.index(label_name)
    box = preprocessing.content_box(source.height, source.width)
    mask = restore_mask(
        probabilities,
        channel=channel,
        pad_to_square=preprocessing.pad_to_square,
        source_size=source.size,
        threshold=threshold,
    )

    members = [bundle.name for bundle in admitted.bundles]
    record = {
        "schema_version": PREDICTION_SCHEMA,
        "source_path": source_path.as_posix(),
        "source_size": [source.width, source.height],
        "model_grid": list(MODEL_GRID),
        "content_box_tlbr": list(box),
        "label_names": list(labels),
        "selected_label": label_name,
        "selected_channel": channel,
        "threshold": threshold,
        "tta_samples": settings.resolved_samples,
        "tta_seed": settings.seed,
        "normalization_scheme": preprocessing.normalization_scheme,
        "ensemble": ensemble,
        "members": members,
        "backend": "mlx",
        "probability_mode": "multilabel",
        "overlay_is_source_grid": True,
    }
    # Writers get private staging paths, away from predictable top-level symlinks.
    publish({
        targets["preview"]: lambda path: path.write_bytes(preview.getbuffer()),
        targets["mask"]: mask.save,
        targets["probabilities"]: lambda path: np.save(path, probabilities, allow_pickle=False),
        targets["metadata"]: lambda path: path.write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        ),
    })
    return {
        "outputs": {
            "mask": targets["mask"].as_posix(),
            "preview": targets["preview"].as_posix(),
            "probabilities": targets["probabilities"].as_posix(),
            "metadata": targets["metadata"].as_posix(),
        },
        "artifacts": {
            "mask": artifact(
                kind="binary_mask",
                coordinate_space="pixel",
                grid_of="image_path",
                labels=[{"value": 1, "name": label_name}],
            ),
            "preview": artifact(kind="preview", coordinate_space="pixel", grid_of="image_path"),
            "probabilities": artifact(kind="scalar_field", coordinate_space="pixel"),
            "metadata": artifact(kind="report", coordinate_space="not_applicable"),
        },
        "details": {
            "weights_revision": (
                weights_revision(weights_root) if resident is None else resident.revision
            ),
            "selected_label": label_name,
            "selected_channel": channel,
            "threshold": threshold,
            "ensemble": ensemble,
            "members": members,
            "tta_samples": settings.resolved_samples,
            "tta_seed": settings.seed,
            "normalization_scheme": preprocessing.normalization_scheme,
            "source_size": [source.width, source.height],
            "model_grid": list(MODEL_GRID),
            "content_box_tlbr": list(box),
            "mask_pixels": int(np.count_nonzero(np.asarray(mask))),
            "probability_mode": "multilabel",
            "backend": "mlx",
        },
    }
