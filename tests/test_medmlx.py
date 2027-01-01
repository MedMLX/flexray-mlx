"""MedMLX runner parity against pinned fxr recordings, plus argument rejection.

Reference scripts import only upstream fxr and Torch; tests read recorded arrays.
"""

from __future__ import annotations

import json
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import medmlx_core.weights as core_weights
import numpy as np
import pytest
from _arrays import HostArray
from _reference_cases import FIXTURES, UPSTREAM_REVISION, real_reference
from _runner_cases import (
    CASES,
    CONTENT_BOX_SIZES,
    E2E_CASE,
    LABEL_NAMES,
    PERCENTILE_PAIRS,
    PREPROCESSING_VARIANTS,
    RELEASE_PREPROCESSING,
    RESTORE_CASES,
    radiograph,
    seeded_member_logits,
    seeded_percentile_batch,
    seeded_probabilities,
    source_grid,
    write_case,
    write_dicom,
    write_release_bundle,
)
from _tta_cases import SeededForward
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.outputs import validate_outputs
from PIL import Image

from flexray_mlx import load_model, medmlx
from flexray_mlx._bundle import CHANNELS
from flexray_mlx._io import (
    display_image_from_array,
    load_dicom_grayscale,
    load_grayscale_array,
    restore_mask,
    scale_to_unit_range,
)
from flexray_mlx._numerics import fma32
from flexray_mlx._types import FloatArray, RunResult
from flexray_mlx.tta import Forward, predict_with_tta

PROBABILITY_BOUND = 9e-3
# Untyped view of the runner for deserialized invalid argument values.
run_untyped = cast(Callable[..., RunResult], medmlx.run)


def _recording(name: str) -> dict[str, HostArray]:
    """Load a darwin-arm64 recording and check its pinned fxr revision."""
    with np.load(FIXTURES / f"{name}.npz", allow_pickle=False) as data:
        assert json.loads(str(data["metadata"]))["flexray_revision"] == UPSTREAM_REVISION
        arrays = {key: data[key] for key in data.files}
    if name in {"runner_reference", "runner_preprocessing", "runner_run"}:
        with np.load(real_reference(f"{name}.npz"), allow_pickle=False) as data:
            assert json.loads(str(data["real_metadata"]))["flexray_revision"] == UPSTREAM_REVISION
            arrays.update({key: data[key] for key in data.files})
    return arrays


@pytest.fixture(scope="module")
def reference() -> dict[str, HostArray]:
    """Recorded display, preparation, normalization and postprocessing cases."""
    return {**_recording("runner_reference"), **_recording("runner_preprocessing")}


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """A release layout whose flagship has no tensors (admission only)."""
    return write_release_bundle(tmp_path / "flexray", state_dict={})


@pytest.fixture
def stub_network(monkeypatch: pytest.MonkeyPatch) -> FloatArray:
    """Replace only the MLX network call with seeded 61x256x256 probabilities."""
    predicted = seeded_probabilities()

    def predict(bundles: Sequence[Path], prepared: FloatArray, **_options: object) -> FloatArray:
        """Return the seeded probabilities without executing the network."""
        return predicted.copy()

    monkeypatch.setattr(medmlx, "_predict", predict)
    return predicted


def _image(path: str | Path) -> HostArray:
    """Read a saved image as a NumPy array."""
    with Image.open(path) as image:
        return np.asarray(image).copy()


@pytest.mark.mlx
def test_run_matches_upstream_with_seeded_network(tmp_path: Path) -> None:
    """Compare seeded Metal inference and exported outputs with the upstream recording."""
    fixture = _recording("runner_run")
    case, label, threshold = E2E_CASE
    image = write_case(tmp_path / "inputs", case)
    weights = write_release_bundle(tmp_path / "flexray", weight_seed=int(fixture["weight_seed"]))
    output_dir = tmp_path / "out"
    result = medmlx.run(
        image_path=str(image),
        weights_path=str(weights),
        output_dir=str(output_dir),
        label_name=label,
        threshold=threshold,
    )
    outputs = result["outputs"]
    _, artifacts = validate_outputs(cast("dict[str, object]", result))
    assert set(artifacts) == set(outputs)
    assert artifacts["mask"]["kind"] == "binary_mask"
    assert artifacts["mask"]["coordinate_space"] == "pixel"
    assert artifacts["mask"].get("grid_of") == "image_path"
    assert artifacts["mask"].get("labels") == [{"value": 1, "name": label}]
    assert artifacts["probabilities"]["kind"] == "scalar_field"
    assert artifacts["probabilities"].get("grid_of") is None
    probabilities = np.load(outputs["probabilities"], allow_pickle=False)
    assert probabilities.shape == (61, 256, 256) and probabilities.dtype == np.float32
    channel = cast(FloatArray, fixture["probabilities_channel"])
    expected = np.broadcast_to(channel, (61, 256, 256))
    # This 9e-3 bound holds on Metal against the Mac fxr recording. Convolution,
    # interpolation and InstanceNorm accumulate rounding on this structured
    # input; a tighter measured Metal bound remains to be calibrated.
    np.testing.assert_allclose(probabilities, expected, rtol=0, atol=PROBABILITY_BOUND)
    mask = _image(outputs["mask"])
    assert mask.shape == (120, 90) and mask.dtype == np.uint8
    source_margin = cast(FloatArray, source_grid(np.abs(channel - np.float32(threshold)), 120, 90))
    # Rounding may change threshold decisions only inside the allowed probability error.
    stable = source_margin > PROBABILITY_BOUND
    expected_mask = source_grid((channel >= threshold).astype(np.uint8), 120, 90)
    assert np.array_equal(mask[stable], expected_mask[stable])
    assert np.array_equal(_image(outputs["preview"]), fixture["display"])
    prediction = json.loads(Path(outputs["metadata"]).read_text(encoding="utf-8"))
    assert prediction["content_box_tlbr"] == fixture["content_box"].tolist() == [0, 32, 256, 224]
    assert prediction["selected_channel"] == 59 and prediction["label_names"] == LABEL_NAMES


def test_runner_exports_recorded_upstream_unet_prediction(
    tmp_path: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay recorded network logits through preparation, sigmoid and file export."""
    fixture = _recording("runner_run")
    case, label, threshold = E2E_CASE

    def forward(images: FloatArray) -> FloatArray:
        """Check prepared inputs and replay recorded network logits."""
        assert np.array_equal(images, fixture["prepared"])
        logits = cast(FloatArray, fixture["logits_channel"])
        return np.broadcast_to(logits, (1, 61, 256, 256)).copy()

    def load_models(bundles: Sequence[Path]) -> tuple[Forward, ...]:
        """Return the recorded forward callable for the runner."""
        return (forward,)

    monkeypatch.setattr(medmlx, "_load_models", load_models)
    result = medmlx.run(
        image_path=write_case(tmp_path, case),
        weights_path=bundle,
        output_dir=tmp_path / "out",
        label_name=label,
        threshold=threshold,
    )
    outputs = result["outputs"]
    expected = np.broadcast_to(fixture["probabilities_channel"], (61, 256, 256))
    assert np.array_equal(np.load(outputs["probabilities"]), expected)
    decisions = (cast(FloatArray, fixture["probabilities_channel"]) >= threshold).astype(np.uint8)
    assert np.array_equal(_image(outputs["mask"]), source_grid(decisions, 120, 90))
    assert np.array_equal(_image(outputs["preview"]), fixture["display"])
    prediction = json.loads(Path(outputs["metadata"]).read_text())
    assert prediction["content_box_tlbr"] == fixture["content_box"].tolist()
    assert prediction["tta_samples"] == 1 and prediction["tta_seed"] is None


@pytest.mark.parametrize(("case", "label", "threshold"), RESTORE_CASES)
def test_run_postprocessing_matches_upstream_decisions(
    tmp_path: Path,
    bundle: Path,
    stub_network: FloatArray,
    reference: dict[str, HostArray],
    case: str,
    label: str,
    threshold: float,
) -> None:
    """Compare restored masks and output metadata with upstream cases."""
    output_dir = tmp_path / "out"
    result = medmlx.run(
        image_path=write_case(tmp_path / "inputs", case),
        weights_path=bundle,
        output_dir=output_dir,
        label_name=label,
        threshold=threshold,
    )
    outputs = result["outputs"]
    height, width = reference[f"restore/{case}/mask"].shape
    decisions = stub_network[LABEL_NAMES.index(label)] >= threshold
    expected_mask = source_grid(decisions.astype(np.uint8), height, width)
    mask = _image(outputs["mask"])
    assert mask.dtype == np.uint8 and np.array_equal(mask, expected_mask)
    assert np.array_equal(_image(outputs["preview"]), reference[f"restore/{case}/display"])
    assert np.array_equal(np.load(outputs["probabilities"]), stub_network)
    prediction = json.loads(Path(outputs["metadata"]).read_text(encoding="utf-8"))
    assert prediction["content_box_tlbr"] == reference[f"restore/{case}/content_box"].tolist()
    assert prediction["selected_channel"] == LABEL_NAMES.index(label)


@pytest.mark.parametrize("case", CASES)
def test_display_and_preprocessing_match_upstream(
    tmp_path: Path, reference: dict[str, HostArray], case: str
) -> None:
    """Compare raster display and preprocessing variants with recorded outputs."""
    path = write_case(tmp_path, case)
    display = np.asarray(display_image_from_array(load_grayscale_array(path)))
    assert display.dtype == np.uint8 and np.array_equal(display, reference[f"display/{case}"])
    for variant, metadata in PREPROCESSING_VARIANTS.items():
        expected = reference[f"prepared/{case}/{variant}"]
        actual = medmlx.ImagePreprocessing.from_metadata(metadata).prepare(path)
        assert actual.dtype == expected.dtype == np.float32, variant
        assert np.array_equal(actual, expected), variant


def test_preview_of_12_bit_radiograph_in_uint16_spans_display_range(tmp_path: Path) -> None:
    """A 12-bit radiograph stored as uint16 is previewed by its data range."""
    image = radiograph(256, 256)
    pixels = np.rint(image / image.max() * 4095).astype(np.uint16)
    path = tmp_path / "xray12.png"
    Image.fromarray(pixels).save(path)
    display = np.asarray(display_image_from_array(load_grayscale_array(path)))
    assert display.dtype == np.uint8
    assert display.max() == 255 and display.mean() > 64


def test_release_preprocessing_and_content_boxes_match_upstream(
    tmp_path: Path, reference: dict[str, HostArray]
) -> None:
    """Compare release preparation and content boxes with upstream recordings."""
    release = medmlx.ImagePreprocessing.from_metadata(RELEASE_PREPROCESSING)
    prepared = release.prepare(write_case(tmp_path, "l8"))
    assert prepared.shape == (1, 1, 256, 256)
    assert np.array_equal(prepared, reference["prepared/l8/release"])
    for variant, metadata in {"release": RELEASE_PREPROCESSING, **PREPROCESSING_VARIANTS}.items():
        preprocessing = medmlx.ImagePreprocessing.from_metadata(metadata)
        boxes = [preprocessing.content_box(h, w) for h, w in CONTENT_BOX_SIZES]
        assert np.array_equal(np.array(boxes), reference[f"content_box/{variant}"]), variant


def test_fma32_resolves_broadcast_midpoints_without_double_rounding() -> None:
    """1.5 times the successor of 1 lies halfway between two float32 neighbors."""
    one, base = np.float32(1), np.float32(1.5)
    toward = np.float32(2)
    factors = np.array([[np.nextafter(one, toward)], [one]], dtype=np.float32)
    # Each perturbation disappears from the float64 sum but decides the float32 rounding.
    addends = np.array([-(2.0**-60), 2.0**-60], dtype=np.float32)
    lower = np.nextafter(base, toward)
    upper = np.nextafter(lower, toward)
    expected = np.array([[lower, upper], [base, base]], dtype=np.float32)
    np.testing.assert_array_equal(fma32(base, factors, addends), expected)


@pytest.mark.parametrize("index", range(len(PERCENTILE_PAIRS)))
def test_percentile_normalization_matches_torch_quantile(
    reference: dict[str, HostArray], index: int
) -> None:
    """Compare percentile normalization with recorded Torch quantiles."""
    # Compare each radiograph tile with Torch's percentile interpolation.
    preprocessing = medmlx.ImagePreprocessing(
        normalization_scheme="percentile_minmax", percentiles=PERCENTILE_PAIRS[index]
    )
    actual = preprocessing.normalize(seeded_percentile_batch())
    assert np.array_equal(actual, reference[f"percentile_minmax/{index}"])


@pytest.mark.parametrize(("copies", "step"), [(1, 1), (5, 1), (5, -1)])
def test_member_probabilities_match_torch_sigmoid_and_mean(
    reference: dict[str, HostArray], copies: int, step: int
) -> None:
    """Compare single-member and ensemble probabilities with Torch recordings."""
    # Repetition crosses processing blocks; reversed views exercise strided inputs.
    repeats = (copies, 1, 1, 1)
    logits = [np.tile(value, repeats)[..., ::step] for value in seeded_member_logits(3)]

    def replay(value: FloatArray) -> Forward:
        """Return a member whose forward pass yields recorded logits."""
        return lambda _images: value

    images = seeded_percentile_batch()[:1, :1, :1, :1]
    _, single = predict_with_tta(replay(logits[0]), images)
    _, ensemble = predict_with_tta([replay(value) for value in logits], images)
    assert single.dtype == ensemble.dtype == np.float32
    assert np.array_equal(single, np.tile(reference["probabilities/single"], repeats)[..., ::step])
    assert np.array_equal(
        ensemble, np.tile(reference["probabilities/ensemble3"], repeats)[..., ::step]
    )


@pytest.mark.parametrize(
    "problem",
    [
        "missing_image",
        "threshold_out_of_range",
        "existing_output",
    ],
)
def test_run_rejects_bad_arguments_before_downloading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    """Each rejection category fails before the weights are requested."""

    def download(_model_id: str) -> Path:
        """Fail if the runner asks for weights before checking its arguments."""
        pytest.fail("weights were requested before the arguments were checked")

    monkeypatch.setattr(core_weights, "weights_dir", download)
    output = tmp_path / "out"
    changes: dict[str, dict[str, object]] = {
        "missing_image": {"image_path": tmp_path / "absent.png"},
        "threshold_out_of_range": {"threshold": 1.5},
        "existing_output": {},
    }
    if problem == "existing_output":
        output.mkdir()
        (output / medmlx.MASK_NAME).write_bytes(b"previous")
    arguments = {"image_path": write_case(tmp_path, "l8"), "output_dir": output, **changes[problem]}
    with pytest.raises(InvalidInputError):
        run_untyped(**arguments)


@pytest.mark.parametrize("damage", ["weights_file", pytest.param("tensors", marks=pytest.mark.mlx)])
def test_unusable_bundles_raise_asset_not_ready(tmp_path: Path, bundle: Path, damage: str) -> None:
    """Reject a missing checkpoint and one without the released tensors."""
    if damage == "weights_file":
        (bundle / "members/flux0375/model.safetensors").unlink()
    # "tensors": the real network runs on an admitted bundle that holds no tensors.
    with pytest.raises(AssetNotReadyError):
        medmlx.run(
            image_path=write_case(tmp_path, "l8"), weights_path=bundle, output_dir=tmp_path / "out"
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "metadata",
    [None, {"color_mode": "rgb"}, {"scale": "unsupported"},
     {"normalization": {"scheme": "standardize"}, "std": 1}],
)
def test_invalid_preprocessing_is_a_bundle_error(
    tmp_path: Path, bundle: Path, metadata: object
) -> None:
    """Reject invalid metadata before opening the member weights."""
    (bundle / "members/flux0375/preprocessing.json").write_text(json.dumps(metadata))
    with pytest.raises(AssetNotReadyError, match=r"preprocessing\.json"):
        medmlx.run(
            image_path=write_case(tmp_path, "l8"), weights_path=bundle, output_dir=tmp_path / "out"
        )


def test_loaded_model_keeps_weights_and_resets_case_settings(
    tmp_path: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prior image and its overrides must not affect the next prediction."""
    networks: list[weakref.ReferenceType[SeededForward]] = []

    def load(bundles: Sequence[Path]) -> tuple[SeededForward, ...]:
        members = tuple(SeededForward(7) for _ in bundles)
        networks.extend(weakref.ref(member) for member in members)
        return members

    monkeypatch.setattr(medmlx, "_load_models", load)
    image = write_case(tmp_path, "l8")
    with load_model(weights_path=bundle) as model:
        model.run(
            image_path=write_case(tmp_path, "dicom_cr"), output_dir=tmp_path / "first",
            label_name="heart", threshold=0.7, normalization_scheme="standardize",
            tta_samples=2, tta_seed=0,
        )
        result = model.run(
            image_path=image, output_dir=tmp_path / "next", tta_samples=2, tta_seed=7
        )
        assert len(networks) == 1 and networks[0]() is not None
        with pytest.raises(InvalidInputError) as rejected:
            model.run(image_path=image, output_dir=tmp_path / "next")
    assert rejected.value.__traceback__ is not None
    assert networks[0]() is None
    with pytest.raises(RuntimeError, match="closed"):
        model.run(image_path=image, output_dir=tmp_path / "closed")

    fresh = medmlx.run(
        image_path=image, weights_path=bundle, output_dir=tmp_path / "fresh",
        tta_samples=2, tta_seed=7,
    )
    assert result["details"] == fresh["details"]
    for key in ("preview", "mask", "probabilities", "metadata"):
        assert Path(result["outputs"][key]).read_bytes() == Path(fresh["outputs"][key]).read_bytes()


@pytest.mark.mlx
def test_closed_model_leaves_no_cached_buffers(tmp_path: Path) -> None:
    """Closing returns the freed weights to the system instead of MLX's buffer cache."""
    from medmlx_core import import_mlx

    mx = import_mlx()
    weights = write_release_bundle(tmp_path / "flexray", weight_seed=0)
    with load_model(weights_path=weights) as model:
        model.run(image_path=write_case(tmp_path, "l8"), output_dir=tmp_path / "out")
        assert mx.get_cache_memory() > 0
    assert mx.get_cache_memory() == 0


@pytest.mark.parametrize("asset", ["model.safetensors", "preprocessing.json"])
def test_loaded_model_rechecks_files_before_overwrite(
    tmp_path: Path, bundle: Path, stub_network: FloatArray, asset: str
) -> None:
    """Reject a changed checkpoint or configuration without overwriting the last result."""
    image = write_case(tmp_path, "l8")
    source = bundle / "members" / "flux0375" / asset
    output = tmp_path / "out"
    with load_model(weights_path=bundle) as model:
        model.run(image_path=image, output_dir=output)
        prior = (output / medmlx.MASK_NAME).read_bytes()
        source.write_bytes(source.read_bytes() + b" ")
        with pytest.raises(AssetNotReadyError):
            model.run(image_path=image, output_dir=output, overwrite=True)
        assert (output / medmlx.MASK_NAME).read_bytes() == prior


@pytest.mark.parametrize("link", ["symlink", "hardlink", "dangling"])
def test_loaded_model_rechecks_output_aliases_each_case(
    tmp_path: Path, bundle: Path, stub_network: FloatArray, link: str
) -> None:
    """A new alias to a bundle file must prevent overwriting a previously safe output."""
    image = write_case(tmp_path, "l8")
    output = tmp_path / "out"
    target = output / medmlx.MASK_NAME
    member = "flux075" if link == "dangling" else "flux0375"
    asset = bundle / "members" / member / "model.safetensors"
    with load_model(weights_path=bundle) as model:
        model.run(image_path=image, output_dir=output)
        target.unlink()
        if link == "hardlink":
            target.hardlink_to(asset)
        else:
            target.symlink_to(asset)
        with pytest.raises(InvalidInputError):
            model.run(image_path=image, output_dir=output, overwrite=True)
        assert target.is_symlink() if link == "dangling" else target.samefile(asset)


def test_run_imports_mlx_before_downloading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing MLX must abort before downloading weights."""
    from medmlx_core.errors import MissingDependencyError

    def fail_mlx() -> object:
        raise MissingDependencyError("mlx unavailable")

    def forbid_download(*_args: object, **_kwargs: object) -> Path:
        pytest.fail("weights were requested before MLX admission")

    monkeypatch.setattr(medmlx, "import_mlx", fail_mlx)
    monkeypatch.setattr(medmlx, "model_folder", forbid_download)
    with pytest.raises(MissingDependencyError, match="mlx unavailable"):
        medmlx.run(image_path=write_case(tmp_path, "l8"), output_dir=tmp_path / "out")


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (np.array([[0.0, 10.0], [np.nan, 5.0]], dtype=np.float32), [[0.0, 1.0], [0.0, 0.5]]),
        (np.array([[-10.0, 10.0], [np.inf, -np.inf]], dtype=np.float32), [[0.0, 1.0], [0.5, 0.5]]),
        (
            np.array([[np.nan, np.inf], [-np.inf, np.nan]], dtype=np.float32),
            [[0.0, 0.0], [0.0, 0.0]],
        ),
    ],
)
def test_scale_to_unit_range_handles_non_finite_pixels(
    values: FloatArray, expected: list[list[float]]
) -> None:
    """Non-finite pixels warn once and become zeros before range scaling."""
    with pytest.warns(RuntimeWarning, match="non-finite"):
        scaled = scale_to_unit_range(values)
    assert scaled.dtype == np.float32
    assert np.isfinite(scaled).all()
    np.testing.assert_allclose(scaled, np.asarray(expected, dtype=np.float32), atol=1e-6)


def test_dicom_rejects_non_dicom_and_treats_zero_slopes_identically(
    tmp_path: Path,
) -> None:
    """Reject corrupt .dcm bytes instead of forcing them, and normalize zero slope forms."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian

    bogus = tmp_path / "bogus.dcm"
    bogus.write_bytes(b"definitely not a dicom file")
    with pytest.raises(InvalidInputError):
        medmlx.run(image_path=bogus, output_dir=tmp_path / "out")

    def write_slope(path: Path, slope: str | float) -> Path:
        meta = FileMetaDataset()
        meta.add_new(0x00020002, "UI", "1.2.840.10008.5.1.4.1.1.1.1")
        meta.add_new(0x00020003, "UI", "1.2.826.0.1.3680043.8.498.17")
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        dataset = Dataset()
        dataset.file_meta = meta
        dataset.SOPClassUID = meta.MediaStorageSOPClassUID
        dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        dataset.Modality = "CR"
        pixels = np.array([[10, 20], [30, 50]], dtype=np.uint16)
        dataset.Rows, dataset.Columns = pixels.shape
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.BitsAllocated = 16
        dataset.BitsStored = 12
        dataset.HighBit = 11
        dataset.PixelRepresentation = 0
        dataset.RescaleSlope = slope
        dataset.RescaleIntercept = "0"
        dataset.PixelData = pixels.tobytes()
        dataset.save_as(path, enforce_file_format=True)
        return path

    expected = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float32)
    zero_num = load_dicom_grayscale(write_slope(tmp_path / "num.dcm", 0.0))
    zero_str = load_dicom_grayscale(write_slope(tmp_path / "str.dcm", "0"))
    np.testing.assert_array_equal(zero_num, expected)
    np.testing.assert_array_equal(zero_str, expected)


@pytest.mark.parametrize(
    ("syntax", "omit"),
    [
        # pydicom has no decoder for JPIP Referenced pixel data.
        pytest.param("1.2.840.10008.1.2.4.94", None, id="compression"),
        pytest.param("1.2.840.10008.1.2.1", "BitsAllocated", id="missing-tag"),
    ],
)
def test_run_reports_undecodable_dicom_pixels_as_invalid_input(
    tmp_path: Path, syntax: str, omit: str | None
) -> None:
    """A compression without a decoder or a missing image tag is an input error."""
    path = tmp_path / "scan.dcm"
    pixels = np.arange(16, dtype=np.uint16).reshape(4, 4)
    write_dicom(path, pixels, modality="CR", monochrome1=False, syntax=syntax, omit=omit)
    with pytest.raises(InvalidInputError, match="Cannot decode DICOM pixels"):
        medmlx.run(image_path=path, output_dir=tmp_path / "out")


def test_run_maps_decompression_bomb_to_invalid_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Image.DecompressionBombError during decode must raise InvalidInputError."""
    image = write_case(tmp_path, "l8")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)
    with pytest.raises(InvalidInputError):
        medmlx.run(image_path=image, output_dir=tmp_path / "out")


def test_restore_mask_without_square_padding_expands_integer_blocks() -> None:
    """Unpadded restoration expands each model pixel to its exact integer block."""
    probs = np.zeros((CHANNELS, 3, 4), dtype=np.float32)
    decisions = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]], dtype=np.uint8)
    probs[0] = decisions.astype(np.float32)
    mask = restore_mask(
        probs, channel=0, pad_to_square=False, source_size=(12, 6), threshold=0.5
    )
    expected = np.repeat(np.repeat(decisions, 2, axis=0), 3, axis=1)
    np.testing.assert_array_equal(np.asarray(mask), expected)


def test_output_aliasing_input_is_rejected_even_with_overwrite(tmp_path: Path) -> None:
    """Output paths cannot alias the input radiograph even when overwrite=True."""
    output = tmp_path / "out"
    output.mkdir()
    aliased_input = output / medmlx.DISPLAY_NAME
    Image.new("L", (10, 8), 128).save(aliased_input, format="PNG")
    before = aliased_input.read_bytes()
    with pytest.raises(InvalidInputError):
        medmlx.run(image_path=aliased_input, output_dir=output, overwrite=True)
    assert aliased_input.read_bytes() == before


def test_load_models_preserves_runtime_error(
    tmp_path: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RuntimeError from MLX/Metal propagates verbatim instead of wrapping as AssetNotReadyError."""
    import flexray_mlx.mlx_model as mlx_model_mod

    class FakeModel:
        def __init__(self, _bundle: Path) -> None:
            raise RuntimeError("metal command buffer failed")

    monkeypatch.setattr(mlx_model_mod, "FleXrayMlxModel", FakeModel)
    with pytest.raises(RuntimeError, match="metal command buffer failed") as exc_info:
        medmlx.run(
            image_path=write_case(tmp_path, "l8"),
            weights_path=bundle,
            output_dir=tmp_path / "out",
        )
    assert type(exc_info.value) is RuntimeError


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
