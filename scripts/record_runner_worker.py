"""Run the pinned FleXray preprocessing and UNet in its Torch environment."""

from __future__ import annotations

import importlib
import json
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from PIL import __version__ as pillow_version

type _HostArray = NDArray[np.generic]
type _RealArray = NDArray[np.bool_ | np.integer | np.floating]
type _FloatArray = NDArray[np.float32]


class _TorchTensor(Protocol):
    def numpy(self) -> _FloatArray: ...
    def sigmoid(self) -> _TorchTensor: ...
    def permute(self, *dims: int) -> _TorchTensor: ...
    def __getitem__(self, item: object) -> _TorchTensor: ...


class _TorchModule(Protocol):
    __version__: str

    def set_num_threads(self, threads: int) -> None: ...
    def from_numpy(self, ndarray: _HostArray) -> _TorchTensor: ...
    def inference_mode(self) -> AbstractContextManager[None]: ...


class _TorchNnModule(Protocol):
    def cpu(self) -> _TorchNnModule: ...
    def eval(self) -> _TorchNnModule: ...
    def load_state_dict(
        self, state_dict: Mapping[str, _TorchTensor], strict: bool = True
    ) -> object: ...
    def __call__(self, tensor: _TorchTensor) -> _TorchTensor: ...


class _SafetensorsTorch(Protocol):
    def load_file(self, filename: str, device: str = "cpu") -> Mapping[str, _TorchTensor]: ...


class _PrepInstance(Protocol):
    def prepare(self, path: str) -> _TorchTensor: ...
    def content_box(self, height: int, width: int) -> tuple[int, int, int, int]: ...


class _PrepFactory(Protocol):
    def __call__(
        self, *, normalization_scheme: str, percentiles: tuple[float, float] | None = None
    ) -> _PrepInstance: ...
    def from_metadata(self, metadata: Mapping[str, object]) -> _PrepInstance: ...


class _DicomModule(Protocol):
    def scale_to_unit_range(self, values: _FloatArray) -> _FloatArray: ...


class _UnetModule(Protocol):
    def UNet(self, **kwargs: object) -> _TorchNnModule: ...


def _attr(obj: object, name: str) -> object:
    return getattr(obj, name)


def main() -> None:
    """Write independent outputs for the supplied real radiograph cases."""
    torch = cast(_TorchModule, importlib.import_module("torch"))
    load_file = cast(_SafetensorsTorch, importlib.import_module("safetensors.torch")).load_file
    raw_config: object = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict):
        raise ValueError("Worker config must be a JSON object")
    config = cast(dict[str, object], raw_config)
    source = Path(str(config["source"])) / "src/fxr"
    for name, directory in (
        ("fxr", source),
        ("fxr.inference", source / "inference"),
        ("fxr.models", source / "models"),
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(directory)]
        sys.modules[name] = module
    prep_mod = importlib.import_module("fxr.inference.preprocessing")
    prep_cls = cast(_PrepFactory, prep_mod.ImagePreprocessing)
    load_image_file = cast(
        Callable[[str], Image.Image | _FloatArray], _attr(prep_mod, "_load_image_file")
    )
    scale_integer_range = cast(
        Callable[..., _FloatArray], _attr(prep_mod, "_scale_numpy_integer_range")
    )
    check_pixel_values = cast(
        Callable[[_TorchTensor], _TorchTensor], _attr(prep_mod, "_check_pixel_values")
    )
    dicom = cast(_DicomModule, importlib.import_module("fxr.inference.dicom"))
    unet = cast(_UnetModule, importlib.import_module("fxr.models.unet"))
    torch.set_num_threads(1)
    if torch.__version__.split("+")[0] != "2.6.0":
        raise RuntimeError(f"Expected Torch 2.6.0, got {torch.__version__}")
    output = Path(str(config["output"]))
    metadata = np.asarray(
        json.dumps(
            {
                "flexray_revision": config["revision"],
                "source": "Wikimedia Commons chest radiograph",
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "pillow_version": pillow_version,
                "reference_backend": "torch-cpu",
            }
        )
    )
    paths = cast(Mapping[str, str], config["paths"])
    display: dict[str, _HostArray] = {}
    for case, path in paths.items():
        image = load_image_file(path)
        if isinstance(image, Image.Image):
            image = ImageOps.exif_transpose(image)
            if (
                image.mode in {"RGBA", "LA", "PA"}
                or "transparency" in image.info
                or (image.palette is not None and image.palette.mode == "RGBA")
            ):
                image = Image.alpha_composite(
                    Image.new("RGBA", image.size, (0, 0, 0, 255)), image.convert("RGBA")
                )
            grayscale = image if image.mode in {"1", "L", "I", "I;16", "F"} else image.convert("L")
            pixels: _RealArray = np.array(grayscale, copy=True)
        else:
            pixels = image
        values = scale_integer_range(pixels, source_dtype=pixels.dtype)
        values = check_pixel_values(torch.from_numpy(values)[None, None])[0, 0].numpy()
        if np.issubdtype(pixels.dtype, np.floating) and (values.min() < 0 or values.max() > 1):
            values = dicom.scale_to_unit_range(values)
        display[case] = np.rint(values * 255).astype(np.uint8)
    release_cfg = cast(Mapping[str, object], config["release"])
    release = prep_cls.from_metadata(release_cfg)
    reference: dict[str, _HostArray] = {
        f"display/{case}": image for case, image in display.items() if case != "l8_e2e"
    }
    reference["real_metadata"] = metadata
    reference["prepared/l8/release"] = release.prepare(paths["l8"]).numpy()
    percentile_input = torch.from_numpy(
        np.load(str(config["percentile_input"]), allow_pickle=False)
    )
    percentile_pairs = cast(Sequence[Sequence[float]], config["percentile_pairs"])
    for index, pair in enumerate(percentile_pairs):
        normalizer = prep_cls(
            normalization_scheme="percentile_minmax", percentiles=(pair[0], pair[1])
        )
        normalize_tensor = cast(
            Callable[[_TorchTensor], _TorchTensor], _attr(normalizer, "_normalize_tensor")
        )
        reference[f"percentile_minmax/{index}"] = normalize_tensor(percentile_input).numpy()
    for case in ("l8", "i16", "dicom_cr", "float_tiff", "bit", "rgba", "exif", "dicom_ct"):
        reference[f"restore/{case}/display"] = display[case]
    np.savez_compressed(output / "runner_reference.npz", allow_pickle=False, **reference)
    variants: dict[str, _HostArray] = {"real_metadata": metadata}
    variant_settings = cast(Mapping[str, Mapping[str, object]], config["variants"])
    for case, path in paths.items():
        if case == "l8_e2e":
            continue
        for variant, settings in variant_settings.items():
            variants[f"prepared/{case}/{variant}"] = (
                prep_cls.from_metadata(settings).prepare(path).numpy()
            )
    np.savez_compressed(output / "runner_preprocessing.npz", allow_pickle=False, **variants)
    model_config = dict(cast(Mapping[str, object], config["model"]))
    model_config.pop("_class")
    model = unet.UNet(**model_config).cpu().eval()
    model.load_state_dict(load_file(str(config["weights"]), device="cpu"), strict=True)
    prepared = release.prepare(paths["l8_e2e"])
    with torch.inference_mode():
        logits = model(prepared)
        probabilities = logits.sigmoid()
    channel = probabilities[0, 0].numpy()
    box = release.content_box(120, 90)
    np.savez_compressed(
        output / "runner_run.npz",
        prepared=prepared.numpy(),
        logits_channel=logits[0, 0].numpy(),
        probabilities_channel=channel,
        display=display["l8_e2e"],
        content_box=np.asarray(box),
        real_metadata=metadata,
    )
    np.savez_compressed(
        output / "flexray_full.npz",
        images=prepared.numpy(),
        output_nhwc=logits.permute(0, 2, 3, 1).numpy(),
        real_metadata=metadata,
    )


if __name__ == "__main__":
    main()
