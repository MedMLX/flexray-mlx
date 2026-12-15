"""Run pinned FleXray TTA and normalization on supplied X-ray inputs."""

from __future__ import annotations

import importlib
import json
import sys
import types
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from PIL import __version__ as pillow_version

type _Array = NDArray[np.generic]


class _TorchTensor(Protocol):
    def numpy(self) -> _Array: ...
    def repeat(self, *sizes: int) -> _TorchTensor: ...
    def __getitem__(self, item: object) -> _TorchTensor: ...


class _TorchModule(Protocol):
    __version__: str

    def set_num_threads(self, threads: int) -> None: ...
    def manual_seed(self, seed: int) -> None: ...
    def from_numpy(self, ndarray: _Array) -> _TorchTensor: ...


class _FunctionalModule(Protocol):
    def conv2d(
        self, input: _TorchTensor, weight: _TorchTensor, bias: _TorchTensor, padding: int = 0
    ) -> _TorchTensor: ...


class _PrepInstance(Protocol):
    def prepare(self, path: str) -> _TorchTensor: ...
    def content_box(self, height: int, width: int) -> tuple[int, int, int, int]: ...


class _PrepModule(Protocol):
    def ImagePreprocessing(
        self,
        *,
        normalization_scheme: str,
        percentiles: tuple[float, float] | None = None,
        eps: float = 1e-8,
    ) -> _PrepInstance: ...


def _attr(obj: object, name: str) -> object:
    return getattr(obj, name)


def main() -> None:
    """Evaluate source augmentations and ensembles in the pinned Torch runtime."""
    torch = cast(_TorchModule, importlib.import_module("torch"))
    functional = cast(_FunctionalModule, importlib.import_module("torch.nn.functional"))
    raw_config: object = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict):
        raise ValueError("Worker config must be a JSON object")
    config = cast(dict[str, object], raw_config)
    source = Path(str(config["source"])) / "src/fxr"
    for name, directory in (("fxr", source), ("fxr.inference", source / "inference")):
        module = types.ModuleType(name)
        module.__path__ = [str(directory)]
        sys.modules[name] = module
    tta_mod = importlib.import_module("fxr.inference.tta")
    augment_batch = cast(
        Callable[[_TorchTensor], tuple[_TorchTensor, _TorchTensor]],
        _attr(tta_mod, "_augment_batch"),
    )
    clahe_fn = cast(Callable[..., _TorchTensor], _attr(tta_mod, "_clahe"))
    predict_with_tta = cast(
        Callable[..., tuple[_TorchTensor, _TorchTensor]], _attr(tta_mod, "_predict_with_tta")
    )
    prep = cast(_PrepModule, importlib.import_module("fxr.inference.preprocessing"))
    if torch.__version__.split("+")[0] != "2.6.0":
        raise RuntimeError(f"Expected Torch 2.6.0, got {torch.__version__}")
    torch.set_num_threads(1)
    with np.load(str(config["inputs"]), allow_pickle=False) as archive:
        inputs: dict[str, _Array] = dict(archive)
    output = Path(str(config["output"]))
    meta = np.asarray(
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
    transforms: dict[str, _Array] = {"real_metadata": meta}
    torch.manual_seed(0)
    for index in range(16):
        view, flip = augment_batch(torch.from_numpy(inputs["image"]))
        transforms[f"view/{index}"], transforms[f"flip/{index}"] = view.numpy(), flip.numpy()
    for index in range(4):
        transforms[f"clahe/{index}"] = clahe_fn(
            torch.from_numpy(inputs[f"clahe/{index}"]), clip_limit=1.4, grid_size=(8, 8)
        ).numpy()
    for key, value in inputs.items():
        if key.startswith("standardize/"):
            eps = 1e-3 if key.endswith("near_constant") else 1e-8
            normalizer = prep.ImagePreprocessing(normalization_scheme="standardize", eps=eps)
            normalize_tensor = cast(
                Callable[[_TorchTensor], _TorchTensor], _attr(normalizer, "_normalize_tensor")
            )
            transforms[key] = normalize_tensor(torch.from_numpy(value)).numpy()
    np.savez_compressed(output / "tta_transforms.npz", allow_pickle=False, **transforms)

    def forward(seed: int) -> Callable[[_TorchTensor], _TorchTensor]:
        weight = torch.from_numpy(inputs[f"weight/{seed}"])
        bias = torch.from_numpy(inputs[f"bias/{seed}"])
        return lambda image: functional.conv2d(image, weight, bias, padding=1).repeat(1, 61, 1, 1)

    predictions: dict[str, _Array] = {"real_metadata": meta}
    cases = cast(Sequence[tuple[str, int, int, int, str]], config["cases"])
    seeds = cast(Sequence[int], config["seeds"])
    for name, seed, samples, members, scheme in cases:
        normalizer = prep.ImagePreprocessing(
            normalization_scheme=scheme,
            percentiles=(0.5, 99.5) if scheme == "percentile_minmax" else None,
        )
        normalize_tensor = cast(
            Callable[[_TorchTensor], _TorchTensor], _attr(normalizer, "_normalize_tensor")
        )
        image = normalize_tensor(torch.from_numpy(inputs["image"]))
        logits, probabilities = predict_with_tta(
            [forward(s) for s in seeds[:members]],
            image,
            mode="multilabel",
            tta_samples=samples,
            seed=seed,
            normalizer=normalize_tensor,
        )
        predictions[f"logits/{name}"] = logits[:, :1].numpy()
        predictions[f"probabilities/{name}"] = probabilities[:, :1].numpy()
    np.savez_compressed(output / "tta_predictions.npz", allow_pickle=False, **predictions)
    for scheme in ("percentile_minmax", "standardize"):
        normalizer = prep.ImagePreprocessing(
            normalization_scheme=scheme,
            percentiles=(0.5, 99.5) if scheme == "percentile_minmax" else None,
        )
        normalize_tensor = cast(
            Callable[[_TorchTensor], _TorchTensor], _attr(normalizer, "_normalize_tensor")
        )
        prepared = normalizer.prepare(str(config["image"]))
        _, probabilities = predict_with_tta(
            [forward(s) for s in seeds],
            prepared,
            mode="multilabel",
            tta_samples=2,
            seed=0,
            normalizer=normalize_tensor,
        )
        scheme_payload: dict[str, _Array] = {
            f"runner/{scheme}/prepared": prepared.numpy(),
            f"runner/{scheme}/probabilities": probabilities[0, 0].numpy(),
            f"runner/{scheme}/content_box": np.asarray(normalizer.content_box(37, 53)),
        }
        np.savez_compressed(
            output / f"tta_runner_{scheme}.npz",
            allow_pickle=False,
            real_metadata=meta,
            **scheme_payload,
        )


if __name__ == "__main__":
    main()
