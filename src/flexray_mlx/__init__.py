"""Radiograph anatomy segmentation with FleXray in native MLX.

``run`` segments one radiograph. ``load_model`` reuses the network across images.
The package and MedMLX declaration import MLX only when inference needs it.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flexray_mlx.medmlx import load_model as load_model
    from flexray_mlx.medmlx import run as run
    from flexray_mlx.mlx_model import FleXrayMlxModel as FleXrayMlxModel

__all__ = ["FleXrayMlxModel", "load_model", "run"]

try:
    __version__ = version("flexray-mlx")
except PackageNotFoundError:
    __version__ = "0.0.0"

_EXPORTS = {
    "FleXrayMlxModel": "flexray_mlx.mlx_model",
    "load_model": "flexray_mlx.medmlx",
    "run": "flexray_mlx.medmlx",
}


def __getattr__(name: str) -> object:
    """Load a public name from its module on first access and cache it."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value
