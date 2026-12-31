"""Released FleXray bundle layout admission and metadata reading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from medmlx_core.errors import AssetNotReadyError

from flexray_mlx._preprocessing import ImagePreprocessing
from flexray_mlx._types import JsonValue

MEMBERS = ("flux0375", "flux000", "flux025", "flux050", "flux075")
CHANNELS = 61
BUNDLE_FILES = (
    "config.yml",
    "label_schema.json",
    "model.safetensors",
    "preprocessing.json",
)
WEIGHTS_HINT = (
    "Omit weights_path to download MedMLX/flexray-mlx (all five members), or pass a "
    "FleXray snapshot directory holding ensemble.json and members/<name>/{config.yml,"
    "model.safetensors,label_schema.json,preprocessing.json}."
)


@dataclass(frozen=True, slots=True)
class AdmittedBundle:
    """Admitted ensemble members and their shared metadata.

    Attributes:
        bundles: Member directories under ``<root>/members``: the flagship only, or
            all five in ``MEMBERS`` order.
        labels: The 61 label names in probability channel order.
        preprocessing: Shared settings before any per-image overrides.
    """

    bundles: tuple[Path, ...]
    labels: tuple[str, ...]
    preprocessing: ImagePreprocessing


def missing_asset(path: Path) -> AssetNotReadyError:
    """Construct the standard missing-model-asset error for a path."""
    return AssetNotReadyError(
        f"Missing FleXray asset: {path}", reason=f"missing {path}", hint=WEIGHTS_HINT
    )


def read_json(path: Path) -> JsonValue:
    """Read a JSON model asset and classify missing or malformed files."""
    if not path.is_file():
        raise missing_asset(path)
    try:
        return cast(JsonValue, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AssetNotReadyError(
            f"Unreadable FleXray asset {path}: {error}",
            reason=f"unreadable {path}",
            hint=WEIGHTS_HINT,
        ) from error


def admit_bundle(root: Path, *, ensemble: bool) -> AdmittedBundle:
    """Check the pinned ensemble layout, labels and shared preprocessing.

    Only the members that will run are inspected: the flagship alone, or all five
    when ``ensemble`` is true. Tensor contents are not read here; the network
    loads them and validates tensor use during inference. These checks do not
    establish the identity or origin of the bundle or checkpoint.

    Raises:
        AssetNotReadyError: A file is missing or unreadable, the ensemble layout
            differs from the pinned release, members disagree on labels or
            preprocessing, or the label list is not 61 names starting with
            ``background``.
    """

    if not root.is_dir():
        raise missing_asset(root)
    raw_manifest = read_json(root / "ensemble.json")
    if not isinstance(raw_manifest, dict):
        raise AssetNotReadyError(
            "FleXray ensemble.json is malformed",
            reason="malformed ensemble.json",
            hint=WEIGHTS_HINT,
        )
    raw_members = raw_manifest.get("members")
    flagship = raw_manifest.get("flagship")
    if not isinstance(raw_members, list):
        raise AssetNotReadyError(
            "FleXray ensemble.json is malformed",
            reason="malformed ensemble.json",
            hint=WEIGHTS_HINT,
        )
    try:
        listed = tuple(
            Path(str(item["subfolder"])).name
            for item in raw_members
            if isinstance(item, dict)
        )
    except (KeyError, TypeError) as error:
        raise AssetNotReadyError(
            "FleXray ensemble.json is malformed",
            reason="malformed ensemble.json",
            hint=WEIGHTS_HINT,
        ) from error
    if len(listed) != len(raw_members):
        raise AssetNotReadyError(
            "FleXray ensemble.json is malformed",
            reason="malformed ensemble.json",
            hint=WEIGHTS_HINT,
        )
    if flagship != "members/flux0375" or listed != MEMBERS:
        raise AssetNotReadyError(
            "FleXray ensemble layout differs from the pinned release",
            reason="unpinned ensemble layout",
            hint=WEIGHTS_HINT,
        )
    members = MEMBERS if ensemble else MEMBERS[:1]
    bundles = tuple(root / "members" / name for name in members)
    reference_schema: JsonValue = None
    reference_preprocessing: JsonValue = None
    for bundle in bundles:
        for name in BUNDLE_FILES:
            if not (bundle / name).is_file():
                raise missing_asset(bundle / name)
        schema = read_json(bundle / "label_schema.json")
        preprocessing = read_json(bundle / "preprocessing.json")
        if bundle == bundles[0]:
            reference_schema, reference_preprocessing = schema, preprocessing
        elif schema != reference_schema or preprocessing != reference_preprocessing:
            raise AssetNotReadyError(
                "FleXray ensemble members disagree on labels or preprocessing",
                reason="inconsistent ensemble members",
                hint=WEIGHTS_HINT,
            )
    raw_names = reference_schema.get("label_names") if isinstance(reference_schema, dict) else None
    if not isinstance(raw_names, list):
        raise AssetNotReadyError(
            "FleXray released label schema has no label list",
            reason="malformed label_schema.json",
            hint=WEIGHTS_HINT,
        )
    labels = tuple(str(name) for name in raw_names)
    if len(labels) != CHANNELS or labels[0] != "background":
        raise AssetNotReadyError(
            "FleXray released label schema is invalid",
            reason="invalid label_schema.json",
            hint=WEIGHTS_HINT,
        )
    try:
        if not isinstance(reference_preprocessing, dict):
            raise ValueError("expected a JSON object")
        settings = ImagePreprocessing.from_metadata(reference_preprocessing)
    except (TypeError, ValueError) as error:
        raise AssetNotReadyError(
            f"Unsupported FleXray preprocessing.json: {error}",
            reason="unsupported preprocessing.json",
            hint=WEIGHTS_HINT,
        ) from error
    return AdmittedBundle(bundles=bundles, labels=labels, preprocessing=settings)
