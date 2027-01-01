<div align="center">

# FleXray

Segment anatomical structures in radiographs.

[![PyPI](https://img.shields.io/pypi/v/flexray-mlx)](https://pypi.org/project/flexray-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/flexray-mlx)](https://pypi.org/project/flexray-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/flexray-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/flexray-mlx/blob/v0.4.1/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/flexray-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/flexray-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/flexray-mlx/main/docs/showcase.png" alt="Chest radiograph with lung, heart and individual rib segmentations" width="100%"></a>

<sub>Lung, heart and rib masks on Mikael Häggström’s [chest radiograph](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_%28PA%29_chest_radiograph_%28X-ray%29.jpg), CC0.</sub>

[Model guide](https://medmlx.org/models/flexray-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/flexray-mlx) · [Original model](https://github.com/VictorButoi/FleXray)

</div>

| Input | Output |
| :--- | :--- |
| Raster image or single-frame DICOM | Structure masks and probabilities |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `flexray` | 2.0 GB for all five ensemble members | 1.2 GB | 1929×2207 chest radiograph, default single model |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "flexray-mlx>=0.4.1"
```

## Run

```python
from flexray_mlx import run

result = run(image_path="chest.png", output_dir="out")
print(result["outputs"]["mask"])
```

Use `label_name` to select a structure.

| `ensemble` | Weights |
| :--- | :--- |
| `False` (default) | Runs the flagship `flux0375` |
| `True` | Averages all five members |

Both modes use one download from `MedMLX/flexray-mlx` on first use, which holds all five
members; `medmlx setup flexray`, from the [MedMLX](https://github.com/MedMLX/flexray-mlx#use-with-medmlx)
install, downloads it ahead of time. A local `weights_path` folder holds `ensemble.json` and
`members/<member>/{config.yml,label_schema.json,model.safetensors,preprocessing.json}` for
each member that runs.

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One radiograph: an image Pillow reads (PNG, TIFF, ...) or a single-frame 2D DICOM. 16-bit images must be grayscale: the unreleased development version rejects 16-bit color, while 0.4.1 reads only its high byte |
| `output_dir` | Output directory, created if missing |
| `weights_path` | Optional bundle folder, as above |
| `label_name` | Structure to threshold into the mask, `lungs` by default (any label, such as `heart`, `rib_5` or `vertebra_l1`) |
| `ensemble` | `False` by default; `True` averages all five released members |
| `threshold` | Probability cutoff in [0, 1], 0.5 by default |
| `tta_samples` | Passes per member, 1 by default: one plain view plus augmented views |
| `tta_seed` | `None` by default, unseeded as in FleXray; an integer reproduces Torch CPU augmentation draws |
| `normalization_scheme` | `None` keeps the bundle's; or `none`, `minmax`, `percentile_minmax` or `standardize` |
| `overwrite` | `False` by default; existing outputs are replaced only when `True` |
| `member_residency` | `all` by default; `one` loads one member at a time and uses temporary files only for multiple views. Both give identical results |

- **DICOM:** files end in `.dcm` or `.dicom` (any case), or have no suffix and `DICM`
  at byte 128; other suffixes, such as `.ima`, are read as raster images.

| Output | File | Content |
| --- | --- | --- |
| `mask` | `source_image_label.png` | uint8 0/1 mask of the selected structure on the source pixel grid |
| `preview` | `source_image.png` | 8-bit grayscale source the mask overlays |
| `probabilities` | `probabilities.npy` | float32 61×256×256 sigmoid probabilities on the padded model grid |
| `metadata` | `prediction.json` | Labels, selected channel, threshold, members and content box |

- **Source-grid PNGs:** FleXray thresholds on the model grid and exports no source-grid
  images; the PNGs are a MedMLX addition. The mask is thresholded first, then resized
  with nearest neighbor to the padded canvas and unpadded, which inverts the
  preprocessing geometry, so no new decisions come from interpolation.
- **Return value** — `result["outputs"]` holds the paths under `mask`, `preview`,
  `probabilities` and `metadata`. Use `mask` for an overlay on the original image.
  The probability array uses the padded model grid. `result["artifacts"]` describes
  each grid and `result["details"]` holds run metadata.

| Error | Raised when |
| :--- | :--- |
| `AssetNotReadyError` | Assets are missing or incompatible |
| `InvalidInputError` | Inputs are invalid or outputs already exist |
| `ModelExecutionError` | Probabilities are non-finite; raised before anything is written |

**Ensemble members.** The [pinned bundle](https://huggingface.co/MedMLX/flexray-mlx/tree/0d3ce0d9055b7fcb245a16b66d0acb8c4f6fa4ae)
holds `flux0375`, `flux000`, `flux025`, `flux050` and `flux075`, in the order its `ensemble.json` lists.

**Augmentation and normalization.** Augmented views follow FleXray's `tta_v3` chain:
flips, inversion, CLAHE or gamma, contrast, sharpness and Gaussian noise. Negative
normalized pixels are clamped to zero before gamma so augmented views stay finite.

### Limits

- **Modality:** Accepting a file does not mean the model suits its modality.
- **Normalization:** The released weights were trained with percentile normalization; other schemes are not validated.
- **Output paths** must differ from each other, the input and the bundle files,
  including links, even with `overwrite`.

### Several radiographs

`load_model` loads the network on the first image and releases it when the context closes. Set `weights_path`, `ensemble` and `member_residency` once.
With `ensemble=True` and `member_residency="one"`, each image loads the five
members in turn to limit memory use.

```python
from flexray_mlx import load_model

with load_model() as model:
    for name in ("chest1", "chest2"):
        result = model.run(image_path=f"{name}.png", output_dir=f"out/{name}")
        print(result["outputs"]["mask"])
```

### Python API

```python
from pathlib import Path

import numpy as np
from flexray_mlx import FleXrayMlxModel

model = FleXrayMlxModel(Path("flexray/members/flux0375"))
logits = model(np.zeros((1, 1, 256, 256), dtype=np.float32))  # Bx1x256x256 -> Bx61x256x256
```

- The member folder needs the released `config.yml` and `model.safetensors`. Loading
  verifies that every tensor in `model.safetensors` is finite float32 under the released
  names and shapes and converts convolution weights to MLX layout.
- Inputs are prepared images; preparation, sigmoid, ensembling, TTA and source-grid
  restoration are up to you.
- `flexray_mlx.tta.predict_with_tta(forward_fn, images, tta_samples=..., seed=..., normalizer=...)`
  takes one or more forward callables and already normalized float32 BxCxHxW images, and
  returns `(logits, probabilities)`. Pass the `normalize` method of
  `flexray_mlx.medmlx.ImagePreprocessing` as `normalizer` to follow the bundle.
  `flexray_mlx.tta.tta_probabilities` takes the same arguments and returns only the
  probabilities.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `flexray` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.17.0"
medmlx doctor flexray
medmlx describe flexray
```

Check the selected structure in `outputs/cli-xray/prediction.json` before using `source_image_label.png`.

```sh
medmlx run flexray image_path=chest.png output_dir=outputs/cli-xray
```

## License

[Apache-2.0](https://github.com/MedMLX/flexray-mlx/blob/v0.4.1/LICENSE). See [third-party notices](https://github.com/MedMLX/flexray-mlx/blob/v0.4.1/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms. FleXray weights are noncommercial (CC-BY-NC-4.0).
