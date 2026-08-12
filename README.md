# cnn-activations

Research code for visualizing and analyzing **dead ReLU neurons** in convolutional neural networks — neurons whose activation never leaves zero across an entire dataset.

Given any PyTorch model and a DataLoader, the `visualization()` function propagates the data through the model, measures which neurons never activate, and overlays the result directly on the model's architecture graph (built with [torchview](https://github.com/mert-kurttutan/torchview)).

## Case studies

- **SmallCNN** (`notebooks/cifar10.ipynb`) — a small CNN trained on a binary subset of CIFAR-10 (cats vs. dogs).
- **GMIC** (`notebooks/view2_GMIC.ipynb`) — [GMIC](https://github.com/nyukat/GMIC) (Shen et al., 2021), a multiple-instance-learning CNN for breast-cancer screening, used with its released pretrained weights (no fine-tuning).

## Repository structure

cnn-activations/

├── viz_utils.py # shared visualization logic (used by both notebooks)

├── notebooks/

│ ├── cifar10.ipynb # SmallCNN case study

│ └── view2_GMIC.ipynb # GMIC case study

├── figures/ # generated architecture figures

└── docs/ # notes and references

## Setup

```bash
pip install torch torchvision torchview matplotlib pillow numpy tqdm
```
Graphviz must also be installed on the system (`apt install graphviz` / `brew install graphviz`).

CIFAR-10 downloads automatically via `torchvision`. To run the GMIC notebook, clone the [nyukat/GMIC](https://github.com/nyukat/GMIC) repository into a `GMIC/` folder at the repo root, and place the pretrained weights and sample images as expected by the notebook (see `GMIC/models/` and `GMIC/sample_data/images/`).

## Usage

Each notebook trains (or loads) its model, then calls:
```python
from viz_utils import visualization
visualization(model, dataloader, with_activation=True)
```
which saves an annotated architecture figure to `figures/`, highlighting layers containing dead neurons along with their count and percentage.
