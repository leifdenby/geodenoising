# geodenoising

This repository will contain tools for applying denoising tools in geophysical
applications, firstly applied to denoising LIDAR observations of water vapour
concentration below cloud in Earth's atmosphere.

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/) and needs
Python >= 3.12 (`.python-version` selects 3.13). `uv.lock` holds the exact
versions; as locked (2026-12-08) these are torch 2.14.1, Lightning 2.6.6,
numpy 2.5.5, xarray 2026.12.0 and xbatcher 0.4.0.

```bash
uv sync
```

This creates `.venv/` with geodenoising (editable) and the `test` and `dev`
dependency groups (pytest, pre-commit, ipython, jupyterlab, nbval). For only
the runtime and test dependencies, use
`uv sync --no-default-groups --group test`.

Which torch build you get depends on the platform (`[tool.uv.sources]` in
`pyproject.toml`):

- **Linux aarch64** (e.g. an NVIDIA DGX Spark / GB10): the CUDA 13.0 build
  (`torch 2.14.1+cu130`) from the PyTorch cu130 index,
  <https://download.pytorch.org/whl/cu130>. It needs an NVIDIA driver that
  supports CUDA 13.0 (driver >= 580). Plain `uv sync` installs it; don't add
  `--index-strategy unsafe-best-match`, which would let uv take PyPI's torch
  built for a newer CUDA instead. To check that the GPU is used:

  ```bash
  uv sync
  uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ```

  This should print `2.14.1+cu130 13.0 True` and the GPU name.
- **Everything else** (x86_64 Linux including CI, macOS, Windows): the
  CPU-only build from <https://download.pytorch.org/whl/cpu>.

To run the pre-commit hooks on each commit:

```bash
uv run pre-commit install
```

The LES benchmark data pipeline (`geodenoising/data/les_benchmark.py`) uses
plain `torch.utils.data` and xbatcher. It replaced the original
`torchdata.datapipes` version, which was checked to yield identical batches
before it was removed (PR #10).

## Running the tests

```bash
uv run pytest
```

## Reproducing the 2022 setup

`requirements/test-2022-12.txt` is kept **only to reproduce the original
2022-12 environment** (Python 3.10, torch 1.13, torchdata 0.5,
pytorch-lightning 1.8). The current code does not run in it; use it with a
checkout from before the upgrade to the current stack (see the file's header
for which commit and how to install it).
