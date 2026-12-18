
# spiral-selfcal

**Self-calibrating 2D spiral MRI reconstruction**

A portfolio research project implementing a differentiable, low-dimensional
gradient-system model estimated from raw k-space data inside an unrolled
reconstruction network (MoDL-style). The scientific core (gradient model,
CG solver, self-calibration network) is left as documented stubs for
learning purposes; all other infrastructure is real, working code.

## Research Question

Can a low-dimensional, differentiable gradient-system model (including delay,
eddy-current exponentials, and low-pass filtering) be estimated from raw
spiral k-space data and incorporated into an unrolled MoDL-style reconstruction
network to improve image quality versus classical parallel imaging baselines?

## Status Checklist

| Week | Milestone |
|------|-----------|
| 1 | Skeleton + CI green |
| 2 | CG-SENSE reproduction |
| 3 | Gradient model (stub) |
| 4 | Simulator + classical baseline |
| 5 | Unrolled network (stub) |
| 6 | Mismatch study |
| 7–8 | Self-calibration (stub) |
| 9–10 | Real 7T data |
| 11 | MRD server + Docker |
| 12 | Report + release |

## Quickstart

```bash
# 1. Install dependencies
uv sync

# 2. Run a quick simulation
uv run selfcal simulate --img-size 64 --n-coils 4

# 3. Train a model (stub)
uv run selfcl train --config configs/train_local_128.yaml

# 4. Generate documentation
uv run mkdocs serve
```

## Project Structure

```text
spiral-selfcal/
├── src/selfcal/           # Python package (src layout)
│   ├── __init__.py        # version via importlib.metadata
│   ├── config.py          # pydantic models: SimConfig, ModelConfig, TrainConfig
│   ├── cli.py             # typer app: download, simulate, train, evaluate, serve
│   ├── physics/
│   │   ├── trajectories.py    # spiral generation (working)
│   │   ├── gradient_model.py  # STUB
│   │   ├── operators.py       # working NUFFT SENSE operator
│   │   └── coils.py           # working simulated coil maps
│   ├── data/
│   │   ├── download.py        # download RRSG/IXI datasets
│   │   ├── ixi.py             # NIfTI -> normalized complex slices
│   │   ├── ismrmrd_io.py      # read ISMRMRD HDF5
│   │   └── simulate.py        # torch Dataset (stub-friendly)
│   ├── recon/
│   │   ├── cg_sense.py        # STUB: CG-SENSE solver
│   │   ├── unrolled.py        # working minimal MoDL
│   │   └── selfcal.py         # STUB: self-calibrated unrolled
│   ├── metrics.py           # nrmse, psnr, ssim (torch), with tests
│   ├── train.py             # working training loop
│   ├── evaluate.py          # working evaluation
│   └── server/
│       └── selfcal_mrd.py     # stub for python-ismrmrd-server
├── configs/               # YAML config files
├── tests/                 # pytest suite (xfails allowed)
├── notebooks/             # Colab bootstrap + exploration
├── docker/                # Dockerfiles
├── .github/               # CI/CD workflows
└── docs/                  # mkdocs documentation
```
## Data Sources

| Data | Use | Access |
|---|---|---|
| **IXI brain** (T1, T2, PD, NIfTI) | Ground-truth images for simulation: add synthetic smooth phase and simulated coil maps | Open download, no account, CC BY-SA 3.0, acknowledge the source ([IXI](https://brain-development.org/ixi-dataset/)). Do not commit data to Git. |
| **ISMRM RRSG CG-SENSE data** (radial brain/heart, spiral brain) | First reproduction benchmark | Zenodo, 281 MB total ([Zenodo](https://zenodo.org/records/3975887)), reference code ([GitHub](https://github.com/ISMRM/rrsg_challenge_01)) |
| **ETH 7T spiral fMRI (SPIFI_0007)** | Real-data validation: contains both the nominal and the field-monitored trajectory, plus B0 and coil maps | ETH Research Collection, CC BY 4.0 Share-Alike ([Data in Brief](https://pmc.ncbi.nlm.nih.gov/articles/PMC8968017/), [download](https://doi.org/10.3929/ethz-b-000487412)) |
| fastMRI brain (optional) | Larger training set | Requires an application with institutional affiliation; research or education use only ([fastMRI](https://fastmri.med.nyu.edu/)). 

## Requirements

- Python 3.11 or 3.12
- `uv` for environment and lockfile management
- See `pyproject.toml` for full dependency list

## License

Apache-2.0
