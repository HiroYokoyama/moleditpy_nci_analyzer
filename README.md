# NCI Analyzer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25703797.svg)](https://doi.org/10.5281/zenodo.25703797)
[![MoleditPy](https://img.shields.io/badge/MoleditPy->=5.0.0-3577F7)](https://github.com/HiroYokoyama/python_molecular_editor)
[![CI](https://github.com/HiroYokoyama/moleditpy_nci_analyzer/actions/workflows/test.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_nci_analyzer/actions/workflows/test.yml)
[![GitHub Release](https://img.shields.io/github/v/release/HiroYokoyama/moleditpy_nci_analyzer)](https://github.com/HiroYokoyama/moleditpy_nci_analyzer/releases)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_nci_analyzer/total)](https://github.com/HiroYokoyama/moleditpy_nci_analyzer/releases)
[![Python](https://img.shields.io/badge/python->=3.9-blue)](https://www.python.org/)
![License](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue)

Non-covalent interaction (NCI / RDG) analysis plugin for [MoleditPy](https://github.com/HiroYokoyama/python_molecular_editor).

Reads wavefunction files (`.wfn` / `.wfx` from ORCA, Gaussian, etc.), evaluates the
reduced density gradient $\mathrm{RDG}(\mathbf{r})$ and $\mathrm{sign}(\lambda_2)\rho(\mathbf{r})$
on a 3D grid, renders color-mapped RDG isosurfaces in the 3D viewer, and plots
interactive 2D RDG vs. $\mathrm{sign}(\lambda_2)\rho$ scatter diagrams.

![NCI 3D isosurface of the water dimer](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_nci_analyzer/main/img/nci_3d.png)

![NCI 2D scatter plot of the water dimer](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_nci_analyzer/main/img/nci_scatter.png)

## Usage

1. Generate a `.wfn` or `.wfx` file (e.g. `orca_2aim name` for ORCA, `Output=WFN`/`Output=WFX` for Gaussian).
2. Choose **Extensions ▸ NCI Analyzer...** in MoleditPy.
3. Click **Open WFN/WFX File...**, adjust grid spacing/margin if desired, and click **Calculate NCI Grid**.
4. Adjust RDG isovalue, $\rho$ cutoff, color range, colormap, and opacity interactively without recomputing the grid, or open **2D Scatter Plot...** to inspect and export PNG/PDF/SVG/CSV.

## Development

Run tests with:

```bash
python run_tests.py
```

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md).

## Verification

See [tests/README.md](tests/README.md) for test data and independent numerical verification against Multiwfn.
