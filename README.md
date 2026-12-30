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
reduced density gradient RDG(r) and sign(λ₂)ρ(r)
on a 3D grid, renders color-mapped RDG isosurfaces in the 3D viewer, and plots
interactive 2D RDG vs. sign(λ₂)ρ scatter diagrams.

![NCI 3D isosurface of two stacked adenine–thymine pairs](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_nci_analyzer/main/img/nci_3d.png)

![NCI 2D scatter plot of two stacked adenine–thymine pairs](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_nci_analyzer/main/img/nci_scatter.png)

The pictures show [`examples/adenine_thymine_stack.wfn`](examples/adenine_thymine_stack.wfn): two stacked
adenine–thymine pairs (methylated, 72 atoms), B3LYP-D3(BJ)/def2-SVP on an r2SCAN-3c geometry, calculated with ORCA.

## Usage

1. Generate a `.wfn` or `.wfx` file (e.g. `orca_2aim name` for ORCA, `Output=WFN`/`Output=WFX` for Gaussian).
2. Choose **Analysis ▸ Wavefunction ▸ NCI Analyzer...** in MoleditPy.
3. Click **Open WFN/WFX File...**, adjust grid spacing/margin if desired, and click **Calculate NCI Grid**.
4. Adjust RDG isovalue, ρ cutoff, color range, colormap, and opacity interactively without recomputing the grid, or open **2D Scatter Plot...** to inspect and export PNG/PDF/SVG/CSV.

## Development

Run tests with:

```bash
python run_tests.py
```

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md).

## Verification

ρ, RDG and sign(λ₂)ρ were compared with Multiwfn 3.8(dev), update of 8 December 2024, at every
point of the same grid for 25 wavefunctions, mostly from ORCA and Gaussian: closed and open shells, MP2
densities, molecules of up to 112 atoms, HI and four f-block compounds with an effective core
potential, and seven transition-metal and actinide complexes.
All values agree within the six digits that Multiwfn prints (5 × 10⁻⁶) where ρ > 10⁻⁵. The surfaces,
their colours and the scatter plots are the same as those from its cube files.
Near heavy atoms whose core electrons are not in the file, the values differ from Multiwfn, which
adds a core density; the plugin leaves that region out of the surface.
See [tests/README.md](tests/README.md) for all numbers, the deviations and the test data.
