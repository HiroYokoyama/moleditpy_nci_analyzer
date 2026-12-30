# Test data and notices

## Sample outputs

The files in `sample_outputs/` come from calculations of small, well-known molecules:

| Files | Origin |
|---|---|
| `water_dimer.wfn`, `benzene.wfn`, `cubane.wfn`, `h2o_631gd.wfn` | ORCA 6.1.1, written by `orca_2aim` from the converged orbitals |
| `water_dimer.out` | output of the same job, passed through `sanitize_orca_output.py` |
| `h2o_mp2.wfn` | Gaussian 16, natural orbitals of the relaxed MP2 density |
| `caffeine.wfn.gz` | ORCA 6.1.1, B3LYP-D3/def2-SVP, optimized; compressed |
| `gaussian_hi_lanl2dz.wfx` | Gaussian 16, B3LYP/LANL2DZ, with the core density of iodine |
| `ch3i_nh3_lanl2dz.wfn`, `i2_pyridine_lanl2dz.wfn`, `pbme4_lanl2dz.wfn` | Gaussian 16, B3LYP-D3(BJ), optimized geometries; LANL2DZ on I and Pb, 6-31G(d) on the other atoms; no core density |
| `gamess_bih3_sbkjc.wfn` | GAMESS, SBKJC core potential on Bi; no core density |

`test_fixture_privacy.py` checks that they name no user, machine or path.

The automated tests compare with finite differences of the electron density and its
gradient/Hessian. `test_values_printed_by_multiwfn` also compares ρ, RDG and sign(λ₂)ρ at 36
points with single numbers printed by Multiwfn. No test needs Multiwfn itself.

## Notice: comparison with Multiwfn

The numbers below were measured with Multiwfn 3.8(dev), update of 8 December 2024. No code of
Multiwfn is included in or distributed with this plugin, and its author has not reviewed or
endorsed it.

### Values on a grid

Multiwfn read the grid from a cube file of the plugin, and ρ, RDG and sign(λ₂)ρ were compared at
every point (`RDG_maxrho = 0`, margin 3 bohr). The deviations are the largest relative ones where
ρ > 10⁻⁵. Multiwfn prints six significant digits, so rounding alone gives up to 5 × 10⁻⁶.

| Molecule | Level of theory | Program | Points, spacing (bohr) | ρ | RDG | sign(λ₂)ρ | Points with another sign |
|---|---|---|---|---|---|---|---|
| Water dimer | RHF/6-311++G(d,p) | ORCA | 43 × 28 × 30, 0.31 | 4.9 × 10⁻⁶ | 5.0 × 10⁻⁶ | 4.9 × 10⁻⁶ | 0 |
| Benzene | RHF/6-31G(d) | ORCA | 45 × 42 × 19, 0.35 | 5.0 × 10⁻⁶ | 4.9 × 10⁻⁶ | 5.0 × 10⁻⁶ | 0 |
| Cubane | RHF/6-31G(d) | ORCA | 32 × 32 × 32, 0.37 | 4.8 × 10⁻⁶ | 4.9 × 10⁻⁶ | 4.8 × 10⁻⁶ | 0 |
| Triplet CH₂ | UHF/6-31G(d) | ORCA | 26 × 42 × 30, 0.24 | 4.9 × 10⁻⁶ | 5.0 × 10⁻⁶ | 4.9 × 10⁻⁶ | 0 |
| Water | MP2/6-311++G(d,p), relaxed density | Gaussian | 28 × 40 × 32, 0.23 | 5.0 × 10⁻⁶ | 5.0 × 10⁻⁶ | 5.0 × 10⁻⁶ | 0 |
| Ozone | MP2/6-311++G(d,p), relaxed density | Gaussian | 26 × 44 × 32, 0.24 | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 0 |
| HI, core density in the file | B3LYP/LANL2DZ | Gaussian | 29 × 29 × 43, 0.22 | 4.9 × 10⁻⁶ | 5.0 × 10⁻⁶ | 4.9 × 10⁻⁶ | 0 |
| HI, core density in the file | B3LYP/def2-SVP | Gaussian | 29 × 29 × 43, 0.22 | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 0 |
| Ferrocene | PBE0/def2-SVP | ORCA | 34 × 35 × 30, 0.43 | 5.0 × 10⁻⁶ | 5.0 × 10⁻⁶ | 5.0 × 10⁻⁶ | 0 |
| OsO₄ | PBE/DKH-def2-SVP | ORCA | 33 × 33 × 33, 0.31 | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 0 |
| [IrCl₆]³⁻ | PBE/DKH-def2-SVP | ORCA | 33 × 33 × 33, 0.48 | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 7 |
| NpF₆, doublet | PBE/DKH-def2-SVP | ORCA | 33 × 33 × 33, 0.43 | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 0 |
| [Mn(H₂O)₆]²⁺, sextet | PBE0/def2-SVP | ORCA | 33 × 33 × 33, 0.53 | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 237 |
| Ni(CO)₄ | PBE0/def2-SVP | ORCA | 33 × 33 × 33, 0.40 | 4.9 × 10⁻⁶ | 5.0 × 10⁻⁶ | 4.9 × 10⁻⁶ | 0 |
| [Co(CN)₆]³⁻ | PBE/DKH-def2-SVP | ORCA | 32 × 32 × 32, 0.57 | 4.9 × 10⁻⁶ | 4.7 × 10⁻⁶ | 4.9 × 10⁻⁶ | 8 |
| Naphthalene | B3LYP-D3/def2-SVP | ORCA | 46 × 37 × 21, 0.44 | 5.0 × 10⁻⁶ | 5.0 × 10⁻⁶ | 5.0 × 10⁻⁶ | 3 |
| Aspirin (21 atoms) | B3LYP-D3/def2-SVP | ORCA | 42 × 37 × 23, 0.52 | 4.9 × 10⁻⁶ | 5.0 × 10⁻⁶ | 4.9 × 10⁻⁶ | 443 |
| Benzene dimer (24 atoms) | B3LYP-D3/def2-SVP | ORCA | 39 × 33 × 27, 0.48 | 5.0 × 10⁻⁶ | 4.9 × 10⁻⁶ | 5.0 × 10⁻⁶ | 32 |
| Caffeine (24 atoms) | B3LYP-D3/def2-SVP | ORCA | 42 × 38 × 22, 0.49 | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 4.9 × 10⁻⁶ | 9 |
| Tetraphenylporphyrin (78 atoms) | BP86/def2-SVP | ORCA | 42 × 43 × 19, 0.95 | 4.9 × 10⁻⁶ | 5.0 × 10⁻⁶ | 4.9 × 10⁻⁶ | 856 |
| Peptide of ten alanines (112 atoms) | BLYP-D3/def2-SVP | ORCA | 37 × 31 × 30, 0.97 | 4.9 × 10⁻⁶ | 5.0 × 10⁻⁶ | 4.9 × 10⁻⁶ | 1050 |

- **Other signs.** All of these points lie in the outermost tail (ρ below 5 × 10⁻⁹), where the RDG is
  at its upper limit and nothing is drawn. At 12 of them, λ₂ was calculated again with 40 digits; the
  sign of the plugin was right each time.
- **Upper limit.** The plugin limits the RDG to 100; Multiwfn prints larger values in the tail (for
  example 122.7 at ρ = 6.5 × 10⁻⁹).
- **Exported cube files.** They have the same origin, order and units. Their values agree within
  1.1 × 10⁻⁵, twice the rounding, because both files are rounded; near points of zero gradient up to
  6.4 × 10⁻⁵ (ferrocene), because the origin is rounded to 10⁻⁶ bohr.

### Isosurface, colours and scatter plot

RDG = 0.5, ρ cutoff 0.05, margin 1 bohr. The surface without smoothing was compared with that of
the cube files of Multiwfn, vertex by vertex. The last two columns show what the smoothing (on by
default) does.

| Molecule | Spacing (bohr) | Vertices | Largest distance (bohr) | Largest colour difference (a.u.) | Scatter points, plugin / Multiwfn | Median (largest) shift by smoothing (bohr) | Area, smoothed / not |
|---|---|---|---|---|---|---|---|
| Water dimer | 0.20 | 90 | 1.6 × 10⁻⁶ | 7.6 × 10⁻⁸ | 11990 / 11990 | 0.023 (0.063) | 0.980 |
| Benzene | 0.20 | 82 | 6.2 × 10⁻⁶ | 4.8 × 10⁻⁸ | 10147 / 10147 | 0.041 (0.076) | 0.957 |
| Cubane | 0.20 | 156 | 2.5 × 10⁻⁶ | 7.7 × 10⁻⁸ | 24707 / 24707 | 0.055 (0.095) | 0.990 |
| Ferrocene | 0.25 | 844 | 1.1 × 10⁻⁵ | 7.2 × 10⁻⁷ | 22990 / 22990 | 0.068 (0.140) | 0.902 |
| [Mn(H₂O)₆]²⁺ | 0.25 | 630 | 7.1 × 10⁻⁶ | 6.0 × 10⁻⁷ | 24749 / 24749 | 0.039 (0.096) | 0.938 |

- The colours are interpolated between grid points, as in any program that draws from cube files.
  Where λ₂ changes its sign, they differ from the values calculated at the vertices: the sign is
  wrong at 4.8 % of the vertices of [Mn(H₂O)₆]²⁺ and 0.8 % of ferrocene without smoothing, at 7.3 % and
  3.3 % with it, and at none of the other three. The median error of the colour is at most
  0.0015 a.u. with smoothing. A finer grid reduces it.
- The CSV file of the water dimer (0.10 bohr) has 89571 rows; the cube files of Multiwfn give 89572
  points. The other point has RDG = 2.0000015, which is printed as 2.00000.

### Atoms without core density

A `.wfn` file from a calculation with an effective core potential holds no core electrons. Multiwfn
then adds a core density from its own library, and the plugin does not. With that library switched
off (`isupplyEDF = 0`), the values agree within rounding for HI, Pb(CH₃)₄, BiH₃ and CH₃I···NH₃ (largest
deviation 2.8 × 10⁻⁵), and for LaCl₃, GdCl₃, CeF₄ and UF₆ (PBE/def2-TZVP, 5.0 × 10⁻⁶). With it, they differ near the heavy atom.

The valence density alone has a maximum on a shell around the nucleus, and its zero gradient would
give a false closed surface around Pb, Sn or Bi. The surface, the scatter plot and the masked RDG
cube therefore leave out the region inside that shell and a little beyond it. The window names the
atoms and the radius after the calculation. The unmasked RDG cube and the sign(λ₂)ρ cube contain
all values.

The region ends between 1.45 and 1.6 times the radius of the maximum: in each direction where the RDG
stops rising, because a contact or a bond begins there. These two numbers are empirical. They come from
comparison with all-electron densities (ORCA, B3LYP, DKH2, SARC-DKH-TZVP on the heavy atom and
DKH-def2-SVP on the others) at the same geometry:

| Molecule, heavy atom | Radius of the maximum (bohr) | Error of ρ without the core at 1.0 / 1.4 / 1.6 / 2.0 times that radius |
|---|---|---|
| Pb(CH₃)₄, Pb | 1.74 | −79 % / −30 % / −12 % / −1 % |
| Sn(CH₃)₄, Sn | 1.74 | −70 % / −17 % / −4 % / +2 % |
| CH₃I···NH₃, I | 1.50 | −51 % / −6 % / +1 % / +2 % |
| I₂–pyridine, I | 1.52 | −49 % / −5 % / +1 % / +2 % |
| Cisplatin, Pt | 0.80 | −53 % / −12 % / −4 % / 0 % |

The upper number is the smallest one that removes the whole false surface of BiH₃ (it ends at 1.59
times the radius). With the lower one, the N···I halogen bond of I₂–pyridine stays complete; a plain
sphere of 1.6 times the radius would have hidden 48 of its 254 grid points.

The table counts the grid points on the inner side of the surface (spacing 0.20 bohr, margin 2 bohr).
"False" points are not there with all electrons. "Hidden" points are there with all electrons and
without the mask, but not with it.

| Molecule (LANL2DZ on the heavy atom) | RDG below | ρ cutoff | Points, all electrons | False without / with the mask | Hidden by the mask |
|---|---|---|---|---|---|
| Pb(CH₃)₄ | 0.5 | 0.05 | 11 | 4592 / 0 | 0 |
|  | 0.5 | 0.10 | 1516 | 4698 / 1 | 1142 |
|  | 0.7 | 0.05 | 1218 | 6733 / 20 | 833 |
| Sn(CH₃)₄ | 0.5 | 0.05 | 0 | 4130 / 0 | 0 |
|  | 0.5 | 0.10 | 1547 | 4129 / 0 | 1242 |
|  | 0.7 | 0.05 | 1272 | 6102 / 47 | 1087 |
| CH₃I···NH₃ | 0.5 | 0.05 | 138 | 50 / 40 | 0 |
|  | 0.5 | 0.10 | 676 | 3096 / 52 | 251 |
|  | 0.7 | 0.05 | 800 | 601 / 279 | 36 |
| I₂–pyridine | 0.5 | 0.05 | 943 | 210 / 156 | 0 |
|  | 0.5 | 0.10 | 1294 | 6265 / 46 | 232 |
|  | 0.7 | 0.05 | 2495 | 1263 / 420 | 183 |
| Cisplatin | 0.5 | 0.05 | 388 | 94 / 94 | 0 |
|  | 0.5 | 0.10 | 1570 | 121 / 121 | 0 |
|  | 0.7 | 0.05 | 2196 | 225 / 225 | 0 |
| Ferrocene ¹ | 0.5 | 0.05 | 459 | 104 / 104 | 0 |
|  | 0.5 | 0.10 | 3721 | 100 / 100 | 0 |
|  | 0.7 | 0.05 | 2779 | 1361 / 1361 | 0 |
| Ni(CO)₄ ¹ | 0.5 | 0.05 | 12 | 0 / 0 | 0 |
|  | 0.5 | 0.10 | 951 | 66 / 66 | 0 |
|  | 0.7 | 0.05 | 2097 | 1449 / 1449 | 0 |

¹ All-electron reference PBE0/def2-SVP.

- With the default settings nothing real is hidden in these molecules.
- With a higher cutoff or isovalue, real points are hidden: parts of the covalent bonds of the heavy
  atom, and the inner side of the contacts and bonds of iodine. Without the mask, the false points
  would be far more numerous. For correct values there, use a `.wfx` file with core density or an
  all-electron basis set.
- False points that remain at the default settings are at the rim of real surfaces, because the two
  calculations differ in basis set and core potential.

### Not compared

Basis functions beyond f, core potentials of other elements,
the approximation with promolecular densities (the plugin does not have it), and the appearance
of the surface in other viewers.

Multiwfn asks to be cited wherever it is used:

- T. Lu, F. Chen, *J. Comput. Chem.* **33**, 580–592 (2012),
  [doi:10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885)
- T. Lu, *J. Chem. Phys.* **161**, 082503 (2024),
  [doi:10.1063/5.0216272](https://doi.org/10.1063/5.0216272)
