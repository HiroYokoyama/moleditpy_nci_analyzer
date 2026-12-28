# Test data and notices

## Sample outputs

The files in `sample_outputs/` come from calculations of small textbook molecules (water,
its dimer, and benzene) made with ORCA 6.1.1:

| Files | Origin |
|---|---|
| `*.wfn` | written by `orca_2aim` from the converged orbitals |
| `water_dimer.out` | output of the same job, passed through `sanitize_orca_output.py` |

`test_fixture_privacy.py` checks that they name no user, machine or path.

The automated tests compare with finite differences of the electron density and its
gradient/Hessian. None of them needs or contains output of Multiwfn.

## Notice: comparison with Multiwfn

During development the reduced density gradient (RDG) and sign(λ₂)ρ
of the water dimer (`water_dimer.wfn`, RHF/6-311++G(d,p)) were also compared, by hand,
with those evaluated by Multiwfn 3.8(dev), update of 8 December 2024. No code of Multiwfn
is included in or distributed with this plugin, and its author has not reviewed or endorsed
it.

| System | Point (bohr) | Quantity | This plugin (v0.0.4) | Multiwfn | |Δ| |
|---|---|---|---|---|---|
| Water dimer (`water_dimer.wfn`) | `(-0.5, 0.0, 0.0)` | sign(λ₂)ρ | −0.06803160 | −0.06803160 | 2.9 × 10⁻¹² |
| Water dimer (`water_dimer.wfn`) | `(0.2, 0.5, 0.3)` | RDG | 0.51060705 | 0.51060705 | 2.9 × 10⁻¹¹ |
| Water dimer (`water_dimer.wfn`) | `(0.2, 0.5, 0.3)` | sign(λ₂)ρ | −0.01934588 | −0.01934588 | 5.0 × 10⁻¹² |
| Benzene (`benzene.wfn`) | `(0.0, 0.0, 0.0)` | RDG / sign(λ₂)ρ | 0.00000000 / +0.019788 | 0.00000000 / +0.019788 | 4.0 × 10⁻¹⁷ / 3.5 × 10⁻¹² |
| Benzene (`benzene.wfn`) | `(0.0, 0.0, 2.5)` | RDG / sign(λ₂)ρ | exact match / +0.003472 | exact match / +0.003472 | 3.2 × 10⁻¹² / 2.4 × 10⁻¹³ |
| Cubane (`cubane.wfn`) | `(0.0, 0.0, 0.0)` | RDG / sign(λ₂)ρ | 0.00000000 / +0.029400 | 0.00000000 / +0.029400 | 1.4 × 10⁻¹⁶ / 2.4 × 10⁻¹³ |
| Cubane (`cubane.wfn`) | `(3.5, 3.5, 3.5)` | RDG / sign(λ₂)ρ | exact match / −0.014440 | exact match / −0.014440 | 1.7 × 10⁻¹⁰ / 1.8 × 10⁻¹² |
| HI ECP+EDF (`gaussian_hi_lanl2dz.wfx`) | `(2.0, 1.5, 0.0)` | RDG / sign(λ₂)ρ | exact match / +0.003857 | exact match / +0.003857 | 4.2 × 10⁻¹⁰ / 2.2 × 10⁻¹³ |

Multiwfn asks to be cited wherever it is used:

- T. Lu, F. Chen, *J. Comput. Chem.* **33**, 580–592 (2012),
  [doi:10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885)
- T. Lu, *J. Chem. Phys.* **161**, 082503 (2024),
  [doi:10.1063/5.0216272](https://doi.org/10.1063/5.0216272)
