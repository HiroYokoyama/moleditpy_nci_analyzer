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

During development the reduced density gradient (RDG) and $\mathrm{sign}(\lambda_2)\rho$
of the water dimer (`water_dimer.wfn`, RHF/6-311++G(d,p)) were also compared, by hand,
with those evaluated by Multiwfn 3.8(dev), update of 8 December 2024. No code of Multiwfn
is included in or distributed with this plugin, and its author has not reviewed or endorsed
it.

| Point (bohr) | Quantity | This plugin (v0.0.1) | Multiwfn | |Δ| |
|---|---|---|---|---|
| `(-0.5, 0.0, 0.0)` | $\mathrm{sign}(\lambda_2)\rho$ | −0.06803160 | −0.06803160 | 2.9 × 10⁻¹² |
| `(0.2, 0.5, 0.3)` | RDG | 0.51060705 | 0.51060705 | 2.9 × 10⁻¹¹ |
| `(0.2, 0.5, 0.3)` | $\mathrm{sign}(\lambda_2)\rho$ | −0.01934588 | −0.01934588 | 5.0 × 10⁻¹² |

Multiwfn asks to be cited wherever it is used:

- T. Lu, F. Chen, *J. Comput. Chem.* **33**, 580–592 (2012),
  [doi:10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885)
- T. Lu, *J. Chem. Phys.* **161**, 082503 (2024),
  [doi:10.1063/5.0216272](https://doi.org/10.1063/5.0216272)
