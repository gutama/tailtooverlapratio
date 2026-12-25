# Does the tail-to-overlap ratio predict classical hardness of ground states?

Code, results and paper for an empirical test of the complexity bounds for sample-based quantum
diagonalization (SQD/SKQD) and the truncated power method (TPM) of Rajakumar *et al.*,
arXiv:2612.31330. We measure the classical cost of reaching a target accuracy on 66 Hamiltonians
of up to 20 qubits (hydrogen chains, N2, H2O, C2, Heisenberg, J1-J2 and random 2-local spin
models, Feynman-Kitaev "factoring-style" controls) with TPM, selected CI and DMRG, and ask which
ground-state quantities predict it on held-out families.

Paper: [`paper/main.pdf`](paper/main.pdf) (LaTeX source in `paper/`).

## Layout

| Path | Contents |
|---|---|
| `code/systems.py` | The 66 benchmark Hamiltonians (`case_list()`, `build(case)`) |
| `code/predictors.py` | Exact spectrum, tail curve, support sizes and other predictors |
| `code/solvers.py` | TPM, selected CI (CIPSI-type) and DMRG (block2) cost searches |
| `code/run_all.py`, `code/phase1.py` | Main benchmark runs (writes `results/cases/*.json`) |
| `code/phase4.py` | Cheap estimates of the support size (DMRG D=4,8,16, pilot SCI, CASSCF) |
| `code/analysis.py`, `code/regime.py`, `code/figures.py` | Held-out ranking, regime slopes, figures |
| `code/extra_tests.py`, `code/extra_analysis.py` | Simulated SKQD sampling, other orbital bases, relative accuracy target |
| `results/cases/` | One JSON per case: energies, predictors, cost searches |
| `results/phase4*/` | Cheap-estimate results |
| `results/extra/` | `skqd_rel/` (SKQD sampling and relative target), `skqd_k/` (30 and 100 Krylov states), `orbitals/` (CISD natural and Boys orbitals) |
| `results/*.csv` | Ranking, bootstrap, regime and cheap-estimate tables used in the paper |
| `figures/` | Figures used in the paper |

## Running

Python 3 with numpy, scipy, pandas, matplotlib, PySCF and block2. Paths are relative to the
repository root (override with `TTO_ROOT`). Exact ground states are cached in `.cache/psi`
(override with `TTO_CACHE`); the cache is not included and is rebuilt on demand.

```python
import sys; sys.path.insert(0, "code")
import analysis as A
d = A.add_features(A.load())
print(A.ranking_table(d, "y_tpm_e1").head())
```

## Citation

G. Utama, "Does the tail-to-overlap ratio predict classical hardness of ground states? An empirical
test of sample-based quantum diagonalization complexity on 66 Hamiltonians" (2026).

Computations and a first draft of the manuscript were produced with the help of Claude (Anthropic).
