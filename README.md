# Chemical Accuracy Can Hide Low Ground-State Fidelity

[Read the paper](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Reproduction guide](paper/README.md)

At 3 Å spacing, the truncated power method and selected configuration interaction reach the 1.6 mHa target on H₁₀ with ground-state fidelities of 36.43% and 36.44%. In the same canonical basis at least 5,112 determinants are needed for 90% fidelity. The paper separates achieved overlaps from the best overlap attainable at a fixed support.

The revised benchmark uses 37 molecular geometries and 21 spin Hamiltonians. It includes four reconstructed hydrogen chains, a comparison of two spectral widths for the DMRG diagnostic, orbital selection, and 111 exact-budget molecular sampling trajectories.

## Reproduce the revision

From the repository root, with Python 3.12 and the [listed dependencies](paper/requirements.txt), run

```sh
cd paper
python -m zipfile -e inputs.zip .
python code/verify.py
python code/analyze.py
```

See [the reproduction guide](paper/README.md) for how to rebuild the PDF and rerun the numerical calculations. The [sampling summary](paper/data/sample_summary.csv) records both successful and missed median crossings.

## Original benchmark archive

The top-level `code/`, `results/` and `figures/` directories retain the original benchmark workflow and historical data. The shot allocator in `code/extra_tests.py` now respects the requested draw counts. Existing files in `results/extra/` predate that fix and the historical driver skips cached cases. Use the separate `paper/` workflow above to reproduce the revised results. The older paper and tables are also available at [revision 6582d40b](https://github.com/gutama/tailtooverlapratio/tree/6582d40b5bd2ee7594c1d9d22d2ab06e10974417).

## Citation

G. Utama, “Chemical Accuracy Can Hide Low Ground-State Fidelity. Determinant support in stretched hydrogen chains” (2026).
