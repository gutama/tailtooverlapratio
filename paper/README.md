# Chemical Accuracy Can Hide Low Ground-State Fidelity

Ginanjar Utama, December 2026. Manuscript and numerical supplement.

## Build the PDF

Run pdflatex main.tex twice from this directory. The three plots are included as vector PDFs. The bibliography is embedded. No external data or Python installation is necessary to typeset the paper.

## Reproduce the analysis

Use Python 3.12 and the dependencies in requirements.txt. The analysis and plotting require NumPy, SciPy, pandas and Matplotlib. The molecular calculations require PySCF. The independent fixed-bond runs also require block2. The original numerical environment used Python 3.12.16 with one thread per BLAS library. Run all commands from the paper directory. Extract inputs.zip once before running the scripts. Extraction restores the bundled records and can overwrite local recalculations.

    python -m zipfile -e inputs.zip .
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python code/verify.py
    python code/analyze.py
    python code/figures.py

The verification script checks allocation counts, sampled trajectories, the spin decomposition, gap tests and support ceilings. The analysis script prints summary statistics and rewrites the summary CSV files. The figure script rebuilds the plots. The supplied console outputs are data/verification.txt and data/analysis.txt.

## Recompute the numerical records

The commands below write into data/. Run in a copy to preserve the supplied numerical records. The 63,504-dimensional sector calculations can use several GB of RAM. Use a serial run to limit peak memory.

    python code/integrals.py
    python code/classical.py
    python code/orbitals.py
    python code/fidelity.py
    python code/states.py
    python code/sampling.py
    python code/dmrg.py

The integrals script saves one set of canonical active-space integrals per geometry in data/integrals, with the rotation inside degenerate orbital pairs fixed. Every other script reads that set and stores its identifier (basis) with each result. Do not regenerate one file without rerunning the rest. The classical script computes the features at both tolerances from one ground-state vector and reruns SCI and TPM on the same matrices, writing data/canonical. The orbitals script then refreshes data/orbitals.csv. These two scripts import the solvers from ../code, so they need the full repository.

The fidelity and states scripts diagonalize the 3 Å hydrogen chains and reconstruct the reported solver budgets. The second finds the best TPM state over the archived iteration count, diagonalizes the selected CI spaces, and applies the singlet projector. The spin calculation was also checked in a separate replay at the recorded best step. With the saved records, REPLAY_ONLY=1 python code/states.py performs that shorter replay and requires bitwise agreement of the solver results. Use the full run for other numerical environments.

The sampling script uses fresh molecular matrices and the archived spectral endpoints. It implements exact cumulative shot accounting for 37 canonical geometries. An optional argument such as H4_R3.00 runs only that molecule. The three trajectories in each JSON are ordered by seed 1000, 1001 and 1002. Each row records cumulative draws, support and energy error in hartree. An infinite entry in sample_summary.csv denotes a missing median crossing. Pilot and higher-K results from the original sampling study are excluded from the revised sampling claims.

The DMRG script uses the integrals without constructing the determinant matrix. The exact width is a comparison arm only. The bound-based estimate needs the integral matrices and approximate amplitudes. Local optima, orbital degeneracies, tie-breaking, random MPS starts and library versions may change individual runs. The supplied probability files permit a deterministic analysis of the reported run. The DMRG script runs 40 seeded starts per molecule and keeps the lowest energy. Each JSON lists the energy and both support estimates of every start. The DMRG CSV uses exact and bound for the two D=16 estimates from the retained start, with _min and _max columns for the range over starts. The err and err_max columns give the lowest and highest energy errors in hartree. The s_skqd column is the exact-state comparator.

## Provenance and scope

Archived inputs are drawn from G. Utama's repository at
https://github.com/gutama/tailtooverlapratio/tree/6582d40b5bd2ee7594c1d9d22d2ab06e10974417

- data/cases contains the 37 molecular and 21 spin records under results/cases. Data are reserialized. The eight circuit controls are outside this revision's scope.
- data/extra/skqd_rel contains the relative energy fields of the archived results/extra/skqd_rel records. The original rounded-budget sampling fields are excluded. The analysis uses the molecular values in data/canonical instead of those in data/cases and data/extra. The archived molecular runs diagonalized N2 separately for each tolerance in different rotations of its degenerate orbitals.
- data/orbitals.csv contains molecular results for canonical, CISD natural and Boys bases. Rows come from results/cases and results/extra/orbitals except for N2 (all three bases) and canonical C2 at 1.60 and 2.00 A, which are recomputed. E0 is the ground energy, Eref the starting determinant energy, E1 the one-determinant energy, and EN the total variational energy at the last recorded size kN up to cap N. The orbital comparison uses only caps 1 and 9. SCI and TPM are support budgets at 1.6 mHa. E1 in the JSON case records instead denotes the first excited energy.
- code/molecules.py adapts the molecular geometry and determinant matrix routines in the original code/systems.py. The solver reconstruction follows code/solvers.py. Each fixed-budget state is a new computation. Stored overlaps are direct numerical results from those reconstructions.
- data/fidelity, data/states, data/sampling, data/dmrg and data/weights.npy are new calculations. weights.npy contains sorted H10 probabilities for Figure 2. Estimated DMRG amplitudes in the compressed files are stored as sorted normalized probabilities.

The input archive contains data/cases, data/extra, data/integrals, data/canonical, data/dmrg, data/sampling and data/weights.npy. The other records and summaries are tracked individually. The exact shot allocation is also applied in the top-level code/extra_tests.py. Its original cached results are retained for provenance.
