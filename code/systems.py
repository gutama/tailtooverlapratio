"""Benchmark systems for the tau^2/delta^2 hardness-predictor study.

Every case is turned into a Hamiltonian matrix in a computational ("configuration") basis:
  * molecules: Slater determinants in RHF canonical orbitals, fixed N_alpha = N_beta sector
    (index = ia*nb + ib, the same layout as a PySCF FCI vector c[ia, ib]).
  * spin models / factoring-style controls: qubit computational basis (bit q of the integer
    = qubit q), optionally restricted to a fixed-magnetisation sector.

Each case is a dict with at least
  name, family, group, n_qubits, H (scipy CSR, real symmetric), ref (index of the cheap
  reference configuration), eps_unit (energy unit for the accuracy threshold), and the
  data needed to rebuild the problem for DMRG (block2).
"""
import numpy as np
import scipy.sparse as sp

# --------------------------------------------------------------------------------------
# Generic qubit Hamiltonians from local operators
# --------------------------------------------------------------------------------------

def popcount(a):
    a = np.asarray(a, dtype=np.int64)
    c = np.zeros_like(a)
    while np.any(a):
        c += a & 1
        a = a >> 1
    return c


def sector_basis(n, n_up=None):
    """All n-bit integers, or only those with popcount == n_up."""
    s = np.arange(2 ** n, dtype=np.int64)
    if n_up is None:
        return s
    return s[popcount(s) == n_up]


def local_terms_to_sparse(terms, n, basis):
    """terms: list of (O, qubits) with O a dense 2^m x 2^m real matrix acting on `qubits`
    (local index l = sum_j bit(qubits[j]) << j).  Returns CSR matrix on `basis`."""
    basis = np.asarray(basis, dtype=np.int64)
    dim = len(basis)
    rows, cols, vals = [], [], []
    col_idx = np.arange(dim)
    for O, qs in terms:
        O = np.asarray(O, dtype=float)
        qs = list(qs)
        loc = np.zeros(dim, dtype=np.int64)
        clear = np.int64(0)
        for j, q in enumerate(qs):
            loc |= ((basis >> q) & 1) << j
            clear |= np.int64(1) << q
        for l in range(O.shape[1]):
            mask = loc == l
            if not mask.any():
                continue
            st = basis[mask] & ~clear
            ci = col_idx[mask]
            for lp in np.nonzero(O[:, l])[0]:
                new = st.copy()
                for j, q in enumerate(qs):
                    if (lp >> j) & 1:
                        new |= np.int64(1) << q
                ri = np.searchsorted(basis, new)
                ok = (ri < dim)
                ok[ok] &= basis[ri[ok]] == new[ok]
                if not ok.all():
                    raise ValueError("term leaves the chosen sector")
                rows.append(ri)
                cols.append(ci)
                vals.append(np.full(len(ri), O[lp, l]))
    H = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(dim, dim)).tocsr()
    H.sum_duplicates()
    H.eliminate_zeros()
    return H


# Pauli / spin matrices (bit 0 = |0> = spin up)
I2 = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.array([[1., 0.], [0., -1.]])
iY = np.array([[0., 1.], [-1., 0.]])  # i*Y is real; Y (x) Y = -(iY) (x) (iY)
SS = 0.25 * (np.kron(Z, Z) + np.kron(X, X) - np.kron(iY, iY))  # S_i . S_j for spin 1/2


def heisenberg_terms(n, J1=1.0, J2=0.0, lattice="chain", Lx=None):
    terms = []
    if lattice == "chain":
        for i in range(n - 1):
            terms.append((J1 * SS, (i, i + 1)))
        if J2:
            for i in range(n - 2):
                terms.append((J2 * SS, (i, i + 2)))
    elif lattice == "square":  # open Lx x Ly, snake not needed (row-major)
        Ly = n // Lx
        idx = lambda x, y: y * Lx + x
        for y in range(Ly):
            for x in range(Lx):
                if x + 1 < Lx:
                    terms.append((J1 * SS, (idx(x, y), idx(x + 1, y))))
                if y + 1 < Ly:
                    terms.append((J1 * SS, (idx(x, y), idx(x, y + 1))))
                if J2:
                    if x + 1 < Lx and y + 1 < Ly:
                        terms.append((J2 * SS, (idx(x, y), idx(x + 1, y + 1))))
                    if x - 1 >= 0 and y + 1 < Ly:
                        terms.append((J2 * SS, (idx(x, y), idx(x - 1, y + 1))))
    return terms


def random_2local_terms(n, seed):
    """Random real 2-local Hamiltonian on a chain with nearest and next-nearest neighbour
    couplings: sum_{pairs} sum_{ab in XX,ZZ,XZ,ZX,YY} J^{ab} s_a s_b + sum_i (hx X + hz Z),
    all couplings i.i.d. N(0,1).  Real symmetric, no conserved magnetisation."""
    rng = np.random.default_rng(seed)
    terms = []
    pairs = [(i, i + 1) for i in range(n - 1)] + [(i, i + 2) for i in range(n - 2)]
    for (i, j) in pairs:
        O = (rng.normal() * np.kron(X, X) + rng.normal() * np.kron(Z, Z)
             + rng.normal() * np.kron(X, Z) + rng.normal() * np.kron(Z, X)
             - rng.normal() * np.kron(iY, iY))
        terms.append((O, (i, j)))
    for i in range(n):
        terms.append((rng.normal() * X + rng.normal() * Z, (i,)))
    return terms


# --------------------------------------------------------------------------------------
# Factoring-style controls: biased Feynman-Kitaev history Hamiltonian (paper Sec 2.3, App A)
# --------------------------------------------------------------------------------------

def _ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def random_so4(rng):
    A = rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


HAD = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)


def toy_witness_circuit(m, r, w, seed):
    """Idealised 'witness finder' U with U|0^m> = |w>, whose intermediate states are spread
    over many configurations: H^m, r random SO(4) gates, their inverses, H^m, then X on the
    bits of w.  Returns list of (2x2 or 4x4 real gate, qubits) acting on work qubits."""
    rng = np.random.default_rng(seed)
    gates = [(HAD, (q,)) for q in range(m)]
    rand = []
    for _ in range(r):
        a, b = rng.choice(m, size=2, replace=False)
        rand.append((random_so4(rng), (int(a), int(b))))
    gates += rand
    gates += [(G.T, qs) for (G, qs) in reversed(rand)]
    gates += [(HAD, (q,)) for q in range(m)]
    gates += [(X, (q,)) for q in range(m) if (w >> q) & 1]
    return gates


def embed_gate(G, gq, m):
    """Dense 2^m matrix of gate G on work qubits gq (local ordering as local_terms)."""
    terms = [(G, gq)]
    return local_terms_to_sparse(terms, m, np.arange(2 ** m)).toarray()


def fk_factoring_terms(m, gates, w, beta, b_frac=0.5):
    """Qubit layout: 0 = selector s, 1..m = work, m+1..m+T = clock bits c_1..c_T.
    Legal clock |t> = 1^t 0^(T-t).  Returns (terms_hist_unnormalised, T, layout)."""
    T = len(gates)
    S = 0
    W = list(range(1, m + 1))
    C = lambda t: m + t  # clock bit t (1-based)
    P0 = np.diag([1., 0.])
    P1 = np.diag([0., 1.])
    ket = lambda bits: np.eye(2 ** len(bits))[:, sum(b << j for j, b in enumerate(bits))]

    def proj(bits):
        v = ket(bits)
        return np.outer(v, v)

    def outer(b1, b2):
        return np.outer(ket(b1), ket(b2))

    terms = []  # all acting in the s=0 block: tensor with P0 on selector
    # H_clock: |01><01|_{t,t+1}
    for t in range(1, T):
        terms.append((proj([0, 1]), (C(t), C(t + 1))))
    h = np.full(T + 1, beta / (2 * np.sqrt(T)))
    h[T] = np.sqrt(1 - beta ** 2 / 4)

    def clock_qubits(t):
        """clock bits (t-1,t,t+1) with fixed boundaries removed; returns list of (qubit, fixed)"""
        out = []
        for tt in (t - 1, t, t + 1):
            if tt == 0:
                out.append((None, 1))
            elif tt == T + 1:
                out.append((None, 0))
            else:
                out.append((C(tt), None))
        return out

    def clock_op(bra_bits, ket_bits, t):
        """|ket><bra| on clock (t-1,t,t+1), dropping fixed boundary bits (zero if they clash)."""
        qs, kb, bb = [], [], []
        for (q, fixed), k_, b_ in zip(clock_qubits(t), ket_bits, bra_bits):
            if q is None:
                if k_ != fixed or b_ != fixed:
                    return None, None
            else:
                qs.append(q)
                kb.append(k_)
                bb.append(b_)
        return outer(kb, bb), qs

    for t in range(1, T):
        # 1/2 [ I (x) (|100><100| + |110><110|) - (U_t (x) |110><100| + h.c.) ]
        for bits in ([1, 0, 0], [1, 1, 0]):
            Oc, qc = clock_op(bits, bits, t)
            terms.append((0.5 * Oc, tuple(qc)))
        G, gq = gates[t - 1]
        Oc, qc = clock_op([1, 0, 0], [1, 1, 0], t)  # |110><100|
        wq = [W[q] for q in gq]
        O = -0.5 * np.kron(Oc, G)  # local order: work qubits first (low bits), then clock
        # local_terms ordering: qubit list order = low bits first
        terms.append((np.kron(Oc, G) * -0.5 + np.kron(Oc, G).T * -0.5, tuple(wq + qc)))
    # last step: A_T A_T^dag / (h_{T-1}^2 + h_T^2) on clock bits (T-1, T)
    G, gq = gates[T - 1]
    wq = [W[q] for q in gq]
    dG = G.shape[0]
    norm = h[T - 1] ** 2 + h[T] ** 2
    c10 = outer([1, 0], [1, 0]); c11 = outer([1, 1], [1, 1]); c11_10 = outer([1, 1], [1, 0])
    O = (h[T] ** 2 * np.kron(c10, np.eye(dG)) + h[T - 1] ** 2 * np.kron(c11, np.eye(dG))
         - h[T] * h[T - 1] * (np.kron(c11_10, G) + np.kron(c11_10, G).T)) / norm
    terms.append((O, tuple(wq + [C(T - 1), C(T)])))
    # H_verify (x) |1><1|_T : penalty for each work bit != w at the final clock step
    for j, q in enumerate(W):
        bad = 1 - ((w >> j) & 1)
        terms.append((np.kron(P1, P1 if bad else P0), (q, C(T))))
    return terms, T


def fk_factoring_case(m, r, w, beta, seed):
    gates = toy_witness_circuit(m, r, w, seed)
    terms, T = fk_factoring_terms(m, gates, w, beta)
    n = 1 + m + T
    basis = np.arange(2 ** n, dtype=np.int64)
    P0 = np.diag([1., 0.])
    P1 = np.diag([0., 1.])
    # history block alone (s = 0), on the n-1 work+clock qubits (shift qubit labels down by 1)
    from scipy.sparse.linalg import eigsh
    Hblk = local_terms_to_sparse([(O, tuple(q - 1 for q in qs)) for (O, qs) in terms], n - 1,
                                 np.arange(2 ** (n - 1), dtype=np.int64))
    lmax = eigsh(Hblk, k=1, which="LA", return_eigenvectors=False, tol=1e-8)[0]
    vals = np.sort(eigsh(Hblk, k=8, which="SA", return_eigenvectors=False, tol=1e-10, ncv=60))
    gap_hist = (vals[1] - vals[0]) / lmax
    hist_terms = [(np.kron(O, P0), (0,) + tuple(qs)) for (O, qs) in terms]
    bpen = 0.5 * gap_hist  # b strictly between 0 and the history block's first excitation
    sel_terms = [(bpen * P1, (0,))] + [(bpen * np.kron(P1, P1), (0, q)) for q in range(1, n)]
    all_terms = [(O / lmax, qs) for (O, qs) in hist_terms] + sel_terms
    H = local_terms_to_sparse(all_terms, n, basis)
    # history block alone (selector fixed to s = 0), used by DMRG: TPM and SCI started from the
    # guide never leave this block because H is block-diagonal in the selector
    block_terms = [(O / lmax, tuple(q - 1 for q in qs)) for (O, qs) in terms]
    return dict(H=H, terms=all_terms, block_terms=block_terms, n=n, basis=basis, ref=0, T=T, m=m,
                beta=beta, lmax_hist=lmax, bpen=bpen)


# --------------------------------------------------------------------------------------
# Molecules: explicit determinant-basis Hamiltonian from integrals
# --------------------------------------------------------------------------------------

def string_ops(norb, nel):
    from pyscf.fci import cistring
    link = cistring.gen_linkstr_index(range(norb), nel)
    ns = link.shape[0]
    a, i, J, sg = (link[:, :, k] for k in range(4))
    I0 = np.repeat(np.arange(ns), link.shape[1]).reshape(ns, -1)
    ops = {}
    for p in range(norb):
        for q in range(norb):
            m = (a == p) & (i == q)
            ops[p, q] = sp.csr_matrix((sg[m].astype(float), (J[m], I0[m])), shape=(ns, ns))
    return ops


def det_hamiltonian(h1, eri, norb, nelec, ecore=0.0):
    """H = Ha (x) 1 + 1 (x) Hb + sum_pq Ea_pq (x) Gb_pq + ecore, eri in chemist notation."""
    na_el, nb_el = nelec
    eri = eri.reshape(norb, norb, norb, norb)
    k = h1 - 0.5 * np.einsum("pqqs->ps", eri)

    def same_spin(ops):
        ns = ops[0, 0].shape[0]
        Hs = sp.csr_matrix((ns, ns))
        G = {}
        for p in range(norb):
            for q in range(norb):
                g = sp.csr_matrix((ns, ns))
                for r in range(norb):
                    for s in range(norb):
                        if abs(eri[p, q, r, s]) > 1e-14:
                            g = g + eri[p, q, r, s] * ops[r, s]
                G[p, q] = g
                Hs = Hs + k[p, q] * ops[p, q] + 0.5 * (ops[p, q] @ g)
        return Hs, G

    oa = string_ops(norb, na_el)
    Ha, Ga = same_spin(oa)
    if nb_el == na_el:
        ob, Hb, Gb = oa, Ha, Ga
    else:
        ob = string_ops(norb, nb_el)
        Hb, Gb = same_spin(ob)
    na, nb = Ha.shape[0], Hb.shape[0]
    H = sp.kron(Ha, sp.identity(nb), format="csr") + sp.kron(sp.identity(na), Hb, format="csr")
    for p in range(norb):
        for q in range(norb):
            if oa[p, q].nnz:
                H = H + sp.kron(oa[p, q], Gb[p, q], format="csr")
    H = H + ecore * sp.identity(na * nb, format="csr")
    H = 0.5 * (H + H.T)
    H.eliminate_zeros()
    return H.tocsr()


MOLECULES = {}


def molecule_geometry(kind, R):
    if kind.startswith("H") and kind[1:].isdigit():
        n = int(kind[1:])
        return [("H", (0.0, 0.0, i * R)) for i in range(n)], 0
    if kind == "N2":
        return [("N", (0, 0, 0)), ("N", (0, 0, R))], 2
    if kind == "C2":
        return [("C", (0, 0, 0)), ("C", (0, 0, R))], 2
    if kind == "H2O":
        th = np.deg2rad(104.5) / 2
        return [("O", (0, 0, 0)), ("H", (R * np.sin(th), 0, R * np.cos(th))),
                ("H", (-R * np.sin(th), 0, R * np.cos(th)))], 0
    raise ValueError(kind)


CAS_SPEC = {"N2": (6, 6)}  # (n_active_orbitals, n_active_electrons); default (4, 4)


def molecule_case(kind, R, basis="sto-3g"):
    from pyscf import gto, scf, mcscf, ao2mo
    atoms, nfrozen = molecule_geometry(kind, R)
    mol = gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0, symmetry=False)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.max_cycle = 300
    mf.kernel()
    # try to get the lowest RHF solution
    mo1 = mf.stability()[0]
    if not np.allclose(mo1, mf.mo_coeff):
        dm = mf.make_rdm1(mo1, mf.mo_occ)
        mf.kernel(dm0=dm)
    norb_tot = mol.nao
    nel_tot = mol.nelectron
    norb = norb_tot - nfrozen
    nel = nel_tot - 2 * nfrozen
    cas = mcscf.CASCI(mf, norb, nel)
    h1, ecore = cas.get_h1eff()
    eri = ao2mo.restore(1, cas.get_h2eff(), norb)
    nelec = (nel // 2, nel // 2)
    H = det_hamiltonian(h1, eri, norb, nelec, ecore)
    return dict(H=H, mol=mol, mf=mf, h1=h1, eri=eri, ecore=ecore, norb=norb, nelec=nelec,
                nfrozen=nfrozen, ref=0, n=2 * norb, e_hf=mf.e_tot)


# --------------------------------------------------------------------------------------
# Case list
# --------------------------------------------------------------------------------------

def case_list():
    cases = []
    for nH in (4, 6, 8, 10):
        for R in (0.75, 1.0, 1.5, 2.0, 2.5, 3.0):
            cases.append(dict(name=f"H{nH}_R{R:.2f}", family="Hchain", group="molecule",
                              kind=f"H{nH}", R=R, size=2 * nH))
    for R in (1.1, 1.4, 1.8, 2.2, 2.6):
        cases.append(dict(name=f"N2_R{R:.2f}", family="N2", group="molecule", kind="N2", R=R, size=16))
    for R in (0.96, 1.5, 2.0, 2.5, 3.0):
        cases.append(dict(name=f"H2O_R{R:.2f}", family="H2O", group="molecule", kind="H2O", R=R, size=14))
    for R in (1.25, 1.6, 2.0):
        cases.append(dict(name=f"C2_R{R:.2f}", family="C2", group="molecule", kind="C2", R=R, size=16))
    for n in (8, 12, 16, 20):
        cases.append(dict(name=f"Heis_N{n}", family="Heisenberg", group="spin", n=n, J2=0.0, size=n))
    for n in (12, 16, 20):
        for J2 in (0.25, 0.5, 0.8):
            cases.append(dict(name=f"J1J2_N{n}_J{J2:.2f}", family="J1J2", group="spin", n=n, J2=J2, size=n))
    for J2 in (0.0, 0.5):
        cases.append(dict(name=f"J1J2sq4x4_J{J2:.2f}", family="J1J2sq", group="spin", n=16, J2=J2, size=16))
    for n in (8, 12, 16):
        for seed in (1, 2):
            cases.append(dict(name=f"R2L_N{n}_s{seed}", family="Random2L", group="spin", n=n, seed=seed, size=n))
    for r in (1, 2, 3, 4):
        for beta in (0.3, 1.0):
            cases.append(dict(name=f"FK_r{r}_b{beta:.1f}", family="FKfactor", group="control",
                              m=3, r=r, w=0b011, beta=beta, seed=7, size=1 + 3 + (2 * 3 + 2 * r + 2)))
    return cases


def build(case):
    c = dict(case)
    if c["group"] == "molecule":
        c.update(molecule_case(c["kind"], c["R"]))
        c["eps_unit"] = 1.0  # Hartree
    elif c["group"] == "spin":
        n = c["n"]
        if c["family"] == "Random2L":
            terms = random_2local_terms(n, c["seed"])
            basis = sector_basis(n)
        elif c["family"] == "J1J2sq":
            terms = heisenberg_terms(n, 1.0, c["J2"], lattice="square", Lx=4)
            basis = sector_basis(n, n // 2)
        else:
            terms = heisenberg_terms(n, 1.0, c["J2"])
            basis = sector_basis(n, n // 2)
        H = local_terms_to_sparse(terms, n, basis)
        if c["family"] == "Random2L":
            ref = int(np.argmin(H.diagonal()))  # best classical configuration
        else:  # Neel state (checkerboard on the square lattice)
            if c["family"] == "J1J2sq":
                neel = sum(1 << i for i in range(n) if ((i % 4) + (i // 4)) % 2)
            else:
                neel = sum(1 << i for i in range(n) if i % 2)
            ref = int(np.searchsorted(basis, neel))
        c.update(H=H, terms=terms, basis=basis, ref=ref, n=n)
        c["eps_unit"] = 1.0  # units of J (or of the N(0,1) couplings)
    else:
        c.update(fk_factoring_case(c["m"], c["r"], c["w"], c["beta"], c["seed"]))
        c["eps_unit"] = 1.0  # history block normalised to spectral norm 1
    c["dim"] = c["H"].shape[0]
    c["n_qubits"] = c["n"]
    return c
