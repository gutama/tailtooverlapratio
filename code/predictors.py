"""Candidate predictors computed from an exact ground state psi (configuration basis)."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import scipy.linalg as sla


def exact_spectrum(H, nroots=3):
    dim = H.shape[0]
    if dim <= 3000:
        w, V = sla.eigh(H.toarray())
        return w[:nroots], V[:, :nroots], w[-1]
    w, V = eigsh(H, k=nroots + 5, which="SA", tol=1e-12, ncv=60)
    o = np.argsort(w)[:nroots]
    emax = eigsh(H, k=1, which="LA", return_eigenvectors=False, tol=1e-8)[0]
    return w[o], V[:, o], emax


def tail_curve(psi):
    """tau_s^2 for s = 0..dim (tau_0^2 = 1) and cumulative l1 norm of the top s amplitudes."""
    a = np.sort(np.abs(psi))[::-1]
    p = a ** 2
    tail = np.concatenate([[1.0], np.clip(1.0 - np.cumsum(p), 0, 1)])
    l1 = np.concatenate([[0.0], np.cumsum(a)])
    return tail, l1


def min_s(tail, tol):
    """Smallest s with tau_s^2 <= tol."""
    ok = np.nonzero(tail <= tol)[0]
    return int(ok[0]) if len(ok) else len(tail) - 1


def rho_nu(tail, l1, k, delta):
    tau = np.sqrt(tail)
    rho = np.min(tau + l1 / np.sqrt(k))
    nu = np.min(2 * tail / delta + l1 / np.sqrt(k))
    return rho, nu


def k_from_bound(tail, l1, delta, gamma, eps_rel, dim):
    """Smallest k (sqrt2 grid) satisfying Thm 7 condition rho_k^2 <= gamma^2 delta^2/16 and
    Thm 8 condition nu_k <= eps_rel*delta/4 (eps_rel = eps/Lambda).  inf if none <= dim*1e6."""
    ks = np.unique(np.round(2 ** (np.arange(0, 2 * 60) / 2)).astype(np.int64))
    k7 = k8 = np.inf
    for k in ks:
        rho, nu = rho_nu(tail, l1, k, delta)
        if k7 == np.inf and rho ** 2 <= gamma ** 2 * delta ** 2 / 16:
            k7 = k
        if k8 == np.inf and nu <= eps_rel * delta / 4:
            k8 = k
        if k7 < np.inf and k8 < np.inf:
            break
    return k7, k8


def fwht(a):
    """In-place-ish fast Walsh-Hadamard transform (unnormalised) along a length-2^n vector."""
    a = a.copy()
    n = a.shape[0]
    h = 1
    while h < n:
        a = a.reshape(-1, 2, h)
        x = a[:, 0, :] + a[:, 1, :]
        y = a[:, 0, :] - a[:, 1, :]
        a = np.stack([x, y], axis=1).reshape(-1)
        h *= 2
    return a


def stabilizer_renyi2(v, n, n_samples=400, seed=0, exact_max_n=12):
    """M2 = -log2( sum_P <P>^4 / 2^n ) for a real n-qubit state vector v (length 2^n).
    Exact for n <= exact_max_n; otherwise the X-part of the Pauli is importance-sampled with
    weight w_x = sum_z p(z)p(z^x), and the Z-part is summed exactly by a Walsh-Hadamard
    transform.  Returns (M2, standard error of M2)."""
    N = 2 ** n
    z = np.arange(N)
    if n <= exact_max_n:
        S = 0.0
        for x in range(N):
            f = v * v[z ^ x]
            S += np.sum(fwht(f) ** 4)
        return -np.log2(S / N), 0.0
    p = v ** 2
    Pw = fwht(p)
    w = fwht(Pw * Pw) / N  # XOR autocorrelation of p, sums to 1
    w = np.clip(w, 0, None)
    w /= w.sum()
    rng = np.random.default_rng(seed)
    xs = rng.choice(N, size=n_samples, p=w)
    vals = np.empty(n_samples)
    for i, x in enumerate(xs):
        f = v * v[z ^ x]
        vals[i] = np.sum(fwht(f) ** 4) / w[x]
    S = vals.mean()
    se = vals.std(ddof=1) / np.sqrt(n_samples)
    return -np.log2(S / N), se / (S * np.log(2))


def half_entropy(vfull, n, cut=None):
    """Von Neumann entropy (bits) of the first `cut` qubits (lowest bits) of a 2^n vector."""
    cut = n // 2 if cut is None else cut
    M = vfull.reshape(2 ** (n - cut), 2 ** cut)  # rows: high bits, cols: low bits
    s = np.linalg.svd(M, compute_uv=False) ** 2
    s = s[s > 1e-16]
    return float(-(s * np.log2(s)).sum())


def molecule_qubit_vector(civec, norb, nelec, order):
    """Map a PySCF FCI vector c[ia, ib] to a 2^(2 norb) Jordan-Wigner vector with spin-orbital
    modes ordered (o_1 alpha, o_1 beta, o_2 alpha, ...) following the spatial `order`; mode j is
    qubit j.  Signs follow from reordering the creation operators (alpha string first)."""
    from pyscf.fci import cistring
    na_el, nb_el = nelec
    sa = cistring.make_strings(range(norb), na_el)
    sb = cistring.make_strings(range(norb), nb_el)
    pos = np.empty(norb, dtype=int)
    pos[np.asarray(order)] = np.arange(norb)  # position of orbital in the chain
    occa = [[o for o in range(norb) if (s >> o) & 1] for s in sa]
    occb = [[o for o in range(norb) if (s >> o) & 1] for s in sb]
    qa = np.array([sum(1 << (2 * pos[o]) for o in oc) for oc in occa], dtype=np.int64)
    qb = np.array([sum(1 << (2 * pos[o] + 1) for o in oc) for oc in occb], dtype=np.int64)
    ma = [np.array([2 * pos[o] for o in oc]) for oc in occa]
    mb = [np.array([2 * pos[o] + 1 for o in oc]) for oc in occb]

    def inv(seq):
        seq = np.asarray(seq)
        return int(np.sum(seq[:, None] > seq[None, :]) - 0) if len(seq) else 0

    # inversions within alpha / within beta lists (canonical orbital order -> chain order)
    inva = np.array([np.sum(np.triu(m[:, None] > m[None, :], 1)) for m in ma])
    invb = np.array([np.sum(np.triu(m[:, None] > m[None, :], 1)) for m in mb])
    v = np.zeros(2 ** (2 * norb))
    for ia in range(len(sa)):
        # cross inversions: alpha creators precede beta creators in PySCF; an inversion is an
        # alpha mode with larger chain index than a beta mode
        cross = np.array([np.sum(ma[ia][:, None] > m[None, :]) for m in mb])
        sign = (-1.0) ** (inva[ia] + invb + cross)
        v[qa[ia] | qb] = sign * civec[ia]
    return v


def fois_state(H, ref):
    """Lowest eigenvector of H in {ref} + configurations coupled to ref by H (first-order
    interacting space).  Returns (idx, coefficients)."""
    col = H[:, ref].tocoo()
    idx = np.unique(np.concatenate([[ref], col.row]))
    Hs = H[idx][:, idx].toarray()
    w, V = sla.eigh(Hs, subset_by_index=[0, 0])
    return idx, V[:, 0]


def casscf_overlap(case, psi_unused=None):
    """delta^2 between the exact ground state and a CASSCF state (frozen core kept frozen).
    Exact ground state is recomputed in the CASSCF orbital basis so the CAS vector can be
    embedded directly."""
    from pyscf import mcscf, fci, ao2mo
    from pyscf.fci import cistring
    from systems import CAS_SPEC
    mf = case["mf"]
    nfz = case["nfrozen"]
    norb = case["norb"]
    nel = sum(case["nelec"])
    ncas, nelcas = CAS_SPEC.get(case["kind"], (4, 4))
    mc = mcscf.CASSCF(mf, ncas, nelcas)
    if nfz:
        mc.frozen = nfz
    mc.conv_tol = 1e-10
    mc.verbose = 0
    mc.kernel()
    # FCI in the CASSCF orbital basis over the same (non-frozen) space
    cas_all = mcscf.CASCI(mf, norb, nel)
    cas_all.verbose = 0
    h1, ecore = cas_all.get_h1eff(mc.mo_coeff)
    eri = ao2mo.restore(1, cas_all.get_h2eff(mc.mo_coeff), norb)
    e_fci, ci_full = fci.direct_spin1.kernel(h1, eri, norb, case["nelec"], ecore=ecore, tol=1e-12,
                                             max_cycle=300)
    ninact = mc.ncore - nfz
    na_c, nb_c = mc.nelecas if hasattr(mc, "nelecas") else (nelcas // 2, nelcas // 2)
    sa_c = cistring.make_strings(range(ncas), na_c)
    sb_c = cistring.make_strings(range(ncas), nb_c)
    core = (1 << ninact) - 1
    ia = cistring.strs2addr(norb, case["nelec"][0], (sa_c << ninact) | core)
    ib = cistring.strs2addr(norb, case["nelec"][1], (sb_c << ninact) | core)
    ov = np.einsum("ab,ab->", ci_full[np.ix_(ia, ib)], mc.ci)
    return float(ov ** 2), float(mc.e_tot), float(e_fci), dict(ncas=ncas, nelcas=nelcas)
