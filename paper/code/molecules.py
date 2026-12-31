"""STO-3G sector matrices adapted from gutama/tailtooverlapratio, systems.py at 6582d40b."""
import numpy as np
import scipy.sparse as sp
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


DEGENERATE = 1e-6  # Ha, orbitals closer than this share one rotation-invariant subspace


def align_degenerate(mol, C, e):
    """Fix the arbitrary rotation inside degenerate orbital pairs. A pi pair of N2
    becomes the partners polarized toward either atom when RHF breaks the symmetry between the
    atoms, and the (x, y) partners otherwise. Other orbitals are returned unchanged."""
    C = C.copy()
    labels = mol.ao_labels(fmt=None)
    px = [i for i, l in enumerate(labels) if l[2] + l[3] == "2px"]
    first = [i for i, l in enumerate(labels) if l[0] == 0]
    i = 0
    while i < len(e):
        j = i + 1
        while j < len(e) and abs(e[j] - e[i]) < DEGENERATE:
            j += 1
        if j - i > 1:
            assert j - i == 2 and len(px)
            w, U = np.linalg.eigh(C[first, i:j].T @ C[first, i:j])
            if w[1] - w[0] < 1e-4:
                w, U = np.linalg.eigh(C[px, i:j].T @ C[px, i:j])
                assert w[0] < 1e-8
            assert w[1] - w[0] > 1e-4
            C[:, i:j] = C[:, i:j] @ U[:, ::-1]
        i = j
    return C


def molecule_case(kind, R, basis="sto-3g", build_matrix=True):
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
    mf.mo_coeff = align_degenerate(mol, mf.mo_coeff, mf.mo_energy)
    norb_tot = mol.nao
    nel_tot = mol.nelectron
    norb = norb_tot - nfrozen
    nel = nel_tot - 2 * nfrozen
    cas = mcscf.CASCI(mf, norb, nel)
    h1, ecore = cas.get_h1eff()
    eri = ao2mo.restore(1, cas.get_h2eff(), norb)
    nelec = (nel // 2, nel // 2)
    H = det_hamiltonian(h1, eri, norb, nelec, ecore) if build_matrix else None
    return dict(H=H, mol=mol, mf=mf, h1=h1, eri=eri, ecore=ecore, norb=norb, nelec=nelec,
                nfrozen=nfrozen, ref=0, n=2 * norb, e_hf=mf.e_tot)


def basis_id(h1, eri8, ecore):
    """Identifier of one integral set, stored with every canonical-basis result."""
    import hashlib
    d = hashlib.sha256()
    for a in (h1, eri8, np.array([ecore])):
        d.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return d.hexdigest()[:16]


def load_case(name, build_matrix=True):
    """Hamiltonian from the integrals saved by integrals.py. Every canonical calculation uses
    this one, so solvers, predictors and sampling share the same determinants."""
    from pyscf import ao2mo
    z = np.load("data/integrals/" + name + ".npz")
    h1, eri8, ecore = z["h1"], z["eri8"], float(z["ecore"])
    ident = basis_id(h1, eri8, ecore)
    norb, nelec = len(h1), tuple(int(i) for i in z["nelec"])
    eri = ao2mo.restore(1, eri8, norb)
    H = det_hamiltonian(h1, eri, norb, nelec, ecore) if build_matrix else None
    return dict(name=name, H=H, h1=h1, eri=eri, ecore=ecore, norb=norb, nelec=nelec, basis=ident,
                ref=0, n=2 * norb, group="molecule")
