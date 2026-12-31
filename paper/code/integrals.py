"""Save one set of canonical active-space integrals per molecule in data/integrals.
All later canonical-basis calculations read these files. N2 has exactly degenerate pi orbitals,
so repeated RHF runs return different rotations of them and hence different determinants."""
import csv, sys
from pathlib import Path
import numpy as np
from pyscf import ao2mo
from molecules import molecule_case, basis_id
ARCH = {r['name']: r for r in csv.DictReader(open('data/orbitals.csv')) if r['orb'] == 'canonical'}

if __name__ == '__main__':
    Path('data/integrals').mkdir(exist_ok=True)
    for name in sys.argv[1:] or ARCH:
        kind, R = name.split('_R')
        c = molecule_case(kind, float(R), build_matrix=False)
        assert abs(c['mf'].e_tot - float(ARCH[name]['Eref'])) < 1e-6
        eri8 = ao2mo.restore(8, c['eri'], c['norb'])
        np.savez_compressed('data/integrals/' + name + '.npz', h1=c['h1'], eri8=eri8, ecore=c['ecore'], nelec=c['nelec'])
        print(name, basis_id(c['h1'], eri8, c['ecore']), flush=True)
