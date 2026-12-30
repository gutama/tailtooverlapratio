"""Independent D=16 reconstruction and ablation of the spectral width.
Runs from the source root. Each molecule gets STARTS seeded random starts. The state with the
lowest variational energy is kept, a choice that uses no exact data. Energies and support
estimates of every start are recorded, because at D=16 the sweeps often stop in local optima.
block2 may give different local optima on different systems.
"""
import numpy as np, json,tempfile,sys
from pathlib import Path
from sampling import ARCH,molecule_case
from pyblock2.driver.core import DMRGDriver,SymmetryTypes
from block2 import Random
STARTS=40
EPS=.0016
def support(p,W):
    """Smallest s whose tail in the sorted probabilities p is at most EPS/(4W)."""
    tail=np.r_[np.cumsum(p[::-1])[::-1],0]
    return int(np.flatnonzero(tail<=EPS/(4*W))[0])
def run(name):
    kind,x=name.split('_R')
    c=molecule_case(kind,float(x),build_matrix=False)
    h,g=c["h1"],c["eri"]
    n=len(h); m=sum(c["nelec"])
    op=g.transpose(0,2,1,3).reshape(n*n,n*n)
    W=m*np.ptp(np.linalg.eigvalsh(h))+(m*(m-1)//2)*np.ptp(np.linalg.eigvalsh(op))
    L=float(ARCH[name]['Lambda'])
    assert W>=L-1e-9
    with tempfile.TemporaryDirectory() as tmp:
        d=DMRGDriver(scratch=tmp,symm_type=SymmetryTypes.SZ,n_threads=1,stack_mem=300000000)
        d.initialize_system(n_sites=n,n_elec=m,spin=0)
        order=np.array(d.orbital_reordering(h,g))
        mpo=d.get_qc_mpo(h1e=h[order][:,order],g2e=g[order][:,order][:,:,order][:,:,:,order],ecore=c['ecore'],iprint=0)
        hf=np.where(order<m//2,3,0)
        starts=[];best=None
        for seed in range(1,STARTS+1):
            Random.rand_seed(seed)
            tag='D16S%d'%seed
            ket=d.get_random_mps(tag=tag,bond_dim=16,nroots=1)
            e=d.dmrg(mpo,ket,n_sweeps=12,bond_dims=[16]*12,noises=[1e-4]*4+[1e-5]*4+[0.]*4,thrds=[1e-10]*12,iprint=0)
            det,a=d.get_csf_coefficients(ket,cutoff=1e-7,iprint=0)
            a=np.array(a,dtype=float); det=np.asarray(det)
            norm=float(a@a)
            p=a**2/norm
            d2=float(p[(det==hf).all(axis=1)].sum())
            p=np.sort(p)[::-1]
            starts.append(dict(seed=seed,energy=float(e),weight=norm,ref=d2,s_exact=support(p,L),s_bound=support(p,W)))
            if best is None or e<best[0]: best=(e,p,starts[-1])
        e,p,b=best
        out=dict(name=name,order=order.tolist(),energy=b['energy'],weight=b['weight'],ref=b['ref'],bound=W,exact=L,seed=b['seed'],starts=starts)
        Path('data/dmrg').mkdir(exist_ok=True)
        np.savez_compressed('data/dmrg/'+name+'.npz',prob=p)
        Path('data/dmrg/'+name+'.json').write_text(json.dumps(out))
        print(name,b,W/L,len(p),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or ARCH: run(name)
