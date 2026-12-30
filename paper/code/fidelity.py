"""Direct FCI concentration check using sector diagonalization at dissociation.
The original numerical records use sparse tail checkpoints and no solver states."""
import numpy as np,json
from pathlib import Path
from scipy.sparse.linalg import eigsh
from molecules import molecule_case
import sys,time
def run(name):
    t=time.time()
    d=json.loads(Path('data/cases/'+name+'.json').read_text())
    kind,x=name.split('_R')
    H=molecule_case(kind,float(x))['H']
    print(name,'built',time.time()-t,flush=True)
    # Drop round-off and bound the perturbation in spectral norm by the row norm.
    dr=0.
    for start in range(0,H.shape[0],512):
        a,b=H.indptr[start],H.indptr[min(start+512,H.shape[0])]
        v=H.data[a:b]; tiny=abs(v)<1e-11
        dr=max(dr,float(np.max(np.add.reduceat(abs(v)*tiny,H.indptr[start:min(start+512,H.shape[0])]-a))))
        v[tiny]=0.
    H.eliminate_zeros()
    w,U=eigsh(H,k=2,which='SA',tol=1.e-12,ncv=min(60,H.shape[0]),v0=np.random.default_rng(42).normal(size=H.shape[0]))
    res=np.linalg.norm(H@U-U*w,axis=0)
    F=np.cumsum(np.sort(U[:,0]**2)[::-1])
    s=[int(d['cost_'+method+'_e1']) for method in ('tpm','sci')]
    out=dict(name=name,energies=w.tolist(),residual=res.tolist(),drop_bound=dr,archive_E0_difference=w[0]-d['E0'],gap=w[1]-w[0],F_tpm=F[s[0]-1],F_sci=F[s[1]-1],k90=int(np.searchsorted(F,.90)+1),k95=int(np.searchsorted(F,.95)+1),k99=int(np.searchsorted(F,.99)+1))
    out['tail_checkpoint_error']=max(abs(1-F[int(k[6:])-1]-v) for k,v in d.items() if k.startswith('tau2_k') and v is not None and int(k[6:])<=len(F))
    print(out,time.time()-t,flush=True)
    Path('data/fidelity').mkdir(exist_ok=True)
    Path('data/fidelity/'+name+'.json').write_text(json.dumps(out,indent=2))
    if name=='H10_R3.00': np.save('data/weights.npy',np.sort(U[:,0]**2)[::-1])
if __name__=='__main__':
    for name in sys.argv[1:] or ['H4_R3.00','H6_R3.00','H8_R3.00','H10_R3.00']:run(name)
