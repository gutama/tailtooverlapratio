"""Revised molecular sampling experiment. Run from the source root."""
from pathlib import Path
import csv,json,sys,time
import numpy as np
from scipy.sparse.linalg import expm_multiply,eigsh
from scipy import sparse as sp
from molecules import molecule_case
ARCH={r['name']:r for r in csv.DictReader(open('data/orbitals.csv')) if r['orb']=='canonical'}

def allocation(total,add,K):
    """Consecutive draws assigned cyclically, resuming after the previous batch."""
    q,r=divmod(add,K)
    return q+((np.arange(K)-total)%K<r)

def cdfs(H,E0,width,K):
    A=H-(E0+width/2)*sp.eye(H.shape[0],format='csr')
    # Real matrix applied to complex vectors via a linear operator.
    from scipy.sparse.linalg import LinearOperator
    factor=-1j*np.pi/width
    M=LinearOperator(H.shape, matvec=lambda x:factor*(A@x),
         matmat=lambda x:factor*(A@x),rmatvec=lambda x:-factor*(A@x),
         rmatmat=lambda x:-factor*(A@x),dtype=complex)
    phi=np.zeros(H.shape[0],complex);phi[0]=1.
    out=[]
    for j in range(K):
        if j: phi=expm_multiply(M,phi,traceA=factor*A.diagonal().sum())
        p=np.cumsum(abs(phi)**2)
        assert abs(p[-1]-1)<1e-9
        out.append(p/p[-1])
    return out

def sample_cost(H,cd,E0,seed,eps=.0016):
    rng=np.random.default_rng(seed)
    mask=np.zeros(H.shape[0],bool)
    K=len(cd); total=0; last=-1
    counts=np.zeros(K,int)
    traj=[]
    for m in range(4,23):
        N=1<<m
        for j,n in enumerate(allocation(total,N-total,K)):
            idx=np.searchsorted(cd[j],rng.random(n),side="right")
            mask[idx]=True
            counts[j]+=n
            total+=int(n)
        assert total==N and counts.sum()==N and np.ptp(counts)<=1
        idx=np.flatnonzero(mask)
        if len(idx)!=last:
            A=H[idx][:,idx]
            if len(idx)<100:
                E=np.linalg.eigvalsh(A.toarray())[0]
            else:
                E=eigsh(A,k=1,which="SA",return_eigenvectors=False,tol=1e-11,
                        v0=np.random.default_rng(123).normal(size=len(idx)))[0]
            last=len(idx)
            err=float(E-E0)
        traj.append([total,last,err])
        if err<=eps or last==len(mask): break
    return traj

def run(name):
    row=ARCH[name]
    kind,R=name.split('_R')
    t=time.time()
    c=molecule_case(kind,float(R))
    H=c['H']
    e0=float(row['E0']);width=float(row['Lambda'])
    print(name,'built',H.shape,H.nnz,'HF deviation',H[0,0]-float(row['Eref']),time.time()-t,flush=True)
    assert abs(H[0,0]-float(row['Eref']))<1e-6
    cd=cdfs(H,e0,width,10)
    print(name,'evolved',time.time()-t,flush=True)
    results=[]
    for seed in range(1000,1003):
        results.append(sample_cost(H,cd,e0,seed))
        print(name,seed,results[-1][-1],time.time()-t,flush=True)
    Path('data/sampling').mkdir(exist_ok=True)
    Path('data/sampling/'+name+'.json').write_text(json.dumps(dict(name=name,K=10,HF=float(H[0,0]),trajectories=results)))
if __name__=='__main__':
    for nm in sys.argv[1:] or ARCH: run(nm)
