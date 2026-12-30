"""Direct overlaps for independent fixed-budget iterates on the four chains."""
import numpy as np,json,sys
from pathlib import Path
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from molecules import load_case

def info(H,idx,v,g,e):
    return dict(size=len(idx),error=float(v@(H[idx][:,idx]@v)-e),fidelity=float((v@g[idx])**2))
def spin_metrics(n,h,g,e,idx,v):
    from pyscf.fci.spin_op import contract_ss
    def ss(z):return contract_ss(z,n,(n//2,n//2)).ravel()
    w=np.zeros_like(g);w[idx]=v
    assert np.linalg.norm(ss(g))<1e-6
    s2=w@ss(w)
    u=w.copy()
    for J in range(n//2,0,-1):u-=ss(u)/(J*(J+1))
    p=u@u
    u/=np.sqrt(p)
    assert np.linalg.norm(ss(u))<1e-6
    assert abs((g@u)**2*p-(g@w)**2)<1e-7
    return dict(s2=s2,singlet=p,projected_fidelity=(g@u)**2,projected_error=u@(h@u)-e,projected_support_1e8=int(np.sum(abs(u)>1e-8)))
def run(name):
    d=json.loads(Path('data/cases/'+name+'.json').read_text())
    c=load_case(name)
    h=c['H']
    print(name,'built',flush=True)
    # Same numerical cleanup as in fidelity.py
    h.data[abs(h.data)<1e-11]=0
    h.eliminate_zeros()
    e,g=eigsh(h,k=1,which='SA',tol=1e-12,ncv=min(60,h.shape[0]),v0=np.random.default_rng(42).normal(size=h.shape[0]))
    e=float(e[0]);g=g[:,0]
    assert abs(e-d['E0'])<1e-9
    print(name,'ground',e,flush=True)
    nsite=int(name[1:].split("_")[0])
    idx=np.array([0]); diag=h.diagonal()
    tr=[]
    while True:
        energies,vecs=eigh(h[idx][:,idx].toarray(),subset_by_index=[0,0])
        energy=energies[0];v=vecs[:,0]
        tr.append(info(h,idx,v,g,e))
        if len(idx)>=d['cost_sci_e1']: break
        z=h[idx].T@v; z[idx]=0
        imp=z*z/np.maximum(abs(diag-energy),1.e-12)
        count=min(np.count_nonzero(imp),int(np.ceil(len(idx)/4)))
        assert count
        idx=np.r_[idx,np.argpartition(-imp,count-1)[:count]]
    print(name,'SCI',tr[-1],flush=True)
    scispin=spin_metrics(nsite,h,g,e,idx,v)
    k=int(d['cost_tpm_e1']);n=d['tpm_runs'][str(k)]['t']
    idx=np.array([0]);v=np.ones(1);best=np.inf
    # Optionally replay only up to the stored best step to check spin.
    dest=Path('data/states/'+name+'.json')
    import os
    replay=bool(os.environ.get('REPLAY_ONLY'))
    steps=json.loads(dest.read_text())['best_step'] if replay else n
    for it in range(steps):
        z=-(h[idx].T@v)
        z[idx]+=d['Emax']*v
        E=d['Emax']-v@z[idx]
        if E<best:
            best=E; ib=idx; vb=v; step=it+1
        ids=np.flatnonzero(z)
        if len(ids)>k: ids=np.argpartition(-abs(z),k-1)[:k]
        idx=ids; v=z[idx]/np.linalg.norm(z[idx])
    out=dict(name=name,basis=c['basis'],tpm=info(h,ib,vb,g,e),best_step=step,tmax=n,sci=tr)
    out['sci_spin']=scispin
    out['tpm_spin']=spin_metrics(nsite,h,g,e,ib,vb)
    if replay:
        old=json.loads(dest.read_text())
        assert old['best_step']==step and old['sci']==tr and old['tpm']==out['tpm']
    print(name,out['tpm'],step,scispin,out['tpm_spin'],flush=True)
    Path('data/states').mkdir(exist_ok=True)
    Path('data/states/'+name+'.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    for n in sys.argv[1:] or [4,6,8,10]: run('H'+str(n)+'_R3.00')
