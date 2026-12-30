"""Regenerate numerical comparisons from the data bundled with this revision."""
import json,glob
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
def frame(folder):
    return pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob('data/'+folder+'/*.json'))]).set_index('name')
a=frame('cases').join(frame('extra/skqd_rel'))
assert len(a)==58 and (a.eps_abs==.0016).all()
spin=a.group!='molecule'
assert spin.sum()==21
# For the spin models both archived records must describe one distribution.
assert (abs(a.tau2_k100-a.tau2_k100_relE)[spin].dropna()<1e-8).all() and np.allclose(a.d2_ref[spin],a.d2_ref_relE[spin],rtol=1e-6)
# Molecules use one saved integral set, one ground-state vector and matched solver runs.
can=frame('canonical')
assert len(can)==37 and set(can.index)==set(a.index[~spin])
base=['E0','E1','Emax','gap','Lambda','gamma','E_ref','d2_ref','l1','tau2_k100','s_tpm','s_skqd','eps_relE','s_tpm_relE','s_skqd_relE']
for col in base+['cost_'+m+'_'+t for m in ('tpm','sci') for t in ('e1','relE','gap4')]+['cost_dmrg_e1','cost_dmrg_relE']:
    a.loc[can.index,col]=can[col].astype(float)
# With one distribution, a looser tolerance cannot need a larger support or budget.
for f in ('s_tpm','s_skqd','cost_tpm','cost_sci','cost_dmrg'):
    x,y=(f,f+'_relE') if f[0]=='s' else (f+'_e1',f+'_relE')
    assert ((a[y]-a[x])*np.sign(a.eps_relE-.0016)).dropna().le(0).all(),f
print('One distribution per case and monotone supports in all',len(a),'cases')
a['tau']=a.tau2_k100.fillna(0.)
a['ratio']=a.tau/a.d2_ref
a['ell']=a.l1**2
def cv(data,cols,y):
    X=np.log10(np.maximum(data[['dim']+cols].to_numpy(float),1e-16))
    Y=np.log10(data[y].to_numpy(float))
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    res=np.zeros(len(Y))
    for f in data.family.unique():
        test=(data.family==f).to_numpy()
        xt=X[~test]; mu=xt.mean(0);std=xt.std(0);std[std==0]=1
        Z=np.column_stack([np.ones(len(X)),(X-mu)/std])
        b=np.linalg.lstsq(Z[~test],Y[~test],rcond=None)[0]
        res[test]=Z[test]@b-Y[test]
    return np.sqrt(np.mean(res**2))
def scores(data):
    out={}
    for target in ('e1','relE'):
        suf='' if target=='e1' else '_relE'
        for met in ('tpm','sci','dmrg'):
            out[met+'_'+target]={lab:cv(data,cols,'cost_'+met+'_'+target) for lab,cols in
                [('size',[]),('gap_ref',['gamma','d2_ref']),('tail',['tau']),('ratio',['ratio']),('l1sq',['ell']),('T',['s_tpm'+suf]),('Q',['s_skqd'+suf])]}
    return pd.DataFrame(out)
primary=a[(a.gap>1e-9)&(a.d2_ref>1e-12)]
assert len(primary)==56 and set(a.index)-set(primary.index)=={'C2_R1.60','C2_R2.00'}
assert primary[['cost_'+m+'_'+t for m in ('tpm','sci','dmrg') for t in ('e1','relE')]].notna().all().all()
for label,data in [('resolved',primary)]:
    scr=scores(data);print(label,len(data));print(scr.round(4).to_string());scr.to_csv('data/cv_'+label+'.csv')
    if label=='resolved':
        diff=[]
        for f in data.family.unique():
            s=scores(data[data.family!=f]);diff.append((s.loc['size']-s.loc['T']).rename(f))
        diff=pd.DataFrame(diff); print('delete-one family, gain');print(diff.round(3).to_string());diff.to_csv('data/deletion.csv')
print('H chain')
for n in [4,6,8,10]:
    nm='H%d_R3.00'%n
    x=a.loc[nm]; j=json.load(open('data/fidelity/'+nm+'.json'))
    print(n,x.gap*1000,x.cost_tpm_e1,x.cost_sci_e1,j['F_tpm'],j['F_sci'],j['k90'],x.cost_tpm_gap4,x.cost_sci_gap4)
    assert x.tpm_runs[str(int(x.cost_tpm_gap4))]['err_iter']<=x.gap/4
    assert dict(x.sci_traj)[x.cost_sci_gap4]<=x.gap/4
    fn=Path('data/states/'+nm+'.json')
    if fn.exists():
        v=json.loads(fn.read_text())
        for label,s in [('tpm',v['tpm']),('sci',v['sci'][-1])]:
            assert s['size']<=x['cost_'+label+'_e1'] and s['fidelity']<j['F_'+label]+1e-8
            print(label,s)
mol=a[a.group=='molecule'].copy()
starts={}
for name,r in mol.iterrows():
    d=json.load(open('data/dmrg/'+name+'.json'))
    assert d['basis']==can.basis[name]
    prob=np.load('data/dmrg/'+name+'.npz')['prob']
    assert d['bound']>=r.Lambda-1e-8
    S=pd.DataFrame(d['starts']); starts[name]=S
    assert len(S)==40 and d['energy']==S.energy.min() and d['energy']>=r.E0-1e-8
    tail=np.r_[np.cumsum(prob[::-1])[::-1],0]
    for label,W in [('exact',d['exact']),('bound',d['bound'])]:
        mol.loc[name,label]=np.flatnonzero(tail<=.0016/(4*W))[0]
        assert mol.loc[name,label]==S['s_'+label][S.energy.idxmin()]
        mol.loc[name,label+'_min'],mol.loc[name,label+'_max']=S['s_'+label].min(),S['s_'+label].max()
    mol.loc[name,'HF_missing']=int(d['ref']==0)
    mol.loc[name,'factor']=d['bound']/d['exact']
    mol.loc[name,'err']=d['energy']-r.E0
    mol.loc[name,'err_max']=S.energy.max()-r.E0
    mol.loc[name,'norm']=d['weight']
print('DMRG',mol.HF_missing.sum(),'missing, widths',mol.factor.min(),mol.factor.median(),mol.factor.max(), 'min norm',mol.norm.min())
print('supports changed',sum(mol['bound']>mol.exact))
mol[['s_skqd','exact','exact_min','exact_max','bound','bound_min','bound_max','factor','HF_missing','err','err_max','norm']].to_csv('data/dmrg_summary.csv')
md=mol.loc[mol.index.isin(primary.index)]
assert len(md)==35
for label in ['dim','s_skqd','exact','bound']:
    print('D16',label,spearmanr(md[label],md.s_skqd).statistic, np.median(md[label]/md.s_skqd), *[cv(md,[] if label=='dim' else [label],'cost_'+m+'_e1') for m in ['tpm','sci']])
miss=mol[mol.err>.0016]
print('lowest of 40 starts misses 1.6 mHa',len(miss),'of',len(mol));print((miss.err*1000).round(2).to_string())
print('any start misses',int((mol.err_max>.0016).sum()),'estimate varies over starts',int((mol.exact_max>mol.exact_min).sum()))
one=[]
for i in range(40):
    t=md[['family','dim','s_skqd','cost_tpm_e1','cost_sci_e1']].copy()
    for l in ['exact','bound']: t[l]=[float(starts[n]['s_'+l][i]) for n in t.index]
    one.append({(l,c):v for l in ['exact','bound'] for c,v in [('rho',spearmanr(t[l],t.s_skqd).statistic),('ratio',np.median(t[l]/t.s_skqd)),('tpm',cv(t,[l],'cost_tpm_e1')),('sci',cv(t,[l],'cost_sci_e1'))]})
print('one start per molecule, range over 40 seeds');print(pd.DataFrame(one).agg(['min','median','max']).round(3).T.to_string())
print('H10');print(mol.loc[mol.index.str.startswith('H10'),['s_skqd','exact','exact_min','exact_max','bound','bound_min','bound_max','err','err_max']].to_string())
orb=pd.read_csv('data/orbitals.csv')
c,n,b=[orb[orb.orb==o].set_index('name').loc[mol.index] for o in ('canonical','cisdno','boys')]
assert (c.SCI==mol.cost_sci_e1).all()
for cap in [1,9]:
    assert (c['k'+str(cap)]==cap).all() and (b['k'+str(cap)]==cap).all()
    use=b['E'+str(cap)]<c['E'+str(cap)]-1e-9
    y=c.SCI.where(~use,b.SCI)
    def gm(x):return np.exp(np.log(x).mean())
    for v in [n.SCI,b.SCI,y]:
        print('orbitals',cap,int((v<c.SCI).sum()),int((v==c.SCI).sum()),int((v>c.SCI).sum()),gm(v/c.SCI),np.median(v/c.SCI),gm((np.maximum(cap,v)+cap)/c.SCI))
    print(y[y>c.SCI])
r=[]
for p in sorted(Path('data/sampling').glob('*.json')):
    d=json.loads(p.read_text());name=d['name'];rec=mol.loc[name]
    assert d['basis']==can.basis[name]
    ends=[]
    for tr in d['trajectories']:
        assert all(row[0]==2**(i+4) for i,row in enumerate(tr))
        assert all(row[2]>.0016 for row in tr[:-1])
        N,k,e=tr[-1]
        assert e<=.0016 or N==2**22 or k==rec['dim']
        ends.append((N,k) if e<=.0016 else (np.inf,np.inf))
    N,k=np.median(ends,axis=0)
    r.append([name,sum(np.isfinite(np.array(ends)[:,0])),N,k,k/min(rec.cost_tpm_e1,rec.cost_sci_e1)])
s=pd.DataFrame(r,columns=['name','seeds','shots','size','ratio']).set_index('name')
s.to_csv('data/sample_summary.csv')
win=s[s.seeds>=2]
print('K10',len(s),len(win),s.seeds.value_counts(),win.ratio.min(),win.ratio.median(),win.shots.min(),win.shots.median(),win.shots.max())
print('misses',s[s.seeds<2].index.tolist());print('wins',win[win.ratio<1])
