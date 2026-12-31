"""Consistency checks for the archived and newly calculated results."""
from sampling import allocation,ARCH
from molecules import basis_id
from pathlib import Path
import json
import numpy as np
for k in [1,3,10,30,100]:
    totals=np.zeros(k,dtype=int)
    for m in range(4,23):
        N=1<<m
        totals+=allocation(totals.sum(),N-totals.sum(),k)
        assert totals.sum()==N and np.ptp(totals)<=1 and min(totals)>=0
print('Exact shot schedules passed for K=1,3,10,30,100.')
def get(folder,name):return json.loads(Path('data/'+folder+'/'+name+'.json').read_text())
assert len(ARCH)==37
hits=[];ratios=[]
for nm in ARCH:
    d=get('canonical',nm)
    tr=get('sampling',nm)['trajectories']
    z=np.load('data/integrals/'+nm+'.npz')
    assert basis_id(z['h1'],z['eri8'],float(z['ecore']))==d['basis']==get('sampling',nm)['basis']==get('dmrg',nm)['basis']
    assert len(tr)==3
    v=[]
    for seq in tr:
        assert all(N==2**(m+4) and 0<n<=min(N,d['dim']) for m,(N,n,err) in enumerate(seq))
        assert all(t[-1]>.0016 for t in seq[:-1])
        assert min(t[-1] for t in seq)>-1e-8
        assert all(l[1]<=r[1] and l[2]>=r[2]-1e-8 for l,r in zip(seq,seq[1:]))
        v.append(seq[-1][1] if seq[-1][2]<=.0016 else np.inf)
    hits.append(sum(np.isfinite(v)))
    if np.isfinite(np.median(v)):ratios.append(np.median(v)/min(d['cost_tpm_e1'],d['cost_sci_e1']))
assert np.bincount(hits).tolist()==[6,1,1,29]
assert np.isclose(np.median(ratios),1.5804195804195804) and min(ratios)==1 and ratios.count(1)==2
print('Verified 111 sampling trajectories and one integral set per geometry.')
for n in (4,6,8,10):
    name=f'H{n}_R3.00'
    a=get('cases',name);b=get('fidelity',name);s=get('states',name)
    assert b['basis']==s['basis']==get('canonical',name)['basis']
    assert max(b['residual'])<1e-12 and b['tail_checkpoint_error']<3e-12
    assert b['drop_bound']<1.12e-10
    for lab,v in [('tpm',s['tpm']),('sci',s['sci'][-1])]:
        obs=v['fidelity'];spin=s[lab+'_spin']
        assert abs(obs-spin['singlet']*spin['projected_fidelity'])<1e-7
        assert v['error']<=.0016 and v['size']==a['cost_'+lab+'_e1']
        assert 1-v['error']/b['gap']<=obs<=b['F_'+lab]+1e-9
        assert a['tpm_runs'][str(int(a['cost_tpm_gap4']))]['err_iter']<=a['gap']/4
        assert dict(a['sci_traj'])[a['cost_sci_gap4']]<=a['gap']/4
        print(name,lab,'mHa',round(v['error']*1000,6),'fidelity',round(obs,7),'ceiling',round(b['F_'+lab],7))
F=np.cumsum(np.load('data/weights.npy'))
assert np.allclose(F[[723,1109]],[b['F_tpm'],b['F_sci']])
assert [int(np.searchsorted(F,q)+1) for q in (.90,.95,.99)]==[5112,8109,15549]
assert F[723] <= F[999]-.276*(F[1999]-F[999])
assert F[1109]<= F[999]+.22*(F[999]-F[499])
print('Energy, support and spin checks passed.')
