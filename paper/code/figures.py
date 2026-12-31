import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd,json
from matplotlib.ticker import PercentFormatter
from pathlib import Path
plt.rcParams.update({'font.size':9.5,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#758490','axes.labelcolor':'#1b3246','axes.titlecolor':'#142D42','axes.titleweight':'bold','text.color':'#1b3246','xtick.color':'#314b5b','ytick.color':'#314b5b','pdf.fonttype':42,'axes.axisbelow':True,'axes.titlesize':10})
navy,sea,rust,gray='#173f62','#008277','#b3481e','#627280'
def pair(a,b,h=2.64):
    fig,axs=plt.subplots(1,2,figsize=(7.05,h),layout='constrained')
    for ax,t in zip(axs,[a,b]):
        ax.set_title(t,loc='left',pad=9)
        ax.grid(axis='y',color='#dbe4e8',lw=.6)
    return axs
def save(n):
    plt.savefig('figures/'+n+'.pdf',bbox_inches='tight',pad_inches=.04)
    plt.close()
n=np.arange(4,11,2)
def rows(folder):return [json.loads(Path('data/'+folder+'/H%d_R3.00.json'%i).read_text()) for i in n]
st=rows('states'); f=rows('fidelity');c=rows('cases')
a,b=pair('a   Energy error (mHa)','b   Squared ground-state overlap')
a.axhline(1.6,ls='--',color=gray,lw=1);a.text(-.43,1.65,'Chemical accuracy',color=gray,fontsize=9)
x=np.arange(4)
for j,(m,lab,col) in enumerate([('tpm','TPM',navy),('sci','SCI',sea)]):
    y=[t['tpm'] if j==0 else t['sci'][-1] for t in st]
    loc=x+(j-.5)*.36
    a.bar(loc,[v['error']*1000 for v in y],.33,label=lab,color=col)
    b.bar(loc,[v['fidelity'] for v in y],.33,color=col)
    b.scatter(loc,[v['F_'+m] for v in f],marker='_',s=115,linewidths=2.2,color=rust,label='Support ceiling' if not j else None)
a.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,.82),fontsize=9)
b.legend(frameon=False,loc='upper right',fontsize=8.5,handlelength=1)
a.set_ylim(0,1.85);b.set_ylim(0,1.03);b.yaxis.set_major_formatter(PercentFormatter(1))
for ax in a,b:ax.set_xticks(x,[r'$\mathrm{H}_{%d}$'%i for i in n])
save('chains')
a,b=pair('a   Best possible fidelity in H$_{10}$','b   SCI support at 3 Å',2.8)
F=np.cumsum(np.load('data/weights.npy'))
a.semilogx(np.arange(1,len(F)+1),F,color=navy,lw=2)
for k,lab,offset in [(724,'TPM',(0,13)),(1110,'SCI',(14,-3))]:
    a.scatter(k,F[k-1],s=28,color=rust,zorder=4)
    a.annotate(lab,(k,F[k-1]),xytext=offset,textcoords='offset points',ha='right' if k==724 else 'left',color=rust,fontsize=8.7)
a.plot([10,5112,5112],[.9,.9,0],ls='--',color=sea,lw=1)
a.text(13,.92,'90% at 5,112',color=sea,fontsize=9)
a.set(xlim=(10,65000),ylim=(0,1.04),xlabel='Determinants');a.yaxis.set_major_formatter(PercentFormatter(1))
for k,lab,col,style in [('cost_sci_e1','1.6 mHa',navy,'o-'),('cost_sci_gap4',r'$\Delta/4$',rust,'^-')]:
    b.semilogy(n,[v[k] for v in c],style,color=col,label=lab)
b.semilogy(n,[t['k90'] for t in f],'s--',color=sea,label='90% minimum')
b.set_xticks(n);b.set_xlabel('Hydrogen atoms');b.legend(frameon=False,fontsize=8.6)
save('support')
d=pd.read_csv('data/dmrg_summary.csv',index_col=0).drop(index=['C2_R1.60','C2_R2.00'])
a,b=pair('a   DMRG support at bond dimension 16','b   H$_{10}$ across bond lengths',2.75)
for key,lab,col,marker in [('exact','Exact width',navy,'o'),('bound','Integral bound',sea,'^')]:
    a.scatter(d.s_skqd,d[key],s=17,color=col,marker=marker,alpha=.82,label=lab)
a.plot([5,4e4],[5,4e4],ls='--',lw=.9,color=gray)
a.set(xscale='log',yscale='log',xlabel='Exact support',ylabel='Estimated support')
a.legend(frameon=False,fontsize=8,loc='upper left')
z=d.loc[d.index.str.startswith('H10')];R=[float(i.split('_R')[-1]) for i in z.index]
for key,lab,col,marker in [('s_skqd','FCI',rust,'s'),('exact','Exact width',navy,'o'),('bound','Integral bound',sea,'^')]:
    b.semilogy(R,z[key],marker+'-',color=col,label=lab,ms=4)
    if key!='s_skqd':
        off=-.02 if key=='exact' else .02
        b.vlines(np.array(R)+off,z[key+'_min'],z[key+'_max'],color=col,lw=1.1,alpha=.6)
b.set(ylim=(100,47000),xlabel='Spacing (Å)',ylabel='Support');b.set_xticks([1,1.5,2,2.5,3])
save('dmrg')
