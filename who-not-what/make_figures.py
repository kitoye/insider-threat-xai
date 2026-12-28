"""Draws Figures 1 to 6 from the saved per-fold results. Usage: python make_figures.py   (reads results/, writes figures/)"""
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
mpl.rcParams.update({'hatch.linewidth':.7,'font.family':['Liberation Sans','DejaVu Sans'],'font.size':8,'axes.titlesize':8.5,'axes.titleweight':'bold',
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888','axes.linewidth':.6,'xtick.color':'#333','ytick.color':'#333',
 'xtick.major.width':.6,'ytick.major.width':.6,'pdf.fonttype':42})
GREY,BLUE='#767676','#2a6fc4'
W=7.1
BB=dict(fc='white',ec='none',pad=.6)
r4=pd.read_csv('results/r4.2_and_kaggle/cert_folds.csv').query('tuned==0'); r5=pd.read_csv('results/r5.2/cert_folds.csv').query('tuned==0')
kg=pd.read_csv('results/kaggle_day_level/kag_folds.csv')
pf=pd.read_csv('results/r4.2_and_kaggle/per_fold.csv')          # Kaggle Task B, balanced rows (Table 8)
pf=pf.assign(test=pf.prot.map({'record':'random','grouped':'disjoint'}),feats=pf['sub'].map({'all':'all','behav':'behav','static':'fixed'}),
   model=pf.model.replace({'No AE':'NN','AE d=16':'AE'}))
# No AE is the 32-16 perceptron in Table 8
pf=pf.groupby(['test','feats','model','rep','fold'],as_index=False).auc.mean()
ts=pd.read_csv('results/r4.2_and_kaggle/time_split_strict.csv').query("fam=='XGB' and feats=='all' and tuning=='published'")
ts=ts.groupby(['cut','fold','test'],as_index=False).auc.mean()
DS=['Kaggle','CERT r4.2','CERT r5.2']; FR={'Kaggle':kg,'CERT r4.2':r4,'CERT r5.2':r5}
def get(ds,task,test,feats,model='XGB',m='auc'):
    d=pf if (ds=='Kaggle' and task=='B' and m=='auc') else FR[ds][FR[ds].task==task]
    d=d[(d.test==test)&(d.feats==feats)&(d.model==model)].sort_values(['rep','fold'])
    assert len(d)==15,(ds,task,test,feats,model,len(d)); return d[m].values
def pts(ax,v,y,c,off,filled,vert=False,lab=None,s=30):
    j=np.linspace(-.05,.05,len(v))
    a=(y+off+j,v) if vert else (v,y+off+j)
    ax.scatter(*a,s=5,color=c,alpha=.35,lw=0,zorder=2)
    p=(y+off,v.mean()) if vert else (v.mean(),y+off)
    ax.scatter(*p,s=s,facecolor=c if filled else 'white',edgecolor=c,lw=1.3,zorder=4)
def leg(fig,a,b,y=1.0,extra='Each test fold'):
    h=[Line2D([],[],marker='o',ls='',mfc='white',mec=GREY,mew=1.3,ms=5.5),Line2D([],[],marker='o',ls='',mfc=BLUE,mec=BLUE,ms=5.5),Line2D([],[],marker='o',ls='',color='#999',ms=2.5)]
    fig.legend(h,[a,b,extra],loc='upper center',bbox_to_anchor=(.5,y),ncol=3,frameon=False,handletextpad=.3,columnspacing=1.8)
def save(fig,n):
    for ax in fig.axes:                                   # no point may fall outside its panel
        for col in ax.collections:
            o=np.asarray(col.get_offsets()); 
            if len(o): assert (o[:,0]>=ax.get_xlim()[0]).all() and (o[:,0]<=ax.get_xlim()[1]).all() and (o[:,1]>=ax.get_ylim()[0]).all() and (o[:,1]<=ax.get_ylim()[1]).all(),(n,o.min(0),o.max(0))
    fig.savefig(f'figures/{n}.pdf',bbox_inches='tight',pad_inches=.04); fig.savefig(f'figures/{n}.png',dpi=400,bbox_inches='tight',pad_inches=.04); plt.close(fig)

# ---- Fig 1: the three splits
fig,axs=plt.subplots(1,3,figsize=(W,2.25)); rng=np.random.default_rng(3); nE,nD=8,14
def grid(ax,colour,title):
    for e in range(nE):
        for d in range(nD): k=colour(e,d); ax.add_patch(Rectangle((d,nE-1-e),.88,.8,facecolor=k,lw=0,edgecolor='white',hatch='/////' if k==SEEN else None))
    ax.set(xlim=(-.1,nD),ylim=(-.2,nE),xticks=[],yticks=[],xlabel='Days'); ax.set_title(title,loc='left',pad=5)
    for s in ax.spines.values(): s.set_visible(False)
TR='#d9d9d9'; SEEN='#8a8a8a'; NEW=BLUE; UN='#f6f6f6'
mask=np.zeros(nE*nD,bool); mask[rng.choice(nE*nD,nE*nD//5,replace=False)]=1; mask=mask.reshape(nE,nD); assert mask.any(1).sum()>=7
grid(axs[0],lambda e,d:SEEN if mask[e,d] else TR,'(a) Random'); axs[0].set_ylabel('Employees')
grid(axs[1],lambda e,d:NEW if e>=nE-2 else TR,'(b) Employee-separated')
grid(axs[2],lambda e,d:(TR if d<9 else SEEN) if e<nE-2 else (UN if d<9 else NEW),'(c) Time')
axs[2].plot([8.94,8.94],[-.1,nE],color='#333',lw=1,ls=(0,(3,2))); 
h=[Rectangle((0,0),1,1,fc=c,ec='#ccc' if c==UN else 'white',lw=.5 if c==UN else 0,hatch='/////' if c==SEEN else None) for c in (TR,SEEN,NEW,UN)]
fig.legend(h,['Training day','Test day, familiar employee','Test day, unseen employee','Not used'],loc='lower center',bbox_to_anchor=(.5,-.07),ncol=4,frameon=False,handlelength=1,handleheight=1,columnspacing=1.6)
fig.subplots_adjust(wspace=.12,bottom=.14); save(fig,'fig1_splits')

# ---- Fig 2: XGBoost, every task and feature group
FE=[('fixed','Fixed attributes'),('behav','Behaviour'),('all','All features')]
fig,axs=plt.subplots(2,3,figsize=(W,3.5),sharex=True,sharey=True)
for r,(t,tn) in enumerate([('B','Task B, insider'),('A','Task A, malicious day')]):
    for c,ds in enumerate(DS):
        ax=axs[r,c]; ax.axvline(.5,color='#888',lw=.8,ls=(0,(3,2)),zorder=0)
        for i,(f,_) in enumerate(FE):
            a,b=get(ds,t,'random',f),get(ds,t,'disjoint',f); y=2-i
            ax.plot([a.mean(),b.mean()],[y,y],color='#c9c9c9',lw=1.6,zorder=1,solid_capstyle='butt')
            pts(ax,a,y,GREY,0,False); pts(ax,b,y,BLUE,0,True)
            close=abs(a.mean()-b.mean())<.1
            ax.annotate(f'{b.mean():.3f}',(b.mean(),y),xytext=(-3 if close else 0,8),textcoords='offset points',ha='right' if close else 'center',fontsize=7,color='#111',bbox=BB,zorder=5)
            ax.annotate(f'{a.mean():.3f}',(a.mean(),y),xytext=(3 if close else 0,8),textcoords='offset points',ha='left' if close else 'center',fontsize=7,color='#555',bbox=BB,zorder=5)
        if r==0: ax.set_title(ds,pad=6)
        ax.set(xlim=(.2,1.1),ylim=(-.45,2.6),yticks=[2,1,0],yticklabels=[n for _,n in FE],xticks=[.2,.4,.6,.8,1.0]); ax.tick_params(axis='y',length=0)
        if c==0: ax.set_ylabel(tn,fontweight='bold',labelpad=6)
        if r==1: ax.set_xlabel('ROC-AUC')
leg(fig,'Random split (mean)','Unseen employees (mean)',1.03); fig.subplots_adjust(top=.88,wspace=.08,hspace=.14); save(fig,'fig2_main')

# ---- Fig 3: behaviour only, Task B, five models
MO=[('LR','Logistic regression'),('RF','Random Forest'),('XGB','XGBoost'),('NN','Perceptron'),('AE','Autoencoder + perceptron')]
fig,axs=plt.subplots(1,3,figsize=(W,2.35),sharex=True,sharey=True)
for ax,ds in zip(axs,DS):
    ax.axvline(.5,color='#888',lw=.8,ls=(0,(3,2)),zorder=0)
    for i,(m,_) in enumerate(MO):
        a,b=get(ds,'B','random','behav',m),get(ds,'B','disjoint','behav',m); y=4-i
        ax.plot([a.mean(),b.mean()],[y,y],color='#c9c9c9',lw=1.6,zorder=1); pts(ax,a,y,GREY,0,False); pts(ax,b,y,BLUE,0,True)
    ax.set_title(ds,pad=6); ax.set(xlim=(.45,1.02),ylim=(-.5,4.5),yticks=range(5),yticklabels=[n for _,n in MO][::-1],xlabel='ROC-AUC',xticks=[.5,.6,.7,.8,.9,1]); ax.tick_params(axis='y',length=0)
leg(fig,'Random split (mean)','Unseen employees (mean)',1.07); fig.subplots_adjust(top=.82,wspace=.08); save(fig,'fig3_behaviour')

# ---- Fig 4: average precision, Task A
fig,axs=plt.subplots(1,3,figsize=(W,1.75),sharex=True,sharey=True)
for ax,ds in zip(axs,DS):
    for i,f in enumerate(['behav','all']):
        a,b=get(ds,'A','random',f,m='prauc'),get(ds,'A','disjoint',f,m='prauc'); y=1-i
        ax.plot([a.mean(),b.mean()],[y,y],color='#c9c9c9',lw=1.6,zorder=1); pts(ax,a,y,GREY,0,False); pts(ax,b,y,BLUE,0,True)
        close=abs(a.mean()-b.mean())<.1
        ax.annotate(f'{b.mean():.3f}',(b.mean(),y),xytext=(-3 if close else 0,8),textcoords='offset points',ha='right' if close else 'center',fontsize=7,color='#111',bbox=BB,zorder=5)
        ax.annotate(f'{a.mean():.3f}',(a.mean(),y),xytext=(3 if close else 0,8),textcoords='offset points',ha='left' if close else 'center',fontsize=7,color='#555',bbox=BB,zorder=5)
    ax.set_title(ds,pad=6); ax.set(xlim=(0,1.05),ylim=(-.5,1.6),yticks=[1,0],yticklabels=['Behaviour','All features'],xlabel='Average precision',xticks=[0,.25,.5,.75,1],xticklabels=['0','0.25','0.50','0.75','1']); ax.tick_params(axis='y',length=0)
leg(fig,'Random split (mean)','Unseen employees (mean)',1.09); fig.subplots_adjust(top=.76,wspace=.08); save(fig,'fig4_average_precision')

# ---- Fig 5: change when fixed attributes are added, Task A, unseen employees, paired by fold
fig,axs=plt.subplots(2,3,figsize=(W,3.7),sharey=True,sharex='row')
for r,(m,mn) in enumerate([('auc','Change in ROC-AUC'),('prauc','Change in average precision')]):
    for ax,ds in zip(axs[r],DS):
        ax.axvline(0,color='#555',lw=.9,zorder=0)
        for i,(mo,_) in enumerate(MO):
            d=get(ds,'A','disjoint','all',mo,m)-get(ds,'A','disjoint','behav',mo,m); y=4-i
            ax.scatter(d,y+np.linspace(-.13,.13,15),s=8,color=BLUE,alpha=.45,lw=0,zorder=2); ax.plot([d.mean()]*2,[y-.27,y+.27],color='#111',lw=1.8,zorder=3)
        if r==0: ax.set_title(ds,pad=6)
        ax.set(ylim=(-.6,4.6),yticks=range(5),yticklabels=[n for _,n in MO][::-1],xlabel=mn); ax.tick_params(axis='y',length=0)
fig.legend([Line2D([],[],marker='o',ls='',color=BLUE,alpha=.6,ms=3.5),Line2D([],[],marker='|',ls='',color='#111',ms=9,mew=1.8)],['One test fold','Mean of 15 folds'],loc='upper center',bbox_to_anchor=(.5,1.03),ncol=2,frameon=False)
fig.subplots_adjust(top=.88,wspace=.08,hspace=.42); save(fig,'fig5_added_fixed')

# ---- Fig 6: time split, all features, XGBoost
CUT={'Kaggle':[('90','Day 90'),('120','Day 120')],'CERT r4.2':[('2010-09-01','1 Sep'),('2010-11-01','1 Nov')],'CERT r5.2':[('2010-10-01','1 Oct'),('2010-12-01','1 Dec')]}
fig,axs=plt.subplots(3,3,figsize=(W,5.0),sharey='row')
for r,(t,m,yl,lim) in enumerate([('B','auc','Task B\nROC-AUC',(.2,1.06)),('A','auc','Task A\nROC-AUC',(.81,1.012)),('A','prauc','Task A\nAverage precision',(-.14,1.0))]):
    for c,ds in enumerate(DS):
        ax=axs[r,c]
        if r==0: ax.axhline(.5,color='#888',lw=.8,ls=(0,(3,2)),zorder=0); ax.set_title(ds,pad=8)
        for i,(cut,_) in enumerate(CUT[ds]):
            v={}
            for k,kk in [('same','same employees'),('new','new employees')]:
                if ds=='Kaggle' and t=='B': d=ts[(ts.cut==int(cut))&(ts.test==kk)].auc.values
                else:
                    q=FR[ds]; d=q[(q.task==t)&(q.test==f'{cut} {k}')&(q.feats=='all')&(q.model=='XGB')][m].values
                assert len(d)==5; v[k]=d
            a,b=v['same'],v['new']; ax.plot([i,i],[a.mean(),b.mean()],color='#c9c9c9',lw=1.6,zorder=1)
            pts(ax,a,i,GREY,0,False,True); pts(ax,b,i,BLUE,0,True,True)
            gap=(a.mean()-b.mean())/(lim[1]-lim[0]); o=5 if abs(gap)<.12 else 0
            if gap<0: o=-o
            ax.annotate(f'{a.mean():.3f}',(i,a.mean()),xytext=(9,o),textcoords='offset points',va='center',fontsize=7,color='#555',bbox=BB,zorder=5)
            ax.text(i,.045,f'{chr(916)} {a.mean()-b.mean():.3f}'.replace('-','\u2212'),transform=ax.get_xaxis_transform(),ha='center',fontsize=7,color='#111',fontweight='bold')
            ax.annotate(f'{b.mean():.3f}',(i,b.mean()),xytext=(9,-o),textcoords='offset points',va='center',fontsize=7,color='#111',bbox=BB,zorder=5)
        ax.set(xlim=(-.45,1.6),ylim=lim,xticks=[0,1]); ax.set_xticklabels([n for _,n in CUT[ds]] if r==2 else ['','']); ax.tick_params(axis='x',length=0)
        if c==0: ax.set_ylabel(yl)
        ax.set_yticks([[.4,.6,.8,1],[.85,.9,.95,1],[0,.25,.5,.75,1]][r])
        if r==2: ax.set_xlabel('Training stops before')
leg(fig,'Same employees, later days (mean)','Unseen employees, later days (mean)',1.01); fig.align_ylabels(); fig.subplots_adjust(top=.9,wspace=.08,hspace=.16); save(fig,'fig6_time_split')
