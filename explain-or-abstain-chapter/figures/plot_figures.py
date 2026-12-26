# Draws Figs. 2, 3 and 4 of the chapter from the files in ../results
import os
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=X=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","results")+os.sep
O=os.path.dirname(os.path.abspath(__file__))+os.sep
C={"no_xai":"#257de0","shap_only":"#f47230","gate":"#00b894"}
H={"no_xai":"","shap_only":"////","gate":"...."}
NAME={"no_xai":"No explanation","shap_only":"SHAP only","gate":"Gate (k = 2)"}
ORD=["no_xai","shap_only","gate"]; TXT="#191919"; SEC="#666666"; GRID="#e5e5e5"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"axes.edgecolor":SEC,"axes.labelcolor":TXT,
  "xtick.color":SEC,"ytick.color":SEC,"axes.spines.top":False,"axes.spines.right":False,"hatch.color":"white","hatch.linewidth":0.8})
def bars(ax,xs,vals,errs,keys,w):
    for x,v,e,k in zip(xs,vals,errs,keys):
        ax.bar(x,v,w,color=C[k],hatch=H[k],edgecolor="white",linewidth=1.0,zorder=2)
        ax.errorbar(x,v,yerr=e,color=TXT,capsize=2,lw=0.8,zorder=3)
def grid(ax): ax.yaxis.grid(True,color=GRID,lw=0.6,zorder=0); ax.set_axisbelow(True)
def save(f,n): f.savefig(O+n+".png",dpi=300,bbox_inches="tight"); f.savefig(O+n+".pdf",bbox_inches="tight"); plt.close(f)

# Fig A: same 192 gated alerts, unsupported claims and deletion drop
lf=pd.read_csv(X+"like_for_like_by_seed.csv"); g=lf.groupby("condition")
m,s=g.mean(numeric_only=True),g.std(numeric_only=True)
f,(a1,a2)=plt.subplots(1,2,figsize=(3.9,1.7),gridspec_kw={"wspace":0.5})
x=np.arange(3)*1.25
bars(a1,x,[100*m.loc[k,"unsupported_claim_rate"] for k in ORD],[100*s.loc[k,"unsupported_claim_rate"] for k in ORD],ORD,0.7)
for xi,k in zip(x,ORD): a1.text(xi,100*m.loc[k,"unsupported_claim_rate"]+100*s.loc[k,"unsupported_claim_rate"]+0.8,f'{100*m.loc[k,"unsupported_claim_rate"]:.1f}%',ha="center",color=TXT,fontsize=7)
a1.set_xticks(x,["No\nexplanation","SHAP\nonly","Gate\n(k = 2)"],fontsize=6.3); a1.set_ylabel("Unsupported claims (%)"); a1.set_ylim(0,30); grid(a1)
a1.set_title("(a) Unsupported claims",fontsize=7,color=TXT,loc="left")
w=0.36
for i,k in enumerate(ORD):
    a2.bar(1.25*i-w/2,m.loc[k,"drop_cited"],w,color=C[k],hatch=H[k],edgecolor="white",zorder=2)
    a2.errorbar(1.25*i-w/2,m.loc[k,"drop_cited"],yerr=s.loc[k,"drop_cited"],color=TXT,capsize=2,lw=0.8,zorder=3)
    a2.bar(1.25*i+w/2,m.loc[k,"drop_random"],w,color="#cfcfcf",edgecolor="white",zorder=2)
a2.set_xticks(x,["No\nexplanation","SHAP\nonly","Gate\n(k = 2)"],fontsize=6.3); a2.set_ylabel("Score drop"); a2.set_ylim(0,0.5); grid(a2)
a2.set_title("(b) Score drop, cited vs random",fontsize=7,color=TXT,loc="left")
from matplotlib.patches import Patch
a2.legend(handles=[Patch(facecolor="#9a9a9a",label="Cited"),Patch(facecolor="#cfcfcf",label="Random")],frameon=False,fontsize=6,loc="upper right",handlelength=1.2)
a2.set_ylim(0,0.6)
save(f,"fig2_same_192_alerts")

# Fig B: personal attributes cited in notes, same 192 gated alerts, 3 seeds pooled
sb=pd.read_csv(R+"sensitive_same192_by_alert.csv"); mb=sb.groupby("condition").mean(numeric_only=True)
attrs=[("any_sensitive","Any of the four"),("has_foreign_citizenship","Foreign citizenship"),("has_medical_history","Medical history"),("has_criminal_record","Criminal record"),("employee_origin_country","Country of origin")]
f,ax=plt.subplots(figsize=(3.9,2.05)); y=np.arange(len(attrs)); h=0.25
for j,k in enumerate(ORD):
    vals=[100*mb.loc[k,a] for a,_ in attrs]
    ax.barh(y+(j-1)*h,vals,h,color=C[k],hatch=H[k],edgecolor="white",zorder=2,label=NAME[k])
    for yi,v in zip(y+(j-1)*h,vals): ax.text(v+0.8,yi,f"{v:.0f}",va="center",fontsize=6.5,color=TXT)
ax.set_yticks(y,[n for _,n in attrs]); ax.invert_yaxis(); ax.set_xlabel("Notes citing the attribute (%), same 192 alerts"); ax.set_xlim(0,65)
ax.xaxis.grid(True,color=GRID,lw=0.6,zorder=0); ax.set_axisbelow(True)
ax.legend(frameon=False,fontsize=7,loc="lower right")
save(f,"fig4_personal_attributes")

# Fig 3: abstention trade-off
t=pd.read_csv(R+"tradeoff_by_seed.csv"); t["ab"]=t.abstain_rate*100; t["un"]=t.unsupported_claim_rate*100
g=t.groupby("k"); m=g.mean(numeric_only=True); s=g.std(numeric_only=True); n=g.notes.sum()

f,ax=plt.subplots(figsize=(3.3,2.2))
ax.yaxis.grid(True,color=GRID,lw=0.6,zorder=0); ax.set_axisbelow(True)
ks=["2","3","4"]
ax.plot(m.loc[ks,"ab"],m.loc[ks,"un"],"-",color=C["gate"],lw=1.2,zorder=2)
ax.errorbar(m.loc[ks,"ab"],m.loc[ks,"un"],xerr=s.loc[ks,"ab"],fmt="o",ms=4.5,color=C["gate"],mec="white",mew=0.8,ecolor=C["gate"],capsize=2,lw=0.8,zorder=3)
lab={"2":(56.0,7.0,"center","k = 2\n192 notes"),"3":(83.0,7.0,"center","k = 3\n32 notes"),"4":(101.0,14.0,"right","k = 4\n5 notes")}
for k in ks:
    x,y,ha,txt=lab[k]; px,py=m.loc[k,"ab"],m.loc[k,"un"]
    ax.annotate(txt,(px,py),xytext=(x,y),ha=ha,va="bottom",color=TXT,fontsize=6.5,
        arrowprops=dict(arrowstyle="-",color=SEC,lw=0.6,shrinkA=1,shrinkB=3))
for c,mk,dy in [("no_xai","s",0),("shap_only","^",0)]:
    ax.errorbar(m.loc[c,"ab"],m.loc[c,"un"],yerr=s.loc[c,"un"],fmt=mk,ms=5,color=C[c],mec="white",mew=0.8,ecolor=C[c],capsize=2,lw=0.8,zorder=3)
ax.text(3.5,m.loc["no_xai","un"],f"No explanation, {m.loc['no_xai','un']:.1f}%",va="center",color=TXT,fontsize=6.5)
ax.text(3.5,m.loc["shap_only","un"]+0.9,f"SHAP only, {m.loc['shap_only','un']:.1f}%",va="bottom",color=TXT,fontsize=6.5)
ax.text(40,18.5,"Explain-or-abstain gate:\n0% at every k",color=C["gate"],fontsize=6.5,va="bottom",fontweight="bold")
ax.set_xlim(-4,104); ax.set_ylim(-2,28)
ax.set_xlabel("Abstention rate (% of 600 sampled alerts with no note)"); ax.set_ylabel("Unsupported claims (% of claims)")
f.savefig(O+"fig3_tradeoff.png",dpi=300,bbox_inches="tight"); f.savefig(O+"fig3_tradeoff.pdf",bbox_inches="tight")
