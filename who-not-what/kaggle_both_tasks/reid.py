"""Employee re-identification from daily behaviour (after Parashar and Bajaj, arXiv:2612.19212).
A softmax network and a linear probe are trained to name the employee of a day; no malicious label is used.
Identity-only detector: score of a day = probability mass the probe gives to employees who are insiders (label looked up from training days)."""
import numpy as np,jax,jax.numpy as jnp
from functools import partial
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import roc_auc_score,average_precision_score
@partial(jax.jit,static_argnames=('ep','bs'))
def fit(P,X,t,key,ep,bs):
    n=X.shape[0]; nb=n//bs; T=ep*nb
    f=lambda P,x:(jax.nn.relu(x@P[0]+P[1])@P[2]+P[3]) if len(P)==4 else x@P[0]+P[1]
    g=jax.grad(lambda P,x,y:-jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(f(P,x)),y[:,None],1)))
    def E(c,k):
        def S(c,ix):
            P,m,v,i=c; G=g(P,X[ix],t[ix]); i=i+1; m=jax.tree.map(lambda a,b:.9*a+.1*b,m,G); v=jax.tree.map(lambda a,b:.999*a+.001*b*b,v,G)
            lr=3e-3*(1-i/T)+1e-5; s=lr*jnp.sqrt(1-.999**i)/(1-.9**i); return (jax.tree.map(lambda p,a,b:p-s*a/(jnp.sqrt(b)+1e-7),P,m,v),m,v,i),None
        return jax.lax.scan(S,c,jax.random.permutation(k,n)[:nb*bs].reshape(nb,bs))[0],None
    z=jax.tree.map(jnp.zeros_like,P); return jax.lax.scan(E,(P,z,z,0.),jax.random.split(key,ep))[0][0]
def reid(X,e,y,tr,te,kind,seed=0,ep=15):
    """X behaviour, e employee codes, y Task B label. Returns top-1, top-5, chance, identity-only ROC-AUC and average precision."""
    te=te[np.isin(e[te],e[tr])]; C=e.max()+1; q=QuantileTransformer(output_distribution='normal',n_quantiles=200,subsample=100000,random_state=0).fit(X[tr])
    A=np.c_[np.clip(q.transform(X[tr]),-3,3)].astype('float32'); B=np.c_[np.clip(q.transform(X[te]),-3,3)].astype('float32'); d=A.shape[1]; k=jax.random.split(jax.random.PRNGKey(seed),3); H=128
    P=(jax.random.normal(k[0],(d,H))/np.sqrt(d),jnp.zeros(H),jax.random.normal(k[1],(H,C))*.01,jnp.zeros(C)) if kind=='net' else (jnp.zeros((d,C)),jnp.zeros(C))
    P=fit(P,jnp.asarray(A),jnp.asarray(e[tr]),k[2],ep,256); ins=np.zeros(C,'float32'); ins[e[tr][y[tr]==1]]=1
    t1=t5=0; s=[]
    for i in range(0,len(te),20000):
        x=B[i:i+20000]; z=np.asarray(jax.nn.softmax((jax.nn.relu(x@P[0]+P[1])@P[2]+P[3]) if kind=='net' else x@P[0]+P[1])); w=e[te[i:i+20000]]; own=z[np.arange(len(w)),w]; r=(z>own[:,None]).sum(1); t1+=(r==0).sum(); t5+=(r<5).sum(); s.append(z@ins)
    s=np.concatenate(s); n=len(te); return t1/n,t5/n,1/len(np.unique(e[tr])),roc_auc_score(y[te],s),average_precision_score(y[te],s),n
