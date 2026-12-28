"""Neural models in JAX, matching the published Keras AE-MLP: Glorot-uniform init, zero bias, Adam(1e-3, eps 1e-7),
batch 32, 50 epochs, first 90% of (shuffled) training rows used for fitting, as Keras validation_split=0.1 does."""
import os
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=false')
import jax,jax.numpy as jnp,numpy as np
from functools import partial
from sklearn.preprocessing import StandardScaler
def init(key,sizes):
    P=[]
    for a,b in zip(sizes[:-1],sizes[1:]):
        key,k=jax.random.split(key); l=np.sqrt(6/(a+b)); P.append((jax.random.uniform(k,(a,b),minval=-l,maxval=l),jnp.zeros(b)))
    return P
def fwd(P,x,last_relu=False,drop=0.,key=None):
    for i,(W,b) in enumerate(P):
        x=x@W+b
        if i<len(P)-1 or last_relu:
            x=jax.nn.relu(x)
            if key is not None:
                key,k=jax.random.split(key); x=x*jax.random.bernoulli(k,1-drop,x.shape)/(1-drop)
    return x
@partial(jax.jit,static_argnames=('kind','epochs','bs','use_drop'))
def train(P,X,Y,key,kind,epochs,bs,lr,l2,drop,use_drop):
    n=X.shape[0]; nb=n//bs
    def loss(P,x,y,k):
        o=fwd(P,x,drop=drop,key=k if use_drop else None)
        d=jnp.mean((o-y)**2) if kind=='mse' else jnp.mean(jax.nn.softplus(o[:,0])-y*o[:,0])
        return d+l2*sum(jnp.sum(W**2) for W,_ in P)
    g=jax.grad(loss)
    def ep(c,k):
        perm=jax.random.permutation(k,n)[:nb*bs].reshape(nb,bs)
        def st(c,ix):
            P,m,v,t,k=c; k,kk=jax.random.split(k); G=g(P,X[ix],Y[ix],kk); t=t+1
            m=jax.tree.map(lambda a,b:.9*a+.1*b,m,G); v=jax.tree.map(lambda a,b:.999*a+.001*b*b,v,G)
            s=lr*jnp.sqrt(1-.999**t)/(1-.9**t)
            P=jax.tree.map(lambda p,a,b:p-s*a/(jnp.sqrt(b)+1e-7),P,m,v); return (P,m,v,t,k),None
        return jax.lax.scan(st,c,perm)[0],None
    z=jax.tree.map(jnp.zeros_like,P); key,k0=jax.random.split(key)
    c,_=jax.lax.scan(ep,(P,z,z,0.,k0),jax.random.split(key,epochs)); return c[0]
class Net:
    """d=None: no autoencoder. hidden: classifier layers."""
    def __init__(s,d=16,hidden=(32,16),lr=1e-3,l2=0.,drop=0.,epochs=50,bs=32,seed=42,holdout=.1): s.__dict__.update(locals())
    def fit(s,X,y):
        s.sc=StandardScaler().fit(X); Z=jnp.asarray(s.sc.transform(X),jnp.float32); y=jnp.asarray(y,jnp.float32); n=int(Z.shape[0]*(1-s.holdout)); p=Z.shape[1]
        k=jax.random.split(jax.random.PRNGKey(s.seed),4); s.enc=None
        if s.d:
            A=train(init(k[0],[p,32,s.d,32,p]),Z[:n],Z[:n],k[1],'mse',50,32,1e-3,0.,0.,False); s.enc=A[:2]; Z=fwd(s.enc,Z,True)
        s.clf=train(init(k[2],[Z.shape[1],*s.hidden,1]),Z[:n],y[:n],k[3],'bce',s.epochs,s.bs,s.lr,s.l2,s.drop,s.drop>0); return s
    def predict(s,X):
        Z=jnp.asarray(s.sc.transform(X),jnp.float32)
        if s.enc is not None: Z=fwd(s.enc,Z,True)
        return np.asarray(jax.nn.sigmoid(fwd(s.clf,Z)[:,0]))
