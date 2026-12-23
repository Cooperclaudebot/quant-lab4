import sys,os,copy,time,numpy as np; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lab import data as D, account as AC; from lab.strategies import *; from lab.backtest import *; from multiprocessing import Pool
def cx(book='etf',cut=None,start='2005-01-01'):
    d,_=D.fetch(D.BOOKS[book],True); days,P=D.panel(d,D.BOOKS[book],D.day(start)); 
    if cut: days,P=days[:cut],P[:,:cut]
    return Ctx(days,P,D.BOOKS[book])
def peek(k):
    """cutting off the future must never change a past decision"""
    t=time.time(); f=REG[k][0](CX); el=time.time()-t; bad=[]
    for n in (2600,4100):
        g=REG[k][0](cx(cut=n)); 
        for i in list(range(n-300,n,7))+[n-1]:
            if f.plan(i)!=g.plan(i):
                a,b=f.plan(i),g.plan(i); same=str(np.round([list(a['w'].values())],7))==str(np.round([list(b['w'].values())],7)) if 'w' in a else False
                if not same: bad.append((k,n,i)); break
    return k,round(el,1),bad
def rnd(a):
    seed,k=a; g=np.random.default_rng(seed); T,M=3500,12; z=g.normal(0,.01/20,(T,400,M))+g.normal(0,.006/20,(T,400,1))-(.01**2+.006**2)/800; X=100*np.exp(np.cumsum(z.reshape(-1,M),0)).reshape(T,400,M); o=np.vstack([np.full(M,100.),X[:-1,-1]]); P=np.stack([np.zeros((T,M)),o,np.maximum(o,X.max(1)),np.minimum(o,X.min(1)),X[:,-1],g.random((T,M))+.5]); days=np.arange(12000,12000+T); P[0]=days[:,None]; c=Ctx(days,P,list(D.ETF)[:M]); s=REG[k][0](c); e,_,_=run(c,s,0.,start=300); return k,metrics(e[300:])['sharpe']
CX=None
def init(): global CX; CX=cx()
if __name__=='__main__':
    if '--hand' in sys.argv or len(sys.argv)==1:
        C={'A':.001,'B':0.}; a=AC.new(); pl=lambda **k:dict(sig={'A':dict(long=0,short=0,xl=False,xs=False,dist=6.,atr=2.,why='t')|k},targets=k.pop('tg',False) if False else TG)
        TG=False; AC.step(a,1,{'A':(100,101,99,100)},pl(long=1),C); assert a['orders'][0]['qty']*6<=1000+1e-6 and not a['pos']
        AC.step(a,2,{'A':(103,104,102,103)},pl(),C); p=a['pos']['A']; assert abs(p['entry']-103)<1e-9 and abs(p['stop']-97)<1e-9                       # stop measured from the real fill
        e=AC.step(a,3,{'A':(90,91,89,90)},pl(),C); t=[x for x in e if x['type']=='trade'][0]; assert t['exit']==90 and abs(a['eq']-100000-t['pl'])<1e-6 and not a['pos']
        TG=True; a=AC.new(); AC.step(a,1,{'A':(100,101,99,100)},pl(long=1),C); AC.step(a,2,{'A':(100,107,99,106)},pl(),C); assert a['pos']['A']['stage']==1 and abs(a['pos']['A']['stop']-100)<1e-9
        e=AC.step(a,3,{'A':(106,119,105,118)},pl(),C); assert [x for x in e if x['type']=='trade'][0]['why_out']=='target 3' and abs(AC.equity(a)-a['cash'])<1e-9
        a=AC.new(); AC.step(a,1,{'A':(100,101,99,100)},pl(long=1),C); AC.step(a,2,{'A':(100,107,93,100)},pl(),C); assert not a['pos']                 # both touched: stop first
        a=AC.new(); AC.step(a,1,{'B':(50,50,50,50),'A':(10,10,10,10)},dict(w={'A':-.2,'B':.25},why={}),C); AC.step(a,2,{'B':(50,50,50,50),'A':(10,10,10,10)},dict(w={'A':.2,'B':0.},why={}),C); assert a['pos']['A']['q']<0; AC.step(a,3,{'B':(50,50,50,50),'A':(10,10,10,10)},None,C); assert a['pos']['A']['q']>0 and 'B' not in a['pos']
        b=copy.deepcopy(a); v=AC.equity(b); AC.rescale(b,'A',.5); assert abs(AC.equity(b)-v)<1e-6
        a=AC.new(); a['pos']['A']=dict(q=1000.,entry=100.,day=0,kind='weight',stage=0,q0=1000.,pl=0.,fee=0.,why=''); a['cash']=0.; a['last']={'A':100.}; a['eq']=100000.
        AC.step(a,1,{'A':(100,100,75,75)},dict(w={'A':1.},why={}),C); assert a['halted'] and a['orders'][0]['act']=='close'; AC.step(a,2,{'A':(75,75,75,75)},dict(w={'A':1.},why={}),C); assert not a['pos'] and not a['orders']; AC.step(a,3,{'A':(75,75,75,75)},dict(w={'A':1.},why={}),C); assert not a['orders']
        print('hand cases passed: fills, gaps, targets, stop-first, reversal, splits, drawdown halt')
    if '--peek' in sys.argv:
        with Pool(8,init) as p: R=p.map(peek,list(REG),chunksize=1)
        print('no-peeking:',len(R),'strategies, problems:',[x[2] for x in R if x[2]] or 'none','| slowest:',sorted((x[1],x[0]) for x in R)[-3:])
        if any(x[2] for x in R): sys.exit(1)
    if '--random' in sys.argv:
        ks=[k for k in REG if k not in('hold','invvol','voltarget')] if '--more' not in sys.argv else ['reversal','pca','faber','c2']
        with Pool(8) as p: R=p.map(rnd,[(s,k) for k in ks for s in range(12 if '--more' not in sys.argv else 80)],chunksize=2)
        S={k:np.array([v for q,v in R if q==k]) for k in ks}; Z={k:(v.mean()/(v.std()/len(v)**.5+1e-9)) for k,v in S.items()}; print('random prices, zero cost: mean Sharpe %.3f | extremes:'%np.mean([v.mean() for v in S.values()]),[(k,round(S[k].mean(),2),round(z,1)) for k,z in sorted(Z.items(),key=lambda x:x[1])[:3]+sorted(Z.items(),key=lambda x:x[1])[-3:]])
