"""Champion vs challenger. Everything a challenger must survive before it may even START a forward paper trial."""
import json, math, os, sys, itertools, numpy as np; from multiprocessing import Pool
from . import data as D; from .strategies import *; from .backtest import run, metrics
START={'etf':'2004-01-01','crypto':'2016-01-01','stocks':'2004-01-01'}; EVAL={'etf':'2009-01-01','crypto':'2019-01-01','stocks':'2009-01-01'}
# nearby settings used only to see whether a result survives small changes
NEAR={'c1':[lambda c:breakout(c,20,10),lambda c:breakout(c,30,15)],'faber':[lambda c:faber(c,150),lambda c:faber(c,250)],'tsmom':[lambda c:tsmom(c,(189,)),lambda c:tsmom(c,(315,)),lambda c:tsmom(c,(252,),90)],'tsmom3':[lambda c:tsmom(c,(42,126,252)),lambda c:tsmom(c,(21,63,189))],'tsmom_ls':[lambda c:tsmom(c,(42,126,252),short=True),lambda c:tsmom(c,(21,63,189),short=True)],
 'xsmom':[lambda c:xsmom(c,84),lambda c:xsmom(c,189),lambda c:xsmom(c,126,4),lambda c:xsmom(c,126,7)],'kama':[lambda c:kama(c,10),lambda c:kama(c,30)],'breakout':[lambda c:breakout(c,75,40),lambda c:breakout(c,150,75)],'quiet':[lambda c:quiet_break(c,20,10,.85),lambda c:quiet_break(c,30,15,.9),lambda c:quiet_break(c,20,10,.95)],
 'reversal':[lambda c:reversal(c,4),lambda c:reversal(c,8),lambda c:reversal(c,5,5)],'regime':[lambda c:regime(c,150),lambda c:regime(c,250)],'pairs':[lambda c:pairs(c,zin=1.75),lambda c:pairs(c,zin=2.5),lambda c:pairs(c,k=8)],'pca':[lambda c:pca(c,k=2),lambda c:pca(c,k=5),lambda c:pca(c,zin=2.)],
 'ml_logit':[lambda c:ml(c,h=42),lambda c:ml(c,lam=50.),lambda c:ml(c,thr=.54)],'ml_nn':[lambda c:ml(c,h=42,model='nn'),lambda c:ml(c,thr=.54,model='nn')],'voltarget':[lambda c:voltarget(c,40),lambda c:voltarget(c,20,.12)],'invvol':[lambda c:invvol(c,90)],'bayes':[lambda c:bayes(c,seed=11),lambda c:bayes(c,seed=23)],'rl':[lambda c:qlearn(c,seed=8),lambda c:qlearn(c,seed=21)]}
def context(book,offline=True,DD=None):
    d=DD or D.fetch(D.BOOKS[book],offline)[0]; days,P=D.panel(d,D.BOOKS[book],D.day(START[book])); return Ctx(days,P,D.BOOKS[book])
_C={}
def ctx(b):
    if b not in _C: _C[b]=context(b)
    return _C[b]
def job(a):
    book,k,var=a; c=ctx(book); lag0=D.WAIT[book]; s0=int(np.searchsorted(c.days,D.day(EVAL[book]))); 
    try: s=(REG[k][0] if var<0 or var>=100 else NEAR[k][var])(c)
    except Exception as e: return a,None,None,str(e)
    if var>=100: m=(0.,2.,1.)[var-100]; e,_,_=run(c,s,m,s0,delay=lag0+(var==102)); return a,e[s0:],None,None
    e,ev,A=run(c,s,1.,s0,delay=lag0); return a,e[s0:],ev if var<0 else None,(getattr(s,'chosen',None))
def nd(x): return .5*(1+math.erf(x/2**.5))
def inv(p):
    a,b=-8.,8.
    for _ in range(60): m=(a+b)/2; a,b=(m,b) if nd(m)<p else (a,m)
    return a
def dsr(r,N,vs):
    """Deflated Sharpe ratio (Bailey and Lopez de Prado 2014): chance the true Sharpe beats what the best of N lucky tries would show"""
    s=r.mean()/r.std(); T=len(r); z=(r-r.mean())/r.std(); g3,g4=(z**3).mean(),(z**4).mean(); g=.5772; s0=vs**.5*((1-g)*inv(1-1/N)+g*inv(1-1/(N*math.e))); return nd((s-s0)*(T-1)**.5/max(1-g3*s+(g4-1)/4*s*s,1e-6)**.5)
def pbo(X,S=12):
    """Probability of backtest overfitting: how often the best strategy in half the data lands in the bottom half of the rest"""
    B=np.array_split(np.arange(len(X)),S); mu=np.array([X[b].sum(0) for b in B]); sq=np.array([(X[b]**2).sum(0) for b in B]); n=np.array([len(b) for b in B]); L=[]
    for c in itertools.combinations(range(S),S//2):
        o=[i for i in range(S) if i not in c]; f=lambda q:(lambda m,v:m/np.sqrt(np.maximum(v-m*m,1e-16)))(mu[list(q)].sum(0)/n[list(q)].sum(),sq[list(q)].sum(0)/n[list(q)].sum()); a,b=f(c),f(o); w=(b<b[a.argmax()]).sum()/(len(b)-1); L.append(w)
    return float(np.mean(np.array(L)<.5))
def boot(r,b,n=2000,L=21,seed=1):
    """paired block bootstrap: chance that r is NOT really better than b in Sharpe"""
    g=np.random.default_rng(seed); T=len(r); sh=lambda x:x.mean(1)/x.std(1); i=((g.integers(0,T,(n,T//L+1))[:,:,None]+np.arange(L))%T).reshape(n,-1)[:,:T]; d=sh(r[i])-sh(b[i]); return float((d<=0).mean()),np.percentile(d,[2.5,97.5])*252**.5
def monte(r,n=1000,L=21,seed=2):
    g=np.random.default_rng(seed); T=len(r); i=((g.integers(0,T,(n,T//L+1))[:,:,None]+np.arange(L))%T).reshape(n,-1)[:,:T]; E=np.cumprod(1+r[i],1); dd=(1-E/np.maximum.accumulate(E,1)).max(1); y=T/252; return dict(cagr=[float(x) for x in np.percentile(E[:,-1]**(1/y)-1,[5,50,95])],dd=[float(x) for x in np.percentile(dd,[50,95,99])],lose=float((E[:,-1]<1).mean()))
def regs(c,s0):
    j=c.syms.index('SPY') if 'SPY' in c.syms else 0; p=c.F[:,j]; m=np.r_[np.full(199,np.nan),np.convolve(p,np.ones(200)/200,'valid')]; up=np.r_[np.full(20,np.nan),m[20:]/m[:-20]-1]; v=c.vol(20)[:,j]; md=np.array([np.nanmedian(v[max(0,t-756):t+1]) for t in range(c.T)]); q=np.roll(np.array([(p>m)&(up>0),(p<m)&(up<0),~(((p>m)&(up>0))|((p<m)&(up<0))),v>md,v<=md]),1,1); return dict(zip(('Bull','Bear','Sideways','High volatility','Low volatility'),q[:,s0:]))
GATE=dict(p=.05,dsr=.95,windows=.6,dd=.25,trades=100,near=.7)
def study(book,trials_before=0):
    ks=list(REG); J=[(book,k,-1) for k in ks]+[(book,k,v) for k in ks for v in(100,101,102)]+[(book,k,i) for k in ks if k in NEAR for i in range(len(NEAR[k]))]
    with Pool(int(os.environ.get('LAB_WORKERS',min(8,os.cpu_count() or 2)))) as p: R=p.map(job,J,chunksize=1)
    c=ctx(book); s0=int(np.searchsorted(c.days,D.day(EVAL[book]))); ppy=c.ppy; E={a[1:]:e for a,e,_,_ in R if e is not None}; EV={a[1]:ev for a,e,ev,_ in R if a[2]==-1}; X={a[1]:x for a,_,_,x in R if a[2]==-1}; rr={k:e[1:]/e[:-1]-1 for k,e in E.items()}
    sh=lambda r:float(r.mean()/r.std()*ppy**.5) if r.std()>1e-9 else 0.; var=np.var([r.mean()/r.std() for (k,v),r in rr.items() if v<100 and r.std()>1e-9]); N=len([1 for k in rr if k[1]<100])+trials_before; ch=rr[(CHAMPION0,-1)]; G=regs(c,s0); out={}
    M=np.array([rr[(k,-1)] for k in ks if k not in BENCH]).T; bench=rr[('hold',-1)]; iv=rr[('invvol',-1)]
    for k in ks:
        r=rr[(k,-1)]; e=E[(k,-1)]; m=metrics(e,EV[k],ppy); w=3*ppy; st=range(0,len(r)-w,ppy//4); win=np.mean([sh(r[i:i+w])>sh(ch[i:i+w]) for i in st]); nb=[sh(rr[(k,i)]) for i in range(9) if (k,i) in rr]; p,ci=boot(r,ch) if k!=CHAMPION0 else (None,None); A=np.c_[np.ones(len(r)),bench,iv]; b=np.linalg.lstsq(A,r,rcond=None)[0]; u=r-A@b; al=b[0]*ppy; se=np.sqrt(np.linalg.inv(A.T@A)[0,0]*u.var())*ppy
        m.update(id=k,name=REG[k][1],family=REG[k][2],sharpe0=sh(rr[(k,100)]),sharpe2=sh(rr[(k,101)]),delay=sh(rr[(k,102)]),p=p,ci=None if ci is None else [float(x) for x in ci],dsr=dsr(r,N,var),windows=float(win),near=nb,alpha=float(al),alpha_t=None if k in BENCH else float(al/se),mc=monte(r),regimes={n:float(r[q[1:]].mean()*ppy) for n,q in G.items()},half=[sh(r[:len(r)//2]),sh(r[len(r)//2:])],stability=float(np.mean([sh(r[i:i+w])>0 for i in st])),chosen=X[k])
        s=m['sharpe']; g={'Better than simply holding':s>sh(bench),'Better after normal costs':s>sh(ch),'Better after double costs':m['sharpe2']>sh(rr[(CHAMPION0,101)]),'Unlikely to be luck (p under 0.05)':p is not None and p<GATE['p'],'Survives the many-tries penalty':m['dsr']>GATE['dsr'],'Better in 60% of 3-year windows':win>=GATE['windows'],'Worst drop under 25%':m['maxdd']<GATE['dd'],'At least 100 trades':m.get('trades',0)>=GATE['trades'],'Nearby settings also work':not nb or np.median(nb)>=GATE['near']*s,'Survives a one-day delay':m['delay']>=.6*s}
        m['gate']={a:bool(b) for a,b in g.items()}; m['status']='benchmark' if k in BENCH else 'champion' if k==CHAMPION0 else 'candidate' if all(g.values()) else 'rejected'; m['curve']=[round(float(x),1) for x in e[::max(1,len(e)//260)]]; m['curve_full']=[float(x) for x in e]; out[k]=m
    return dict(ppy=ppy,book=book,eval_from=D.date(c.days[s0]),to=D.date(c.days[-1]),trials=N,pbo=pbo(M),dates=[D.date(x) for x in c.days[s0:][::max(1,(len(c.days)-s0)//260)]],results=out)
if __name__=='__main__':
    for b in sys.argv[1:] or ('etf','crypto','stocks'):
        S=study(b); [m.pop('curve_full') for m in S['results'].values()]; json.dump(S,open(os.path.join(D.ROOT,'state',f'study_{b}.json'),'w')); print(f"\n{b} {S['eval_from']} to {S['to']} | tries {S['trials']} | overfitting probability {S['pbo']:.2f}"); print('%-28s %6s %6s %6s %5s %5s %6s %6s %6s %5s %5s %6s %7s %s'%('','Sharpe','cagr','maxDD','trds','win','2xcost','delay','near','p','DSR','wins','alpha_t','status / failed'))
        for m in sorted(S['results'].values(),key=lambda m:-m['sharpe']): print('%-28s %6.2f %5.1f%% %5.1f%% %5d %4.0f%% %6.2f %6.2f %6.2f %5s %5.2f %5.0f%% %7.1f %s %d'%(m['name'],m['sharpe'],100*m['cagr'],100*m['maxdd'],m['trades'],100*(m['win'] or 0),m['sharpe2'],m['delay'],np.median(m['near']) if m['near'] else np.nan,'-' if m['p'] is None else '%.3f'%m['p'],m['dsr'],100*m['windows'],m['alpha_t'] or 0,m['status'],sum(not x for x in m['gate'].values())))
