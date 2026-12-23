"""Every algorithm. A strategy is built once on a price panel and then asked for its decision on day i, using only days <= i.
Two kinds: 'sig' (entries, exits, stops) and 'w' (target weights). Learning models retrain once a year on PAST data only."""
import os, sys, numpy as np, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'legacy'))
import engine2 as E2; from engine import sma, ema, rma, std, tr, rsi, lag, adx, macd, hh, ll
from engine import cross as cross_; from .data import KIND
warnings.filterwarnings('ignore')
WHY = {}
class Ctx:
    """panel + cached basics. P rows: day, open, high, low, close, volume; columns: markets"""
    def __init__(s, days, P, syms):
        s.days,s.P,s.syms=days,P,syms; s.T,s.M=P.shape[1:]; s.C=P[4]; s.ok=~np.isnan(s.C); s.F=np.array(s.C)
        for t in range(1,s.T): s.F[t]=np.where(s.ok[t],s.C[t],s.F[t-1])                       # last known close, only for measuring returns
        s.R=np.zeros_like(s.F); s.R[1:]=np.nan_to_num(s.F[1:]/s.F[:-1]-1); s.LR=np.nan_to_num(np.log1p(s.R)); s.cum=np.cumsum(s.LR,0); s.hist=np.cumsum(s.ok,0); s._vol={}
        s.year=np.array([int(np.datetime64(int(d),'D').astype('datetime64[Y]').astype(int))+1970 for d in days]); mo=np.array([int(np.datetime64(int(d),'D').astype('datetime64[M]').astype(int)) for d in days]); s.month=mo; s.ppy=365 if all(KIND[x]=='Crypto' for x in syms) else 252
    def ret(s,n): o=np.full_like(s.F,np.nan); o[n:]=np.expm1(s.cum[n:]-s.cum[:-n]); o[s.hist<=n]=np.nan; return o
    def vol(s,n):
        if n not in s._vol:
            a=np.cumsum(np.r_[np.zeros((1,s.M)),s.R],0); b=np.cumsum(np.r_[np.zeros((1,s.M)),s.R**2],0); o=np.full_like(s.F,np.nan); m=(a[n:]-a[:-n])/n; o[n-1:]=np.sqrt(np.maximum((b[n:]-b[:-n])/n-m*m,1e-12)*s.ppy); o[s.hist<=n]=np.nan; s._vol[n]=o
        return s._vol[n]
    def each(s,f):
        """run an indicator on each market's own bars, then put it back on the calendar"""
        o=np.full_like(s.F,np.nan)
        for j in range(s.M):
            k=s.ok[:,j]
            if k.sum()>260: o[k,j]=f(s.P[:,k,j])
        return s.ff(o)
    def ff(s,o):
        o=o.copy()
        for t in range(1,s.T): o[t]=np.where(np.isnan(o[t]),o[t-1],o[t])
        return o
def monthly(c, W, every=1):
    """hold the weights decided on each month's last KNOWN trading day. The decision uses the first day of a new month, so no calendar peeking."""
    ch=np.r_[False,(np.diff(c.month)!=0)&(c.month[1:]%every==0)]; o=np.zeros_like(W); cur=np.zeros(c.M)
    for t in range(c.T):
        if ch[t]: cur=np.nan_to_num(W[t])
        o[t]=cur
    return o
def norm(W, gross=1.): g=np.nansum(np.abs(W),1,keepdims=True); return np.nan_to_num(W/np.maximum(g/gross,1.))
class Weights:
    kind='w'; cap=True
    def __init__(s,c,W,why,cap=True): s.c,s.W,s.why,s.cap=c,np.nan_to_num(W),why,cap
    def plan(s,i): return dict(w={m:float(s.W[i,j]) for j,m in enumerate(s.c.syms) if s.c.hist[i,j]>0},why={m:s.why for m in s.c.syms},cap=s.cap)
class Signals:
    """the tested single-market strategies from Lab 1.0 and 2.0"""
    kind='sig'
    def __init__(s,c,name,targets,side='long'):
        s.c,s.name,s.targets=c,name,targets; n=(c.T,c.M); s.L,s.S,s.XL,s.XS=(np.zeros(n,int) for _ in range(4)); s.D=np.full(n,np.nan); s.A=np.full(n,np.nan); b=c.syms.index('SPY') if 'SPY' in c.syms else 0
        for j,m in enumerate(c.syms):
            k=c.ok[:,j]
            if k.sum()<260: continue
            a=c.P[:,k,j].T.copy(); a[:,0]=a[:,0]*86400+(0 if KIND[m]=='Crypto' else 54000); kb=c.ok[:,b]; bn=c.P[:,kb,b].T.copy(); bn[:,0]=bn[:,0]*86400+(0 if KIND[m]=='Crypto' else 54000); knd=KIND[m]
            g=E2.signals(name,a,knd,'1D',None if j==b else bn)
            if g is None: continue
            L,S,X,_=g; kd=list(X); A=rma(tr(a[:,2],a[:,3],a[:,4]),14); ix=np.flatnonzero(k); w=np.arange(len(a))>=210; s.L[ix,j]=L*w; s.S[ix,j]=S*w*(side!='long')
            s.XL[ix,j]=np.any([np.asarray(X[q][0]) for q in kd],0) if len(kd)==1 else np.asarray(X[1][0])|np.asarray(X[2][0]); s.XS[ix,j]=np.any([np.asarray(X[q][1]) for q in kd],0) if len(kd)==1 else np.asarray(X[1][1])|np.asarray(X[2][1]); s.A[ix,j]=A
            if targets: s.D[ix,j]=dist2(a,A)
            else: s.D[ix,j]=3*A
    def plan(s,i):
        c=s.c; r={}
        for j in np.flatnonzero(c.ok[i]):
            if s.A[i,j]>0: r[c.syms[j]]=dict(long=int(s.L[i,j]),short=int(s.S[i,j]),xl=bool(s.XL[i,j]),xs=bool(s.XS[i,j]),dist=float(s.D[i,j]),atr=float(s.A[i,j]),why=s.name)
        return dict(sig=r,targets=s.targets)
def dist2(a,A):
    """Lab 2.0 stop: beyond the last swing low if that is 1 to 3 ATR away, otherwise 2 ATR"""
    p=E2.pivots(a[:,3],top=False); q=E2.ffill(p,lag(a[:,3],5)); x=a[:,4]-q+.25*A; return np.where((x>=A)&(x<=3*A),x,2*A)
# ---------- portfolio strategies ----------
def hold(c): return Weights(c,norm(c.ok|(c.hist>0))/1.,'equal-weight holding',cap=False)
def invvol(c,n=60): v=c.vol(n); return Weights(c,monthly(c,norm(1/v)),f'holding, sized by {n}-day risk')
def voltarget(c,n=20,target=.10):
    b=norm((c.hist>60)*1.); r=(np.vstack([np.zeros(c.M),b[:-1]])*c.R).sum(1); v=np.full(c.T,np.nan); q=np.cumsum(np.r_[0,r*r]); v[n-1:]=np.sqrt((q[n:]-q[:-n])/n*c.ppy); return Weights(c,b*np.minimum(1,target/np.maximum(v,1e-6))[:,None],'holding, cut when markets are wild')
def faber(c,n=200): m=c.each(lambda x:sma(x[4],n)); return Weights(c,monthly(c,norm((c.F>m)/np.maximum((c.hist>n).sum(1,keepdims=True),1))),f'above its {n}-day average')
def tsmom(c,look=(252,),vn=60,short=False,target=.10):
    s=np.nanmean([np.sign(c.ret(n)) for n in look],0); s=s if short else np.maximum(s,0); n=np.maximum((~np.isnan(s)).sum(1,keepdims=True),1); return Weights(c,monthly(c,norm(s*target*2.5/c.vol(vn)/n)),'its own past return is positive')
def xsmom(c,look=126,top=5,skip=21,absf=True):
    r=np.full_like(c.F,np.nan); r[look:]=np.expm1(c.cum[look-skip:c.T-skip]-c.cum[:-look]) if skip else np.expm1(c.cum[look:]-c.cum[:-look]); r[c.hist<=look]=np.nan; k=min(top,max(1,c.M//2)); rk=np.argsort(np.argsort(-np.nan_to_num(r,nan=-9),1),1); W=((rk<k)&~np.isnan(r)&((r>0)|(not absf)))/k; return Weights(c,monthly(c,W),f'top {k} by {look}-day return')
def kama(c,n=20,fast=2,slow=30):
    def f(x):
        p=x[4]; ch=abs(p-lag(p,n)); v=np.convolve(np.r_[0,abs(np.diff(p))],np.ones(n))[:len(p)]; e=np.nan_to_num(ch/np.maximum(v,1e-12)); a=(e*(2/(fast+1)-2/(slow+1))+2/(slow+1))**2; o=np.full(len(p),np.nan); k=p[n]
        for i in range(n,len(p)): k+=a[i]*(p[i]-k); o[i]=k
        return np.where((o>lag(o,10))&(p>o),1.,0.)
    return Weights(c,_daily(c,c.each(f)),'adaptive average is rising')
def _daily(c,s,target=.10,vn=60): n=np.maximum((c.hist>252).sum(1,keepdims=True),1); return norm(np.nan_to_num(s)*(c.hist>252)*np.minimum(target*2.5/c.vol(vn),2)/n)
def breakout(c,n=100,m=50):
    def f(x):
        u,d=(x[4]>lag(hh(x[2],n))),(x[4]<lag(ll(x[3],m))); o=np.zeros(len(u)); q=0
        for i in range(len(u)): q=1 if u[i] else 0 if d[i] else q; o[i]=q
        return o
    return Weights(c,_daily(c,c.each(f)),f'broke its {n}-day high')
def quiet_break(c,n=20,m=10,th=.9):
    """from Lab 2.0's best clue: only take breakouts that start in shrinking volatility"""
    def f(x):
        A=tr(x[2],x[3],x[4]); r=lag(rma(A,14)/rma(A,50)); u,d=(x[4]>lag(hh(x[2],n)))&(r<th),(x[4]<lag(ll(x[3],m))); o=np.zeros(len(u)); q=0
        for i in range(len(u)): q=1 if u[i] else 0 if d[i] else q; o[i]=q
        return o
    return Weights(c,_daily(c,c.each(f),.2),'breakout from a quiet market')
def reversal(c,n=5,top=3):
    z=-c.ret(n)/c.vol(60); m=c.each(lambda x:(x[4]>sma(x[4],200))*1.); z=np.where((m>0)&(z>0),z,np.nan); k=min(top,max(1,c.M//3)); rk=np.argsort(np.argsort(-np.nan_to_num(z,nan=-99),1),1); W=((rk<k)&~np.isnan(z))/k*.6; W=W*(c.hist>252); o=np.zeros_like(W)
    for t in range(c.T): o[t]=W[t] if t%n==0 else o[t-1]
    return Weights(c,o,f'{n}-day dip inside an uptrend')
def regime(c,n=200,vn=20):
    """stocks and credit when the broad market is calm and rising, otherwise bonds, gold and the dollar if they are rising"""
    if 'SPY' not in c.syms: return faber(c,n)
    j=c.syms.index('SPY'); m=c.each(lambda x:sma(x[4],n)); v=c.vol(vn)[:,j]; md=np.array([np.nanmedian(v[max(0,t-756):t+1]) for t in range(c.T)]); on=(c.F[:,j]>m[:,j])&(v<1.5*md); safe=np.array([s in('TLT','IEF','GLD','UUP') for s in c.syms]); up=(c.F>m)&(c.hist>n); a,b=(up&~safe)*1.,(up&safe)*1.
    f=lambda W:W/np.maximum(W.sum(1,keepdims=True),1); return Weights(c,monthly(c,np.where(on[:,None],f(a),f(b)*.8)),'market regime switch')
def pairs(c,n=252,k=5,zin=2.,zout=.5,hold=63):
    """distance method: every 6 months pick the k closest pairs of the past year, then trade gaps of 2 sigma"""
    W=np.zeros((c.T,c.M)); st={}; prs=[]
    for t in range(c.T):
        if t>=n and t%126==0:
            L=c.cum[t-n:t+1]-c.cum[t-n]; g=np.flatnonzero(c.hist[t]>n+5); D=[(np.mean((L[:,a]-L[:,b])**2),a,b) for i,a in enumerate(g) for b in g[i+1:]]; D.sort(); prs=[(a,b) for _,a,b in D[:k]]; st={p:v for p,v in st.items() if p in prs}
        for p in prs:
            a,b=p; x=c.cum[max(0,t-n):t+1,a]-c.cum[max(0,t-n):t+1,b]; z=(x[-1]-x.mean())/max(x.std(),1e-9); q=st.get(p)
            if q and (abs(z)<zout or t-q[1]>=hold or q[0]*z>0): del st[p]
            elif not q and zin<=abs(z)<4: st[p]=(-np.sign(z),t)
        for (a,b),(g,_) in st.items(): W[t,a]+=g*.5/k; W[t,b]-=g*.5/k
    return Weights(c,W,'pair gap should close')
def pca(c,n=252,k=3,m=60,zin=1.5,zout=.5):
    """statistical arbitrage on what is left after removing the main shared market moves"""
    W=np.zeros((c.T,c.M)); s=np.zeros(c.M); B=None
    for t in range(n,c.T):
        g=c.hist[t]>n
        if g.sum()<6: continue
        if t%21==0 or B is None:
            X=c.R[t-n+1:t+1]; sd=X.std(0)+1e-9; Z=(X/sd)*g; _,_,V=np.linalg.svd(Z-Z.mean(0),full_matrices=False); V=V[:k]; B=(V.T@V)
        Y=c.R[t-m+1:t+1]/sd*g; e=Y-Y@B; x=np.cumsum(e,0); z=(x[-1]-x.mean(0))/(x.std(0)+1e-9); s=np.where(s==0,np.where(abs(z)>zin,-np.sign(z),0),np.where((abs(z)<zout)|(s*z>0),0,s))*g; W[t]=s/sd; W[t]-=(W[t]@B if False else 0); W[t]*=.8/max(abs(W[t]).sum(),1e-9) if (s!=0).sum()>=4 else .1*(s!=0).sum()/max(abs(W[t]).sum(),1e-9)
    return Weights(c,W,'moved too far from its peers')
def features(c):
    v=c.vol(60); f=[c.ret(n)/(v*np.sqrt(n/c.ppy)) for n in(5,21,63,126,252)]+[c.vol(20)/v-1,v,c.each(lambda x:x[4]/sma(x[4],200)-1)/v,c.each(lambda x:rsi(x[4]))/50-1]; mk=np.nanmean(f[2],1,keepdims=True)+0*v; return np.stack(f+[mk],-1)
def ml(c,h=21,lam=10.,thr=.52,model='logit'):
    """classification: chance the next month is positive. Refit each January on finished months only, with a gap so labels never overlap the test year."""
    X=features(c); Y=np.full_like(c.F,np.nan); Y[:-h]=np.sign(c.cum[h:]-c.cum[:-h])>0; pr=np.full_like(c.F,np.nan); good=~np.isnan(X).any(-1); th=None
    for y in range(c.year[0]+4,c.year[-1]+1):
        te=np.flatnonzero(c.year==y); 
        if not len(te): continue
        end=te[0]-h-1
        if end<500: continue
        ts=np.arange(260,end,5); g=good[ts]; A=X[ts][g]; b=np.nan_to_num(Y[ts][g]); 
        if len(b)<400: continue
        mu,sd=A.mean(0),A.std(0)+1e-9; clip=lambda Q:np.clip((Q-mu)/sd,-4,4)
        def ext(Z): return np.c_[np.ones(len(Z)),Z] if model=='logit' else np.c_[np.ones(len(Z)),Z,np.maximum(0,Z@RP-RB)]
        if model!='logit': rg=np.random.default_rng(7); RP=rg.normal(0,.5,(A.shape[1],40)); RB=rg.normal(0,1,40)
        Z=ext(clip(A)); w=np.zeros(Z.shape[1]); I=np.eye(len(w))*lam*(1 if model=='logit' else 10); I[0,0]=1e-6
        for _ in range(8): p=1/(1+np.exp(-np.clip(Z@w,-30,30))); H=(Z*(p*(1-p))[:,None]).T@Z+I; w-=np.linalg.solve(H,Z.T@(p-b)+I@w)
        q=good[te]; o=np.full(q.shape,np.nan); o[q]=1/(1+np.exp(-np.clip(ext(clip(X[te][q]))@w,-30,30))); pr[te]=o
    s=np.maximum(0,pr-thr)/.1; r=Weights(c,monthly(c,_daily(c,np.minimum(s,1.5),.15)),'model leans positive'); r.prob=pr; r.label=Y; return r
def ensemble(c,parts=('tsmom','xsmom','kama','breakout','regime')): W=np.mean([REG[p][0](c).W for p in parts],0); return Weights(c,W,'average of five trend models')
def quick(c,W,cost=.0003):
    """fast approximate returns, used only to train and tune on past data"""
    o=np.vstack([np.zeros((2,c.M)),W[:-2]]); n=np.vstack([np.zeros((1,c.M)),W[:-1]]); return (o*c.R).sum(1)-abs(np.diff(n,axis=0,prepend=np.zeros((1,c.M)))).sum(1)*cost
def bayes(c,trials=14,seed=5):
    """Bayesian optimization (Gaussian process, expected improvement) of trend lookback and risk window. Re-tuned every 3 years on the past only."""
    G=[(a,b) for a in(21,42,63,84,105,126,168,210,252,294) for b in(20,40,60,90,120)]; XG=np.array([(np.log(a),np.log(b)) for a,b in G]); XG=(XG-XG.mean(0))/XG.std(0); cache={}; W=np.zeros((c.T,c.M)); rg=np.random.default_rng(seed); chosen=[]
    def wt(i):
        if i not in cache: w=tsmom(c,(G[i][0],),G[i][1]).W; cache[i]=(w,quick(c,w))
        return cache[i]
    ys=[y for y in range(c.year[0]+5,c.year[-1]+1)]
    cur=None
    for n_,y in enumerate(ys):
        te=np.flatnonzero(c.year==y)
        if n_%3==0 or cur is None:
            e=te[0]; a=max(0,e-252*8); f=lambda i:(lambda r:r.mean()/(r.std()+1e-9)*252**.5)(wt(i)[1][a:e]); seen=list(rg.choice(len(G),4,replace=False)); v=[f(i) for i in seen]; K=lambda A,B:np.exp(-.5*((A[:,None]-B[None])**2).sum(-1))
            for _ in range(trials-4):
                A=XG[seen]; m=np.mean(v); s=np.std(v)+1e-6; Q=np.linalg.inv(K(A,A)+.1*np.eye(len(A))); k=K(XG,A); mu=k@Q@((np.array(v)-m)/s); sg=np.sqrt(np.maximum(1-np.einsum('ij,jk,ik->i',k,Q,k),1e-9)); z=(mu-max((np.array(v)-m)/s))/sg; ei=sg*(z*.5*(1+np.vectorize(__import__('math').erf)(z/2**.5))+np.exp(-z*z/2)/2.5066); ei[seen]=-1; i=int(ei.argmax()); seen.append(i); v.append(f(i))
            cur=seen[int(np.argmax(v))]; chosen.append((y,*G[cur],round(max(v),2)))
        W[te]=wt(cur)[0][te]
    r=Weights(c,W,'trend, settings tuned on the past'); r.chosen=chosen; return r
def qlearn(c,seed=3):
    """EXPERIMENTAL reinforcement learning: a small Q-table over trend, momentum and volatility, retrained yearly on past data"""
    a,b,v=np.nan_to_num(c.ret(252)),np.nan_to_num(c.ret(21)),np.nan_to_num(c.vol(20)/c.vol(252),nan=1.); S=(a>0)*1+(b>0)*2+np.digitize(v,(.8,1.2))*4; ok=c.hist>260; W=np.zeros((c.T,c.M)); rg=np.random.default_rng(seed); sc=np.nan_to_num(.10/np.sqrt(252)/np.maximum(c.vol(60)/252**.5,1e-4))
    for y in range(c.year[0]+5,c.year[-1]+1):
        te=np.flatnonzero(c.year==y); end=te[0]-2; Q=np.zeros((12,2,2)); g=ok[260:end]
        T,J=np.nonzero(g); T=T+260; r=c.R[T+1,J]*sc[T,J]*100                       # reward for tomorrow, risk-scaled
        for ep in range(3):
            o=rg.permutation(len(T))[:60000]; al=.02/(1+ep)
            for blk in np.array_split(o,60):
                s0,s1=S[T[blk],J[blk]],S[T[blk]+1,J[blk]]
                for p in(0,1):
                    for act in(0,1): tgt=act*r[blk]-abs(act-p)*.06+.9*Q[s1,act].max(1); d=np.bincount(s0,tgt-Q[s0,p,act],12)/np.maximum(np.bincount(s0,minlength=12),1); Q[:,p,act]+=min(1,al*20)*d
        pos=np.zeros(c.M,int)
        for t in te: pos=np.where(ok[t],Q[S[t],pos].argmax(1),0); W[t]=pos
    return Weights(c,_daily(c,W),'learned policy says hold')
def sig(name,targets=False): return lambda c:Signals(c,name,targets)
# id: (builder, plain name, family, idea, works when, fails when, source)
P_='Lab 1.0/2.0 rule'
REG={
 'c2':(sig('C2 Donchian + volume',True),'Breakout + volume, 3 targets','Breakout','Buys 20-day highs on heavy volume, sells a third at each target','Quiet markets that start to run','Choppy markets full of false breaks',P_),
 'c1':(sig('C1 Donchian breakout'),'20-day breakout','Breakout','Buys 20-day highs, leaves at 10-day lows','Long trends','Choppy markets',P_),
 'g1':(sig('G1 Supertrend'),'Supertrend','Trend','Follows a volatility band flip','Long trends','Sideways markets',P_),
 'g3':(sig('G3 Keltner breakout'),'Keltner breakout','Volatility breakout','Buys closes 2 ATR above average','Strong moves','Exhausted moves',P_),
 'g5':(sig('G5 Moving-average pullback'),'Pullback in uptrend','Trend','Buys dips to the 20-day average in an uptrend','Steady uptrends','Trend ends',P_),
 'c3':(sig('C3 Volatility squeeze'),'Volatility squeeze','Volatility breakout','Trades the break after a quiet spell','After low volatility','False breaks',P_),
 'i1':(sig('I1 Multi-timeframe trend'),'Multi-timeframe trend','Multi-timeframe','Needs week and month to agree','Aligned trends','Late at turning points',P_),
 'g7':(sig('G7 Volume surge'),'Volume surge','Volume and liquidity','Buys strong days on double volume','Real news trends','One-day spikes',P_),
 'b1':(sig('B1 RSI reversal'),'RSI reversal','Mean reversion','Buys oversold RSI, sells at 50','Calm ranges','Crashes',P_),
 'b3':(sig('B3 Z-score + trend filter'),'Dip in long uptrend','Mean reversion','Buys 2-sigma dips above the 200-day average','Bull markets','Start of bear markets',P_),
 'hold':(hold,'Equal-weight holding','Benchmark','Owns everything','Rising markets','Bear markets','Benchmark'),
 'invvol':(invvol,'Risk-balanced holding','Benchmark','Owns more of the calm markets','Most of the time','Bond crashes','Benchmark'),
 'voltarget':(voltarget,'Volatility-managed holding','Volatility','Holds less when markets are wild','Slow bear markets','Fast V-shaped recoveries','Moreira and Muir 2017; doubted by Cederburg et al. 2020'),
 'faber':(faber,'200-day average timing','Trend','Owns markets above their 200-day average','Long bear markets','Whipsaw years','Faber 2007'),
 'tsmom':(tsmom,'12-month trend','Momentum','Owns markets that rose over 12 months, sized by risk','Long trends','Sharp reversals','Moskowitz, Ooi and Pedersen 2012'),
 'tsmom3':(lambda c:tsmom(c,(21,63,252)),'Trend, 1+3+12 months','Momentum','Averages three trend speeds','Most trends','Choppy markets','Hurst, Ooi and Pedersen 2017'),
 'tsmom_ls':(lambda c:tsmom(c,(21,63,252),short=True),'Trend, long and short','Momentum','Also bets against falling markets','Long bear markets','Bull markets','Hurst, Ooi and Pedersen 2017'),
 'xsmom':(xsmom,'Strongest markets','Momentum','Owns the 5 strongest markets','Clear leaders','Leadership changes','Jegadeesh and Titman 1993'),
 'kama':(kama,'Adaptive average','Adaptive average','Average speeds up in clean trends','Clean trends','Choppy markets','Kaufman 1995'),
 'breakout':(breakout,'100-day breakout','Breakout','Slow breakout, sized by risk','Long trends','False breaks','Turtle-style rules, 1980s'),
 'quiet':(quiet_break,'Breakout from quiet','Volatility breakout','Only breakouts after volatility shrinks','Calm markets waking up','Few signals','Hypothesis from Lab 2.0'),
 'reversal':(reversal,'5-day dip buying','Mean reversion','Buys the weekly losers that are in uptrends','Bull-market dips','Real breakdowns','Lehmann 1990'),
 'regime':(regime,'Regime switch','Market regime','Risky assets when calm and rising, safe ones otherwise','Slow bear markets','Fast crashes','Regime rule'),
 'pairs':(pairs,'Pairs trading','Pairs trading','Bets that two similar markets close their gap','Stable relationships','When a gap is permanent','Gatev, Goetzmann and Rouwenhorst 2006; decline in Do and Faff 2010'),
 'pca':(pca,'Statistical arbitrage','Statistical arbitrage','Fades moves the wider market does not explain','Calm, crowded markets','Trending sectors','Avellaneda and Lee 2010'),
 'ml_logit':(ml,'Machine learning, simple','Machine learning','Logistic model on 10 price features','Stable patterns','New conditions','Method after Gu, Kelly and Xiu 2020'),
 'ml_nn':(lambda c:ml(c,model='nn'),'Machine learning, nonlinear','Machine learning','Same data with a small nonlinear layer','Stable patterns','Overfits easily','Method after Gu, Kelly and Xiu 2020'),
 'ensemble':(ensemble,'Ensemble of five','Ensemble','Averages five trend models','When models disagree about timing','When trends fail everywhere','Forecast averaging'),
 'bayes':(bayes,'Auto-tuned trend','Bayesian optimization','Tunes the trend speed on the past','If good settings persist','If they do not persist','Snoek, Larochelle and Adams 2012'),
 'rl':(qlearn,'Reinforcement learning','Reinforcement learning','EXPERIMENTAL: learns when to hold','Unknown','Overfits easily','Q-learning; overfitting risk in Gort et al. 2022'),
}
BENCH=('hold','invvol'); CHAMPION0='c2'
