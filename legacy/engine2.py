"""Engine for Quant Research Lab 2.0. Changes from engine.py: stops and targets are measured from the REAL FILL,
any timeframe, 26 strategies, a scored trade analyst, and partial targets with break-even and trailing stops.
Signals use finished bars and fill at the next open. If a bar touches both stop and target, the STOP is assumed first."""
import os, numpy as np, datetime as dt
from zoneinfo import ZoneInfo
from engine import sma, std, ema, rma, hh, ll, lag, rsi, tr, macd, adx, cross, win, signals as sig1, G as G1
from get_data2 import MARKETS
H = os.path.dirname(os.path.abspath(__file__))
COST = {'ETF':.0002,'Stock':.0003,'Crypto':.001,'Forex':.00007,'Futures':.0001}          # ASSUMED, per side: fee + half spread + slippage
TFS = {'5m':('5m',300),'15m':('15m',900),'30m':('15m',1800),'1H':('1H',3600),'2H':('1H',7200),'4H':('1H',14400),'1D':('1D',86400),'1W':('1D',604800)}
HTF = {'5m':3600,'15m':14400,'30m':14400,'1H':86400,'2H':86400,'4H':604800,'1D':604800,'1W':2592000}
HTF2 = {'5m':14400,'15m':86400,'30m':86400,'1H':604800,'2H':604800,'4H':2592000,'1D':2592000,'1W':2592000}
NY = ZoneInfo('America/New_York')
def off(t):                                                                            # New York UTC offset per bar
    u, i = np.unique(t//86400, return_inverse=True); return np.array([dt.datetime.fromtimestamp(x*86400+43200, NY).utcoffset().total_seconds() for x in u])[i]
def local(t, kind): return t if kind=='Crypto' else t+off(t)+(21600 if kind in ('Futures','Forex') else 0)   # futures/forex day starts 6pm NY
def bucket(t, secs, kind):
    x = local(t, kind)
    if kind in ('ETF','Stock') and secs in (7200,14400): return (x//86400)*10+((x%86400)-34200)//secs          # sessions start at 9:30
    if secs == 604800: return (x//86400+3)//7
    if secs == 2592000: return np.array([d.year*12+d.month for d in (dt.datetime(1970,1,1)+dt.timedelta(seconds=float(y)) for y in x)])
    return x//secs
def resample(a, b):
    s = np.r_[0, np.flatnonzero(np.diff(b))+1]; e = np.r_[s[1:], len(a)]-1
    return np.c_[a[s,0], a[s,1], np.maximum.reduceat(a[:,2],s), np.minimum.reduceat(a[:,3],s), a[e,4], np.add.reduceat(a[:,5],s)]
def load(s, tf):
    src, secs = TFS[tf]; k = MARKETS[s]; a = np.load(f'{H}/data2/{s}_{src}.npy')
    if k == 'Forex':                                                                   # drop bad prints
        c = a[:,4]; m = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(c,5,mode='edge'),11),1); lim = .04 if src=='1D' else .01
        a = a[abs(c/m-1)<lim]; hi, lo = np.maximum(a[:,1],a[:,4]), np.minimum(a[:,1],a[:,4]); bad = abs(a[:,1]/a[:,4]-1)>lim*2; a[bad,1]=a[bad,4]
        hi, lo = np.maximum(a[:,1],a[:,4]), np.minimum(a[:,1],a[:,4]); a[:,2]=np.clip(a[:,2],hi,hi*(1+lim)); a[:,3]=np.clip(a[:,3],lo*(1-lim),lo)
    if src=='1D': a = a.copy(); a[:,0] = a[:,0]//86400*86400+(0 if k=='Crypto' else 54000)
    return a if tf in ('5m','15m','1H','1D') else resample(a, bucket(a[:,0], secs, k))
def higher(a, secs, kind, n=20):
    """Trend of the last COMPLETED higher-timeframe bar: +1, -1 or 0."""
    b = bucket(a[:,0], secs, kind); q = np.cumsum(np.r_[0, np.diff(b)!=0]); last = np.r_[np.flatnonzero(np.diff(q)), len(q)-1]; c = a[last,4]; e = ema(c,n)
    t = np.where(np.isnan(e),0,np.sign(c-e)); return np.where(q>0, t[np.maximum(q-1,0)], 0).astype(int)
def pivots(x, n=5, top=True):
    """value and bar of a swing point, reported only when confirmed n bars later"""
    w = np.lib.stride_tricks.sliding_window_view(x if top else -x, 2*n+1); m = w[:,n]; ok = (m > w[:,:n].max(1)) & (m >= w[:,n+1:].max(1)); o = np.zeros(len(x),bool); o[2*n:] = ok; return o
def ffill(cond, val, k=0):
    """k-th most recent val at bars where cond was true"""
    i = np.flatnonzero(cond); n = np.cumsum(cond)-1-k; return np.where(n>=0, val[i[np.maximum(n,0)]] if len(i) else np.nan, np.nan)
def vwap(a, kind):
    t,o,h,l,c,v = a.T; b = local(t,kind)//86400; q = np.cumsum(np.r_[0,np.diff(b)!=0]); s = np.r_[0,np.flatnonzero(np.diff(q))+1]; x = (h+l+c)/3
    def cs(z): k = np.cumsum(z); base = np.r_[0,k][s]; return k-base[q]
    V = cs(v); V = np.where(V>0,V,np.nan); m = cs(x*v)/V; sd = np.sqrt(np.maximum(cs(x*x*v)/V-m*m,0)); n = np.arange(len(c))-s[q]; return m, sd, q, n
def supertrend(h,l,c,n=10,k=3.):
    A = rma(tr(h,l,c),n); m = (h+l)/2; U,D = (m+k*A).tolist(), (m-k*A).tolist(); C = c.tolist(); o = np.zeros(len(c),int); d = 1; u = lo = np.nan
    for i in range(len(C)):
        if U[i]!=U[i]: continue
        pu, pl = u, lo; u = U[i] if pu!=pu or U[i]<pu or C[i-1]>pu else pu; lo = D[i] if pl!=pl or D[i]>pl or C[i-1]<pl else pl
        if pu==pu: d = 1 if C[i]>pu and d<0 else -1 if C[i]<pl and d>0 else d
        o[i] = d
    return o
NAMES = list(G1)+['F1 VWAP reversion','F2 VWAP continuation','F3 Opening range breakout','G1 Supertrend','G2 Ichimoku','G3 Keltner breakout','G4 Momentum (100-bar)','G5 Moving-average pullback','G6 Volatility expansion','G7 Volume surge','H1 RSI divergence','H2 MACD divergence','I1 Multi-timeframe trend','I2 Relative strength']
NEEDVOL = {'C2','F1','F2','G7'}; INTRA = {'F1','F2','F3'}
def signals(k, a, kind, tf, bench=None):
    """entries (1 trend, 2 reversal), exits, and end-of-day flags; None if this market/timeframe cannot support it"""
    t,o,h,l,c,v = a.T; q = k[:2]; n = len(c); hasv = np.mean(v>0)>.95
    if q in NEEDVOL and not hasv or q in INTRA and tf not in ('5m','15m','30m') or q=='F3' and kind not in ('ETF','Stock'): return None
    if q in ('D1','D2'):
        z = higher(a, HTF[tf], kind)
        if q=='D1': r = rsi(c); return ((cross(r,np.full(n,40.))&(z>0))*1, (cross(np.full(n,60.),r)&(z<0))*1, {1:((r>65)|(z<0),(r<35)|(z>0))}, None)
        m,s = macd(c); u,w = cross(m,s), cross(s,m); return ((u&(z>0))*1,(w&(z<0))*1,{1:(w,u)},None)
    if q[0] in 'ABCE': g,i = G1[k]; return (*sig1(k,g[i],a), None)
    e20,e50,s200 = ema(c,20),ema(c,50),sma(c,200); A = rma(tr(h,l,c),14); eod = None; kd = 1
    if q in INTRA:
        m,sd,d,j = vwap(a,kind); eod = np.r_[np.diff(d)!=0,False]
        if q=='F1': L,S = cross(m-2*sd,c)&(j>=6), cross(c,m+2*sd)&(j>=6); X = (c>=m,c<=m); kd = 2
        elif q=='F2': L,S = (l<=m)&(c>m)&(e20>e50)&(j>=6), (h>=m)&(c<m)&(e20<e50)&(j>=6); X = (c<m-.5*A, c>m+.5*A)
        else:
            nb = max(1,1800//TFS[tf][1]); s = np.r_[0,np.flatnonzero(np.diff(d))+1]; f = lambda x,g: np.array([g(x[i:i+nb]) for i in s])[d]; oh,ol = f(h,np.max),f(l,np.min); post = j>=nb
            up,dn = (c>oh)&post,(c<ol)&post; first = lambda z: z&~np.r_[False,(z[:-1]&(np.diff(d)==0))]; L,S = first(up),first(dn); X = (c<ol,c>oh)
        L = L&~eod; S = S&~eod
    elif q=='G1': z = supertrend(h,l,c); L,S = (z>0)&(lag(z.astype(float))<0),(z<0)&(lag(z.astype(float))>0); X = (z<0,z>0)
    elif q=='G2':
        md = lambda n:(hh(h,n)+ll(l,n))/2; T,K = md(9),md(26); a1,b1 = lag((T+K)/2,25),lag(md(52),25); L,S = cross(T,K)&(c>np.maximum(a1,b1)),cross(K,T)&(c<np.minimum(a1,b1)); X = (c<K,c>K)
    elif q=='G3': w = 2*rma(tr(h,l,c),10); L,S = cross(c,e20+w),cross(e20-w,c); X = (c<e20,c>e20)
    elif q=='G4': r = c-lag(c,100); z = np.zeros(n); L,S = cross(r,z),cross(z,r); X = (r<0,r>0)
    elif q=='G5': L,S = (e20>e50)&(e50>s200)&(l<=e20)&(c>e20)&(c>o),(e20<e50)&(e50<s200)&(h>=e20)&(c<e20)&(c<o); X = (c<e50,c>e50)
    elif q=='G6': g = c-lag(c); L,S = (g>1.5*lag(A))&(c>=h-.25*(h-l)),(g<-1.5*lag(A))&(c<=l+.25*(h-l)); X = (c<e20,c>e20)
    elif q=='G7': z = v>2*sma(v,20); s50 = sma(c,50); L,S = z&(c>lag(c))&(c>(h+l)/2)&(c>s50),z&(c<lag(c))&(c<(h+l)/2)&(c<s50); X = (c<e20,c>e20)
    elif q[0]=='H':
        r = rsi(c); y = r if q=='H1' else macd(c)[0]; pl,ph = pivots(l,top=False),pivots(h); L5,H5,Y5 = lag(l,5),lag(h,5),lag(y,5)
        L = pl&(L5<lag(ffill(pl,L5)))&(Y5>lag(ffill(pl,Y5))); S = ph&(H5>lag(ffill(ph,H5)))&(Y5<lag(ffill(ph,Y5))); X = (r>60,r<40); kd = 2
    elif q=='I1': z,z2 = higher(a,HTF[tf],kind),higher(a,HTF2[tf],kind); L,S = cross(c,e20)&(z>0)&(z2>0),cross(e20,c)&(z<0)&(z2<0); X = ((c<e50)|(z<0),(c>e50)|(z>0))
    elif q=='I2':
        if bench is None: return None
        b = np.interp(t,bench[:,0],np.arange(len(bench))); ix = np.searchsorted(bench[:,0],t,side='right')-1; r = np.where(ix>=0,c/bench[np.maximum(ix,0),4],np.nan); e = ema(r,50)
        L,S = cross(r,e)&(c>s200),cross(e,r)&(c<s200); X = (r<e,r>e)
    return L*kd,S*kd,{kd:X},eod
# ---- trade analyst: eight equally weighted checks, fixed before any testing ----
PARTS = ['Trend','Momentum','Volume','Volatility','Structure','Support/resistance','Higher timeframe','Reward room']
def analyst(a, kind, tf):
    t,o,h,l,c,v = a.T; n = len(c); A = rma(tr(h,l,c),14); e20,e50,s200 = ema(c,20),ema(c,50),sma(c,200); m,s = macd(c); hist = m-s; r = rsi(c); z = adx(h,l,c); hv = np.mean(v>0)>.95
    dv = win(np.r_[0,np.sign(np.diff(c))]*v,10,np.sum); vo = v>sma(v,20); ht = higher(a,HTF[tf],kind); rk = win(A/c,100,lambda x,axis: np.mean(x<=x[:,-1:],axis=axis)); calm = .5*(z>20)+.5*(rk<.8)
    ph,pl = pivots(h),pivots(l,top=False); H5,L5 = lag(h,5),lag(l,5); P = [ffill(ph,H5,k) for k in range(5)]; Q = [ffill(pl,L5,k) for k in range(5)]
    lv = np.array(P+Q); up = np.where(lv>c,lv,np.inf).min(0); dn = np.where(lv<c,lv,-np.inf).max(0)                        # nearest swing level above and below
    out = []
    for g,hi,lo,near,far in ((1,P,Q,dn,up),(-1,Q,P,up,dn)):
        st = g*(c-lo[0])+.25*A; D = np.where((st>=A)&(st<=3*A),st,2*A)                                                    # structure stop if sensible, else 2 ATR
        room = g*(far-c)/D; sup = g*(c-near)/A
        q = np.array([((g*(c-e50)>0)*1.+(g*(e20-e50)>0)+(g*(e50-s200)>0))/3, ((g*hist>0)*1.+(g*(hist-lag(hist))>0)+((g*(r-50)>0)&(g*(r-50)<20)))/3,
            .5*(g*dv>0)+.5*(vo&(g*(c-lag(c))>0)), calm, .5*(g*(P[0]-P[1])>0)+.5*(g*(Q[0]-Q[1])>0), np.where(sup<=1.5,1.,np.where(sup<=3,.5,0.)), np.where(g*ht>0,1.,np.where(ht==0,.5,0.)), np.where(room>=2,1.,np.where(room>=1,.5,0.))])
        w = np.ones(8); w[2] = hv; out.append((100*(q*w[:,None]).sum(0)/w.sum(), q, D))
    (Ls,Lq,Ld),(Ss,Sq,Sd) = out; return Ls,Ss,Lq,Sq,Ld,Sd
def setups(Ls, Ss, thr=70):
    f = lambda x,y: (x>=thr)&(x-y>=20); L,S = f(Ls,Ss),f(Ss,Ls); p = lambda z: z&~np.r_[False,z[:-1]]; return p(L)*3,p(S)*3,{3:(Ls<40,Ss<40)},None
# ---- simulator ----
def run(a, sig, cost, side='both', plan=False, D=None, risk=.01, maxexp=1., atrm=3., tps=(1.,2.,3.), warm=210):
    """plan=True: a third off at each target, stop to break-even after target 1, 3-ATR trail after target 2.
    Trade tuple: entry bar, exit bar, side, entry price, average result in R, account return, reason, kind, reached target 1, costs"""
    t,o,h,l,c,v = a.T; A = rma(tr(h,l,c),14); L,S,X,eod = sig; Z = np.zeros(len(c),int)
    L = (L if side!='short' else Z); S = (S if side!='long' else Z); L,S = np.asarray(L).tolist(),np.asarray(S).tolist(); Xs = {k:(np.asarray(x).tolist(),np.asarray(y).tolist()) for k,(x,y) in X.items()}
    Dl,Ds = ((atrm*A).tolist(),)*2 if D is None else (D[0].tolist(),D[1].tolist()); O,Hh,Lw,C,Al = o.tolist(),h.tolist(),l.tolist(),c.tolist(),A.tolist(); ed = None if eod is None else eod.tolist()
    n = len(C); eq = np.empty(n); E = 1.; pos = q0 = 0.; T = []; need = 0; leave = False; ref = C[0]; e = sl = dist = E0 = fee = pl = 0.; ei = kd = st = 0
    def sell(px, q, m=1):
        nonlocal E,pos,fee,pl
        f = q*px*cost*m; g = 1 if pos>0 else -1; E += g*q*(px-ref)-f; pl += g*q*(px-e)-f; fee += f; pos -= g*q
        if abs(pos) < q0*1e-9: pos = 0.
    def done(i, why): T.append((ei,i,sg,e,pl/(q0*dist),pl/E0,why,kd,st>=1,fee/E0))
    sg = 1
    for i in range(n):
        if pos and leave: sell(O[i],abs(pos)); done(i,'signal')
        if need and not pos:
            j = i-1; sg = 1 if need>0 else -1; dist = (Dl if sg>0 else Ds)[j]; q0 = min(risk*E/dist,maxexp*E/C[j]); e = ref = O[i]; E0 = E; pos = sg*q0; kd = abs(need); ei = i; st = 0; sl = e-sg*dist; pl = -q0*e*cost; fee = -pl; E += pl
        need = 0; leave = False
        if pos:
            if (O[i]-sl)*sg <= 0: sell(O[i],abs(pos),2); done(i,'stop')
            elif ((Lw[i] if sg>0 else Hh[i])-sl)*sg <= 0: sell(sl,abs(pos),2); done(i,'stop' if st==0 else 'protected stop')
            else:
                if plan:
                    far = Hh[i] if sg>0 else Lw[i]
                    while pos and st<3 and (far-(e+sg*tps[st]*dist))*sg >= 0:
                        tp = e+sg*tps[st]*dist; px = O[i] if (O[i]-tp)*sg>0 else tp; st += 1; sell(px, abs(pos) if st==3 else q0/3)
                    if not pos: done(i,'target 3')
                if pos:
                    if ed and ed[i]: sell(C[i],abs(pos)); done(i,'end of day')
                    else:
                        E += pos*(C[i]-ref); ref = C[i]
                        if plan:
                            if st>=1: sl = max(sl,e) if sg>0 else min(sl,e)
                            if st>=2: x = C[i]-sg*atrm*Al[i]; sl = max(sl,x) if sg>0 else min(sl,x)
                        elif kd==1: x = C[i]-sg*atrm*Al[i]; sl = max(sl,x) if sg>0 else min(sl,x)
        eq[i] = E
        if i<warm or not Al[i]>0: continue
        if pos: leave = bool((not plan or kd==3) and Xs[kd][0 if sg>0 else 1][i]) or bool((S if sg>0 else L)[i])
        if not pos or leave:
            if L[i] and not pos>0 and Dl[i]>0: need = L[i]
            elif S[i] and not pos<0 and Ds[i]>0: need = -S[i]
    return eq,T
def stats(eq, t, T, i0=0, i1=None):
    """metrics for bars i0..i1, trades counted by entry bar"""
    i1 = len(eq) if i1 is None else i1; e = eq[i0:i1]; r = e[1:]/e[:-1]-1; yrs = max((t[i1-1]-t[i0])/31557600,1e-9); f = len(r)/yrs; s = r.std(); ds = np.sqrt(np.mean(np.minimum(r,0)**2)); T = [x for x in T if i0<=x[0]<i1]; p = np.array([x[5] for x in T]); w,q = p[p>0],p[p<=0]
    return dict(total=e[-1]/e[0]-1,cagr=(e[-1]/e[0])**(1/yrs)-1 if yrs>1 else np.nan,sharpe=r.mean()/s*f**.5 if s>0 else np.nan,sortino=r.mean()/ds*f**.5 if ds>0 else np.nan,maxdd=(1-e/np.maximum.accumulate(e)).max(),n=len(p),win=len(w)/len(p) if len(p) else np.nan,
        pf=w.sum()/-q.sum() if len(q) and q.sum()<0 else np.nan,avgw=w.mean() if len(w) else np.nan,avgl=q.mean() if len(q) else np.nan,avgR=np.mean([x[4] for x in T]) if T else np.nan,hold=np.mean([x[1]-x[0] for x in T]) if T else np.nan,costs=sum(x[9] for x in T),years=yrs)
REG = ['Strong bull','Strong bear','Sideways','Mixed','High volatility','Low volatility','Expanding','Contracting']
def regimes(a):
    t,o,h,l,c,v = a.T; z = adx(h,l,c); s = sma(c,200); up,dn = (c>s)&(s>lag(s,20))&(z>25),(c<s)&(s<lag(s,20))&(z>25); sd = z<20; r = np.r_[0,np.diff(np.log(c))]; x = std(r,20); md = win(x,250,np.median); q = rma(tr(h,l,c),14)/rma(tr(h,l,c),50)
    return np.array([up,dn,sd,~(up|dn|sd),x>md,x<=md,q>1.1,q<.9])
