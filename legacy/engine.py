"""Research engine. Signals form on a finished bar and fill at the NEXT bar's open. Same rules as the Pine script.
Stops are checked inside each bar, gaps fill at the worse open, and stop fills pay double cost."""
import os, numpy as np, datetime as dt
H = os.path.dirname(os.path.abspath(__file__)); from get_data import U
COST = {'Index ETF':.0002,'Bond ETF':.0002,'Stock':.0003,'Currency':.00015,'Commodity':.0004,'Crypto':.001}   # assumed, per side
RISK, MAXEXP = .01, 1.0
def load(s):
    a = np.load(f'{H}/data/{s}.npy')
    if U[s] == 'Currency':                                  # remove bad prints: >4% from the median of the 11 nearest closes
        c = a[:,4]; p = np.pad(c, 5, mode='edge'); m = np.median(np.lib.stride_tricks.sliding_window_view(p, 11), 1)
        a = a[abs(c/m-1) < .04]; hi, lo = np.maximum(a[:,1],a[:,4]), np.minimum(a[:,1],a[:,4])
        ok = (abs(a[:,1]/a[:,4]-1) < .1); a[~ok,1] = a[~ok,4]; hi, lo = np.maximum(a[:,1],a[:,4]), np.minimum(a[:,1],a[:,4])
        a[:,2] = np.where(a[:,2] > hi*1.04, hi, a[:,2]); a[:,3] = np.where(a[:,3] < lo*.96, lo, a[:,3])
    return a
# ---- indicators (same definitions as Pine's ta.*) ----
def rec(x, k, n):
    """Recursive average seeded with the simple mean of the first n valid values."""
    o = np.full(len(x), np.nan); s = int(np.argmax(~np.isnan(x))); e = s+n-1
    if e >= len(x): return o
    v = o[e] = x[s:e+1].mean()
    for i in range(e+1, len(x)): v += k*(x[i]-v); o[i] = v
    return o
ema = lambda x,n: rec(x, 2/(n+1), n); rma = lambda x,n: rec(x, 1/n, n)
def win(x, n, f):
    o = np.full(len(x), np.nan)
    if len(x) >= n: o[n-1:] = f(np.lib.stride_tricks.sliding_window_view(x, n), axis=1)
    return o
sma = lambda x,n: win(x,n,np.mean); std = lambda x,n: win(x,n,np.std); hh = lambda x,n: win(x,n,np.max); ll = lambda x,n: win(x,n,np.min)
def lag(x, k=1): o = np.full(len(x), np.nan); o[k:] = x[:-k]; return o
def rsi(c, n=14):
    d = np.r_[np.nan, np.diff(c)]; u, w = rma(np.where(np.isnan(d),np.nan,np.maximum(d,0)),n), rma(np.where(np.isnan(d),np.nan,np.maximum(-d,0)),n)
    with np.errstate(all='ignore'): return np.where(w==0, 100., 100-100/(1+u/w))*np.where(np.isnan(w),np.nan,1)
def tr(h,l,c): p = lag(c); p[0] = c[0]; return np.maximum(h-l, np.maximum(abs(h-p), abs(l-p)))
def adx(h,l,c,n=14):
    up, dn = np.r_[np.nan,np.diff(h)], np.r_[np.nan,-np.diff(l)]
    P = np.where(np.isnan(up),np.nan,np.where((up>dn)&(up>0),up,0)); M = np.where(np.isnan(dn),np.nan,np.where((dn>up)&(dn>0),dn,0)); t = rma(tr(h,l,c),n)
    with np.errstate(all='ignore'): p, m = 100*rma(P,n)/t, 100*rma(M,n)/t; s = p+m; x = 100*abs(p-m)/np.where(s==0,1,s)
    return rma(x, n)
def macd(c): m = ema(c,12)-ema(c,26); return m, ema(m,9)
def cross(a,b): return (a>b)&(lag(a)<=lag(b))
def weekly(d, c, n):
    """+1/-1 weekly trend from the last COMPLETED week only."""
    w = (d.astype(int)-1)//7; last = np.r_[np.flatnonzero(np.diff(w)), len(w)-1]; wc = c[last]; e = ema(wc, n); t = np.where(np.isnan(e), 0, np.sign(wc-e))
    i = np.searchsorted(w[last], w)-1; return np.where(i>=0, t[np.maximum(i,0)], 0)
# ---- strategies: grid of settings, default marked by index ----
G = {'A1 EMA crossover':([(10,50),(20,100),(40,200),(50,200)],2),'A2 SMA crossover':([(10,50),(20,100),(50,200),(100,200)],1),'A3 MACD + ADX':([(15,),(20,),(25,)],1),
 'B1 RSI reversal':([(25,),(30,),(35,)],1),'B2 Bollinger reversal':([(1.5,),(2.,),(2.5,)],1),'B3 Z-score + trend filter':([(1.5,),(2.,),(2.5,)],1),
 'C1 Donchian breakout':([(20,10),(55,20),(100,50)],0),'C2 Donchian + volume':([(1.,),(1.2,),(1.5,)],1),'C3 Volatility squeeze':([(.1,),(.2,),(.3,)],1),
 'D1 Weekly trend + RSI pullback':([(35,),(40,),(45,)],1),'D2 Weekly trend + MACD':([(10,),(20,),(40,)],1),'E1 Regime hybrid':([(20,15),(25,20),(30,25)],1)}
MODE = {'A':1,'B':2,'C':1,'D':1,'E':0}     # 1 = trailing stop, 2 = fixed stop
def signals(name, p, a):
    """returns long entry, short entry (0 none, 1 trend, 2 reversion) and exits for each kind"""
    d,o,h,l,c,v = a.T; k = name[:2]; N = np.zeros(len(c), bool)
    if k in ('A1','A2'):
        f = ema if k=='A1' else sma; x, y = f(c,p[0]), f(c,p[1]); L, S = cross(x,y), cross(y,x); X = (S, L)
    elif k == 'A3': m,s = macd(c); z = adx(h,l,c) > p[0]; X = (cross(s,m), cross(m,s)); L, S = X[1]&z, X[0]&z
    elif k == 'B1': r = rsi(c); L, S = cross(np.full(len(c),float(p[0])), r), cross(r, np.full(len(c),100.-p[0])); X = (r>50, r<50)
    elif k in ('B2','B3'):
        n = 20 if k=='B2' else 50; m, s = sma(c,n), std(c,n); L, S = cross(m-p[0]*s, c), cross(c, m+p[0]*s); X = (c>=m, c<=m)
        if k == 'B3': t = sma(c,200); L, S = L&(c>t), S&(c<t)
    elif k in ('C1','C2'):
        n, q = p if k=='C1' else (20,10); L, S = c>lag(hh(h,n)), c<lag(ll(l,n)); X = (c<lag(ll(l,q)), c>lag(hh(h,q)))
        if k == 'C2': z = v > p[0]*sma(v,20); L, S = L&z, S&z
    elif k == 'C3':
        m, s = sma(c,20), std(c,20); w = s/m; lo = win(w,120,lambda x,axis: np.mean(x <= x[:,-1:], axis=axis)); sq = lag(ll(np.where(np.isnan(w)|np.isnan(lag(w,119)),np.nan,lo),5)) <= p[0]
        L, S = cross(c,m+2*s)&sq, cross(m-2*s,c)&sq; X = (c<m, c>m)
    elif k == 'D1': r = rsi(c); t = weekly(d,c,20); L, S = cross(r,np.full(len(c),float(p[0])))&(t>0), cross(np.full(len(c),100.-p[0]),r)&(t<0); X = ((r>65)|(t<0), (r<35)|(t>0))
    elif k == 'D2': m,s = macd(c); t = weekly(d,c,p[0]); X = (cross(s,m), cross(m,s)); L, S = X[1]&(t>0), X[0]&(t<0)
    elif k == 'E1':
        z = adx(h,l,c); m, s = sma(c,20), std(c,20); hi, lo = z>p[0], z<p[1]
        L = np.where(hi&(c>lag(hh(h,20))),1,np.where(lo&cross(m-2*s,c),2,0)); S = np.where(hi&(c<lag(ll(l,20))),1,np.where(lo&cross(c,m+2*s),2,0))
        return L, S, {1:(c<lag(ll(l,10)), c>lag(hh(h,10))), 2:(c>=m, c<=m)}
    q = MODE[k[0]]; return L.astype(int)*q, S.astype(int)*q, {q:X}
def run(a, sig, cost, longonly=False, atrm=3.0, risk=RISK):
    d,o,h,l,c,v = a.T; A = rma(tr(h,l,c),14); L,S,X = sig
    if longonly: S = np.zeros_like(S)
    Ls,Ss,o_,h_,l_,c_,A_ = L.tolist(),S.tolist(),o.tolist(),h.tolist(),l.tolist(),c.tolist(),A.tolist(); Xs = {k:(np.asarray(x).tolist(),np.asarray(y).tolist()) for k,(x,y) in X.items()}
    n = len(c); eq = np.empty(n); E = 1.; pos = 0.; T = []; e = sl = 0.; ei = md = 0; need = 0; exitn = False; st = 210
    fee0 = 0.
    def shut(px, i, why, m=1):
        nonlocal E, pos
        E += pos*(px-ref) - abs(pos)*px*cost*m; T.append((ei, i, 1 if pos>0 else -1, e, px, (pos*(px-e) - abs(pos)*px*cost*m - fee0)/E0, why, md)); pos = 0.
    ref = c_[0]; E0 = 1.
    for i in range(n):
        if pos and exitn: shut(o_[i], i, 'signal')
        if need and not pos:
            j = i-1; dist = atrm*A_[j]; q = min(risk*E/dist, MAXEXP*E/c_[j]); sg = 1 if need>0 else -1
            e = ref = o_[i]; E0 = E; pos = sg*q; md = abs(need); ei = i; sl = c_[j]-sg*dist; fee0 = q*e*cost; E -= fee0
        need = 0; exitn = False
        if pos:
            g = 1 if pos>0 else -1
            if (o_[i]-sl)*g <= 0: shut(o_[i], i, 'stop', 2)
            elif ((l_[i] if g>0 else h_[i])-sl)*g <= 0: shut(sl, i, 'stop', 2)
            else:
                E += pos*(c_[i]-ref); ref = c_[i]
                if md == 1: t = c_[i]-g*atrm*A_[i]; sl = max(sl,t) if g>0 else min(sl,t)
        eq[i] = E
        if i < st or not A_[i] > 0: continue
        if pos:
            g = 1 if pos>0 else -1
            exitn = bool(Xs[md][0 if g>0 else 1][i])
            if (Ss[i] if g>0 else Ls[i]): exitn = True
        if (not pos or exitn):
            if Ls[i] and not pos>0: need = Ls[i]
            elif Ss[i] and not pos<0: need = -Ss[i]
    return eq, T
def rets(eq): return np.r_[0., eq[1:]/eq[:-1]-1]
def metrics(r, d, T=None):
    y = (d[-1]-d[0])/365.25; f = len(r)/y; eq = np.cumprod(1+r); dd = 1-eq/np.maximum(1,np.maximum.accumulate(eq)); s = r.std(); ds = np.sqrt(np.mean(np.minimum(r,0)**2))
    m = dict(total=eq[-1]-1, cagr=max(eq[-1],1e-9)**(1/y)-1, vol=s*f**.5, sharpe=r.mean()/s*f**.5 if s>0 else 0., sortino=r.mean()/ds*f**.5 if ds>0 else 0., maxdd=dd.max())
    if T is not None:
        t = np.array([x[5] for x in T]); w, q = t[t>0], t[t<=0]
        m.update(n=len(t), win=len(w)/len(t) if len(t) else np.nan, pf=w.sum()/-q.sum() if len(q) and q.sum()<0 else np.nan, avgw=w.mean() if len(w) else 0., avgl=q.mean() if len(q) else 0., exp=t.mean() if len(t) else 0.)
    return m
