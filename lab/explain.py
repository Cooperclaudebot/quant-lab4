"""Plain-language reasons. Each check is computed from the same formulas as the strategy, and tests/test_explain.py proves they agree."""
import numpy as np; from .strategies import E2, sma, ema, rma, std, tr, rsi, lag, hh, ll, cross_ as cross
from .data import KIND
def checks(k, a, sym, i=-1):
    """[(name, passed, detail)] for one signal strategy on bar i. All passed = a buy signal."""
    t,o,h,l,c,v=a.T; f=lambda x:f'{x:,.4g}' if abs(x)<10 else f'{x:,.2f}'; r=[]; A=rma(tr(h,l,c),14); e20=ema(c,20)
    def add(n,s,d): r.append((n,s,d))
    if k in('c1','c2'):
        u=lag(hh(h,20)); add('Close above the 20-day high',c>u,lambda i:f'close {f(c[i])}, high {f(u[i])}')
        if k=='c2': m=sma(v,20); add('Volume 20% above normal',v>1.2*m,lambda i:f'{v[i]/m[i] if m[i] else 0:.2f} times normal')
    elif k=='g1': z=E2.supertrend(h,l,c); add('Supertrend is up',z>0,lambda i:'up' if z[i]>0 else 'down'); add('It turned up on this bar',lag(z.astype(float))<0,lambda i:'new turn' if z[i-1]<0 and z[i]>0 else 'no new turn')
    elif k=='g3': w=e20+2*rma(tr(h,l,c),10); add('Close above the Keltner band',c>w,lambda i:f'close {f(c[i])}, band {f(w[i])}'); add('First close above it',lag(c)<=lag(w),lambda i:'yesterday was '+('below' if c[i-1]<=w[i-1] else 'already above'))
    elif k=='g5': e50,s=ema(c,50),sma(c,200); add('Averages stacked upward (20 > 50 > 200)',(e20>e50)&(e50>s),lambda i:f'{f(e20[i])} / {f(e50[i])} / {f(s[i])}'); add('Dipped to the 20-day average',l<=e20,lambda i:f'low {f(l[i])}'); add('Closed back above it, up on the day',(c>e20)&(c>o),lambda i:f'close {f(c[i])}, open {f(o[i])}')
    elif k=='g7': m=sma(v,20); s=sma(c,50); add('Volume at least double',v>2*m,lambda i:f'{v[i]/m[i] if m[i] else 0:.2f} times normal'); add('Up day, closing in the top half',(c>lag(c))&(c>(h+l)/2),lambda i:f'{c[i]/c[i-1]-1:+.2%}'); add('Above the 50-day average',c>s,lambda i:f'{c[i]/s[i]-1:+.1%}')
    elif k=='b1': x=rsi(c); add('RSI under 30',x<30,lambda i:f'RSI {x[i]:.0f}'); add('It just dropped under 30',lag(x)>=30,lambda i:f'yesterday {x[i-1]:.0f}')
    elif k=='b3': m,s,g=sma(c,50),std(c,50),sma(c,200); add('Two standard deviations below the 50-day average',c<m-2*s,lambda i:f'{(c[i]-m[i])/s[i]:+.1f} deviations'); add('First day down there',lag(c)>=lag(m-2*s),lambda i:'yes' if c[i-1]>=(m-2*s)[i-1] else 'already there yesterday'); add('Above the 200-day average',c>g,lambda i:f'{c[i]/g[i]-1:+.1%}')
    else: return None
    if i is None: return [(n,np.asarray(s,bool)) for n,s,_ in r]
    i=len(c)+i if i<0 else i; return [(n,bool(s[i]),d(i)) for n,s,d in r]
def measure(k,c,i,j):
    """the number behind a portfolio strategy's decision"""
    p=c.F[:,j]; q=lambda n:f'{np.expm1(c.cum[i,j]-c.cum[i-n,j]):+.1%}' if c.hist[i,j]>n else 'not enough history'
    if k in('tsmom','bayes'): return f'12-month return {q(252)}'
    if k in('tsmom3','tsmom_ls'): return f'returns over 1, 3 and 12 months: {q(21)}, {q(63)}, {q(252)}'
    if k=='xsmom': return f'6-month return {q(126)} (ranked against the others)'
    if k in('faber','regime'): return f'{p[i]/p[max(0,i-199):i+1].mean()-1:+.1%} from the 200-day average'
    if k in('voltarget','invvol','hold'): return f'60-day volatility {c.vol(60)[i,j]:.0%} a year'
    if k=='reversal': return f'5-day return {q(5)}'
    return f'1-month return {q(21)}, 12-month return {q(252)}'
