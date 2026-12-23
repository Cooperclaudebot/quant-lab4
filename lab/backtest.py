"""Runs strategies through the same account code used for live paper trading."""
import numpy as np; from . import account as AC; from .data import COST, KIND, BORROW
def run(ctx, strat, mult=1., start=0, cash=100000., delay=0, slip=None, end=None):
    A=AC.new(cash); syms=ctx.syms; cost={s:COST[KIND[s]]*mult for s in syms}; O,H,L,C=(ctx.P[k].tolist() for k in(1,2,3,4)); ok=ctx.ok; eq=np.full(ctx.T,cash); ev=[]; days=ctx.days
    for i in range(start,end or ctx.T):
        b={syms[j]:(O[i][j],H[i][j],L[i][j],C[i][j]) for j in np.flatnonzero(ok[i])}
        if not b: eq[i]=A['eq']; continue
        e=AC.step(A,int(days[i]),b,strat.plan(i-delay) if i-delay>=start else None,cost,BORROW*mult,guard=False); ev+=[x for x in e if x['type'] in('trade','fill')]; eq[i]=A['eq']
    return eq,ev,A
def metrics(eq, ev=None, ppy=252):
    r=eq[1:]/eq[:-1]-1; y=len(r)/ppy; s=r.std(); ds=np.sqrt(np.mean(np.minimum(r,0)**2)); m=dict(total=eq[-1]/eq[0]-1,cagr=(eq[-1]/eq[0])**(1/y)-1,vol=s*ppy**.5,sharpe=r.mean()/s*ppy**.5 if s>1e-9 else 0.,sortino=r.mean()/ds*ppy**.5 if ds>1e-9 else 0.,maxdd=(1-eq/np.maximum.accumulate(eq)).max(),years=y)
    if ev is not None:
        t=np.array([x['pl'] for x in ev if x['type']=='trade']); w,l=t[t>0],t[t<=0]; m.update(trades=len(t),win=len(w)/len(t) if len(t) else None,pf=w.sum()/-l.sum() if len(l) and l.sum()<0 else None,avgwin=w.mean() if len(w) else 0.,avgloss=l.mean() if len(l) else 0.,expectancy=t.mean() if len(t) else 0.,costs=sum(x['cost'] for x in ev if x['type']=='fill'),turnover=sum(abs(x['qty']*x['price']) for x in ev if x['type']=='fill')/eq.mean()/y)
    return m
