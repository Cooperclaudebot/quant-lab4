import sys,os,json,time,tempfile,numpy as np; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lab import data as D, store as S, live as L, account as AC; from lab.strategies import *; from lab.backtest import run; from lab.validate import START; from multiprocessing import Pool
def cut(P,d): return {s:a[a[:,0]<=d] for s,a in P.items()}
def on(d,book): return D.fill_time(d,book)-3600
def db(): return S.open_db(tempfile.mktemp(suffix='.db'))
def hist(c,a): return [tuple(r) for r in c.execute('select day,round(eq,6) from days where acct=? order by day',(a,))],[tuple(r) for r in c.execute("select day,type,sym,body from events where acct=? order by day,id",(a,))]
def state(c,a): return json.loads(c.execute('select state from accounts where id=?',(a,)).fetchone()[0])
P=None
def parity(x):
    """day-by-day live trading must equal the backtest, and catching up after an outage must equal never having been down"""
    book,k,at=x; p=D.fetch(D.BOOKS[book],True)[0]; D.GAPS.clear(); days,Q=D.panel(p,D.BOOKS[book],D.day(START[book])); i0=int(np.searchsorted(days,D.day(at))); n=22; r=[(f'{book}:x',k,'t')]; c=db(); 
    for i in range(i0,i0+n): L.process(c,book,cut(p,days[i]),on(int(days[i]),book),r)
    c2=db(); L.process(c2,book,cut(p,days[i0]),on(int(days[i0]),book),r); L.process(c2,book,cut(p,days[i0+n-1]),on(int(days[i0+n-1]),book),r)
    X=Ctx(days[:i0+n],Q[:,:i0+n],D.BOOKS[book]); e,ev,_=run(X,REG[k][0](X),1.,i0,delay=D.WAIT[book]); a,b=hist(c,f'{book}:x'),hist(c2,f'{book}:x'); lt=c2.execute('select count(*) from days where on_time=0').fetchone()[0]
    return x[:2],bool(np.allclose([v for _,v in a[0]],e[i0:i0+n],rtol=1e-9)),a==b,len(ev),lt
def faults(_):
    p=D.fetch(D.ETF,True)[0]; D.GAPS.clear(); r=[('etf:x','c2','t')]; dd=p['SPY'][:,0].astype(int); i=int(np.searchsorted(dd,D.day('2024-02-05'))); ok=[]
    ref=db(); c=db()
    for d in dd[i:i+12]: L.process(ref,'etf',cut(p,d),on(d,'etf'),r)
    for n,d in enumerate(dd[i:i+12]):
        if n==6:
            try: L.process(c,'etf',cut(p,d),on(d,'etf'),r,crash=('etf:x',int(d))); raise SystemExit('no crash')
            except KeyboardInterrupt: pass
        L.process(c,'etf',cut(p,d),on(d,'etf'),r)
        if n%3==0: L.process(c,'etf',cut(p,d),on(d,'etf'),r)
    ok.append(('crash halfway and repeated runs leave no duplicates or gaps',hist(ref,'etf:x')==hist(c,'etf:x')))
    d=int(dd[i+12]); few={s:a for s,a in cut(p,d).items() if s in list(D.ETF)[:12]}; ok.append(('outage: half the markets missing means no decisions',L.process(c,'etf',few,on(d,'etf'),r)==['outage']))
    D.GAPS.update({s:[d] for s in D.ETF}); q=cut(p,int(dd[i+13])); q={s:a[a[:,0]!=d] for s,a in q.items()}; z=L.process(c,'etf',q,on(int(dd[i+13]),'etf'),r); a1=not z; z=L.process(c,'etf',q,(d+5)*86400.,r); ok.append(('missing session: waits, then carries on after 4 days',a1 and len(z)==1)); D.GAPS.clear()
    c=db(); d=int(dd[i]); r2=[('etf:h','hold','t')]; L.process(c,'etf',cut(p,d),on(d,'etf'),r2); e=int(dd[i+1]); L.process(c,'etf',cut(p,e),on(e,'etf'),r2); v0=state(c,'etf:h'); f=int(dd[i+2]); q=cut(p,f); q0={s:a.copy() for s,a in q.items()}
    for s in('SPY','XLK'): q0[s][:,1:5]*=.25 if s=='XLK' else .995                                                      # a 4-for-1 split and a dividend re-adjust history
    c.commit; c3=db(); [c3.execute('insert into accounts values(?,?,?,?,?,?,?)',tuple(x)) for x in c.execute('select * from accounts')]; L.process(c,'etf',q,on(f,'etf'),r2); L.process(c3,'etf',q0,on(f,'etf'),r2); ok.append(('split and dividend do not change account value',abs(state(c,'etf:h')['eq']-state(c3,'etf:h')['eq'])<1e-3))
    q=cut(p,f); q={s:a.copy() for s,a in q.items()}; q['GLD'][-1,1:5]*=1.6; c4=db(); L.process(c4,'etf',q,on(f,'etf'),r2); ok.append(('a crazy price is quarantined, never traded','GLD' not in {o['sym'] for o in state(c4,'etf:h')['orders']} and len(state(c4,'etf:h')['orders'])>15))
    s0=L.STOPFILE; L.STOPFILE=tempfile.mktemp(); open(L.STOPFILE,'w').write('x'); g=int(dd[i+3]); L.process(c,'etf',cut(p,g),on(g,'etf'),r2); a=state(c,'etf:h'); g2=int(dd[i+4]); L.process(c,'etf',cut(p,g2),on(g2,'etf'),r2); b=state(c,'etf:h'); os.remove(L.STOPFILE); L.STOPFILE=s0; ok.append(('emergency stop closes everything and blocks new trades',bool(a['halted']) and not b['pos'] and not b['orders']))
    c=db(); L.process(c,'etf',cut(p,d),(d+3)*86400.,r2); ok.append(('a new account never starts late',c.execute('select count(*) from days').fetchone()[0]==0))
    c=db(); L.process(c,'etf',cut(p,d),on(d,'etf'),r); L.process(c,'etf',cut(p,e),on(e,'etf'),[('etf:x','tsmom','t')]); ok.append(('strategy switch is handled',c.execute("select strat from accounts").fetchone()[0]=='tsmom'))
    return ok
def go(a): return a[0](a[1])
if __name__=='__main__':
    J=[(faults,0)]+[(parity,x) for x in(('etf','c2','2020-02-20'),('etf','tsmom','2022-05-20'),('etf','b3','2018-02-01'),('etf','xsmom','2023-02-20'),('crypto','g1','2023-10-15'),('crypto','kama','2024-02-20'),('stocks','c1','2024-05-01'),('etf','regime','2020-02-20'))]
    with Pool(8) as p: R=p.map(go,J,chunksize=1)
    for n,o in R[0]: print('PASS' if o else 'FAIL',n)
    for x,a,b,n,l in R[1:]: print('PASS' if a and b else 'FAIL','live = backtest:',x,a,'| catch-up = never down:',b,'| fills',n,'| late days flagged',l)
    sys.exit(0 if all(o for _,o in R[0]) and all(a and b for _,a,b,_,_ in R[1:]) else 1)
