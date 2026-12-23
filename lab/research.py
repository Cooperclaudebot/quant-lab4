"""Weekly research: re-validate everything, test new variations in isolation, watch for decay, decide promotions. Every step is recorded."""
import json, os, sys, time, datetime as dt, numpy as np; from multiprocessing import Pool
from . import data as D, store as S, validate as V; from .strategies import *; from .backtest import run
GRID={'tsmom':dict(a=(42,63,84,126,168,210,300),b=(40,60,90,120)),'faber':dict(a=(100,125,150,175,225,250),b=(0,)),'xsmom':dict(a=(63,84,105,147,189,252),b=(3,4,6,8)),'breakout':dict(a=(40,60,80,120,150,200),b=(20,30,40,60)),'quiet':dict(a=(20,30,40,55),b=(.8,.85,.95)),'kama':dict(a=(10,15,30,40),b=(20,40)),'pair_trend':dict(a=(100,150,200,250),b=(63,126,189))}
def make(k,a,b):
    """a new variation, built only from vetted building blocks. The lab never writes or edits its own trading code."""
    return {'tsmom':lambda c:tsmom(c,(a,),b),'faber':lambda c:faber(c,a),'xsmom':lambda c:xsmom(c,a,b),'breakout':lambda c:breakout(c,a,min(b,a//2)),'quiet':lambda c:quiet_break(c,a,a//2,b),'kama':lambda c:kama(c,a,2,b),
     'pair_trend':lambda c:Weights(c,(faber(c,a).W+tsmom(c,(b,)).W)/2,'average and trend agree')}[k]
def ideas(week,seen,n=6):
    g=np.random.default_rng(int(week.replace('W',''))); L=[(k,a,b) for k,v in GRID.items() for a in v['a'] for b in v['b'] if f'{k}|{a}|{b}' not in seen]; return [L[i] for i in sorted(g.choice(len(L),min(n,len(L)),replace=False))] if L else []
def trial(x):
    book,(k,a,b)=x; c=V.ctx(book); s0=int(np.searchsorted(c.days,D.day(V.EVAL[book]))); s=make(k,a,b)(c); L=D.WAIT[book]; q=lambda r:float(r.mean()/r.std()*c.ppy**.5) if r.std()>0 else 0.; f=lambda m:(lambda e:e[1:]/e[:-1]-1)(run(c,s,m,s0,delay=L)[0][s0:]); r=f(1.); return dict(key=f'{k}|{a}|{b}',sharpe=q(r),sharpe2=q(f(2.)),half=[q(r[:len(r)//2]),q(r[len(r)//2:])],maxdd=float((1-np.cumprod(1+r)/np.maximum.accumulate(np.cumprod(1+r))).max()))
def health(E,ppy):
    """is the last half-year unusually bad compared with this strategy's own past?"""
    r=E[1:]/E[:-1]-1; n=ppy//2; m=np.convolve(r,np.ones(n)/n,'valid'); q=float((m[:-n]<m[-1]).mean()) if len(m)>2*n else .5; e=np.cumprod(1+r); return dict(pct=q,recent=float(e[-1]/e[-n]-1),dd=float(1-e[-1]/e.max()),state='deteriorating' if q<.05 else 'watch' if q<.2 else 'normal')
def forward(c,aid):
    e=np.array([x[0] for x in c.execute('select eq from days where acct=? order by day',(aid,))]); n=len(e); late=c.execute('select count(*) from days where acct=? and on_time=0',(aid,)).fetchone()[0]
    r=e[1:]/e[:-1]-1 if n>1 else np.zeros(0); return dict(days=n,late=late,ret=float(e[-1]/1e5-1) if n else 0.,sharpe=float(r.mean()/r.std()*252**.5) if n>20 and r.std()>0 else None)
MINFWD=60
def decide(c,book,res):
    """promotion needs every historical gate AND a forward trial of 60+ on-time days that beats the current champion"""
    ch=S.meta(c,'champion:'+book) or CHAMPION0; base=forward(c,f'{book}:auto'); notes=[]; best=None
    for k,m in res.items():
        if m['status']!='candidate': continue
        f=forward(c,f'{book}:{k}'); ok=f['days']>=MINFWD and f['late']<=.1*f['days'] and f['sharpe'] is not None and base['sharpe'] is not None and f['sharpe']>base['sharpe']; notes.append(dict(id=k,forward=f,ready=ok))
        if ok and (best is None or m['sharpe']>res[best]['sharpe']): best=k
    if best and best!=ch: S.meta(c,'champion:'+book,best); S.change(c,book,'promotion',{'from':ch,'to':best,'gate':res[best]['gate'],'forward':forward(c,f'{book}:{best}')})
    near=sorted((k for k,m in res.items() if m['status'] in('candidate','rejected') and k!=ch),key=lambda k:(sum(not x for x in res[k]['gate'].values()),-res[k]['sharpe']))[:3]; old=S.meta(c,'shadows:'+book)
    run_=[k for k in (old or []) if forward(c,f'{book}:{k}')['days']<MINFWD] ; new=(run_+[k for k in near if k not in run_])[:3]                       # a trial is never cut short
    if old is None or set(new)!=set(old): S.meta(c,'shadows:'+book,new); S.change(c,book,'trial list',{'from':old,'to':new})
    return dict(champion=best or ch,candidates=notes,promoted=best)
def main():
    t=time.time(); c=S.open_db(); 
    if '--offline' not in sys.argv: D.fetch([s for b in D.BOOKS.values() for s in b])
    from .live import SHADOWS
    wk=dt.datetime.now(dt.timezone.utc).strftime('%GW%V'); rep={}
    for b in D.BOOKS:
        if S.meta(c,'shadows:'+b) is None: S.meta(c,'shadows:'+b,SHADOWS[b]); S.change(c,b,'start',{'champion':CHAMPION0,'trials':SHADOWS[b],'note':'Champion carried over from Lab 2.0. It does not pass the 4.0 gate itself.'})
        n0=c.execute('select count(*) from experiments where book=?',(b,)).fetchone()[0]; st=V.study(b,n0)
        for k,m in st['results'].items(): m['health']=health(np.array(m['curve_full']),st['ppy']); del m['curve_full']
        dec=decide(c,b,st['results']); st['decision']=dec; json.dump(st,open(os.path.join(D.ROOT,'state',f'study_{b}.json'),'w')); rep[b]=st
    seen={r[0].split(':',1)[1] for r in c.execute("select key from experiments where book='etf'")}; X=ideas(wk,seen); ch=rep['etf']['results'][rep['etf']['decision']['champion']]; top=max(m['sharpe'] for m in rep['etf']['results'].values())
    with Pool(min(6,os.cpu_count() or 2)) as p: R=p.map(trial,[('etf',x) for x in X])
    for r in R:
        r['week']=wk; r['verdict']='worth a full study' if r['sharpe']>top and min(r['half'])>.5 else 'no improvement'; c.execute('insert or ignore into experiments values(?,?,?,?)',('etf:'+r['key'],time.time(),'etf',json.dumps(r)))
    S.meta(c,'last_research',dict(at=time.time(),week=wk,took=round(time.time()-t,1),new=len(R))); S.log(c,'ok','research finished',f'{len(R)} new ideas, {time.time()-t:.0f}s'); print(wk,'research done in %.0fs'%(time.time()-t),[(r['key'],round(r['sharpe'],2),r['verdict']) for r in R]); print({b:(rep[b]['decision']['champion'],[k for k,m in rep[b]['results'].items() if m['status']=='candidate'],{k:m['health']['state'] for k,m in rep[b]['results'].items() if m['health']['state']!='normal'}) for b in rep}); c.close()
if __name__=='__main__': main()
