"""Writes everything the dashboard shows. Every number comes from the database, a study file or downloaded prices."""
import json, os, sys, time, shutil, numpy as np; from multiprocessing import Pool
from . import data as D, store as S, account as AC, live as L; from .strategies import *; from .explain import checks, measure; from .backtest import run; from .validate import context, GATE
OUT=os.path.join(D.ROOT,'site','data'); SPAN=500
def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,np.ndarray): x=x.tolist()
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,(np.bool_,)): return bool(x)
    if isinstance(x,(float,np.floating)): return None if not np.isfinite(x) else float(('%.6g' if abs(x)<1e6 else '%.11g')%x)
    if isinstance(x,np.integer): return int(x)
    return x
def dump(n,x): f=os.path.join(OUT,n); json.dump(clean(x),open(f+'.tmp','w'),separators=(',',':')); os.replace(f+'.tmp',f)
_X={}
def overlay(a):
    """hypothetical trades of one strategy over the last two years, plus today's decision for each market"""
    b,k=a
    if b not in _X: _X[b]=context(b)
    c=_X[b]; s=REG[k][0](c); i=c.T-1; w=D.WAIT[b]; s0=max(260,c.T-SPAN); e,ev,A=run(c,s,1.,s0,delay=w); T={}
    for x in ev:
        if x['type']=='trade': dist=x['risk']/x['qty'] if x.get('risk') else None; T.setdefault(x['sym'],[]).append([x['opened'],x['entry'],x['day'],x['exit'],1 if x['side']=='Long' else -1,x['pl'],x['why_out'],dist])
    for m,p in A['pos'].items(): T.setdefault(m,[]).append([p['day'],p['entry'],None,None,1 if p['q']>0 else -1,None,'still open',p.get('dist')])
    pl=s.plan(i); now={}
    for j,m in enumerate(c.syms):
        held=m in A['pos']; ck=None
        if 'sig' in pl:
            z=pl['sig'].get(m); q=c.ok[:,j]; 
            if z is None or not c.ok[i,j]: now[m]=dict(state='no data',held=held); continue
            ck=checks(k,c.P[:,q,j].T,m); st='buy signal' if z['long'] else 'exit signal' if z['xl'] and held else 'holding' if held else 'no signal'
            now[m]=dict(state=st,held=held,checks=ck,dist=z['dist'],targets=bool(pl['targets']))
        else: wt=pl['w'].get(m,0.); now[m]=dict(state='in' if wt>1e-6 else 'short' if wt<-1e-6 else 'out',weight=wt,held=held,checks=[(REG[k][3],abs(wt)>1e-6,measure(k,c,i,j))])
    cal=None
    if k=='ml_logit':                                                               # is the model's probability honest? out-of-sample only
        q=~np.isnan(s.prob)&~np.isnan(s.label); q[c.T-22:]=False; q[np.arange(c.T)%21!=0]=False; p,y=s.prob[q],s.label[q]
        if len(p)>200: ed=np.quantile(p,np.linspace(0,1,7)); g=np.clip(np.searchsorted(ed,p)-1,0,5); cal=dict(n=len(p),base=y.mean(),brier=((p-y)**2).mean(),brier0=((y.mean()-y)**2).mean(),bins=[[p[g==u].mean(),y[g==u].mean(),int((g==u).sum())] for u in range(6) if (g==u).any()])
    return b,k,T,now,cal
def scan(m,a):
    c,h,l,v=a[:,4],a[:,2],a[:,3],a[:,5]; A=rma(tr(h,l,c),14); s50,s200=sma(c,50),sma(c,200); r=np.diff(np.log(c)); ppy=365 if D.KIND[m]=='Crypto' else 252; v20=r[-20:].std()*ppy**.5; vy=r[-252:].std()*ppy**.5; up=int(c[-1]>s50[-1])+int(s50[-1]>s200[-1])+int(c[-1]>s200[-1]); f=lambda n:c[-1]/c[-1-n]-1
    return dict(sym=m,name=D.NAMES[m],kind=D.KIND[m],last=c[-1],day=int(a[-1,0]),d1=f(1),d20=f(20),d252=f(252) if len(c)>252 else None,vol=v20,volratio=v20/vy,atr=A[-1]/c[-1],adv=float(np.median((c*v)[-20:])*(1 if D.KIND[m]!='Futures' else np.nan)),dd=1-c[-1]/c[-252:].max(),rsi=rsi(c)[-1],trend=int(up),regime=('Rising' if up==3 else 'Falling' if up==0 else 'Mixed')+(', wild' if v20>1.25*vy else ', calm' if v20<.8*vy else ''))
def analyst(c,acc,ST,SC,health):
    """rule-based notes. 'fact' = measured here. 'idea' = an untested guess to check later."""
    N=[]; f=lambda t,kind,x:N.append(dict(topic=t,kind=kind,text=x)); p=lambda x:f'{x:+.1%}'
    e=[s for s in SC if s['kind']=='ETF']; up=sum(s['trend']==3 for s in e); spy=next(s for s in SC if s['sym']=='SPY'); f('Market','fact',f"{up} of {len(e)} ETFs are in a full uptrend. SPY moved {p(spy['d20'])} in 20 days and is {spy['dd']:.1%} below its one-year high. Its volatility is {spy['volratio']:.2f} times its yearly level.")
    b=sorted(e,key=lambda s:-(s['d20'] or 0)); f('Market','fact','Strongest over 20 days: '+', '.join(f"{s['name']} {p(s['d20'])}" for s in b[:3])+'. Weakest: '+', '.join(f"{s['name']} {p(s['d20'])}" for s in b[-3:])+'.')
    for bk,s in ST.items():
        R=[m for m in s['results'].values() if m['status']!='benchmark']; t=max(R,key=lambda m:m['sharpe']); h=s['results']['hold']; ok=[m['name'] for m in R if m['status']=='candidate']; f('Strategies','fact',f"{BOOK[bk]}: best past result is {t['name']} (Sharpe {t['sharpe']:.2f}) against {h['sharpe']:.2f} for simply holding. "+(f"Passed every gate: {', '.join(ok)}." if ok else f"No algorithm passed every gate, so none is trusted yet."))
        w=[m['name'] for m in R if m.get('health',{}).get('state')=='deteriorating']
        if w: f('Strategies','fact',f"{BOOK[bk]}: in the worst 5% of their own history over the last half-year: {', '.join(w)}.")
    ex=ST['etf']['results']; wt=sorted((m for m in ex.values() if m['status']!='benchmark'),key=lambda m:m['regimes']['Bear'] or 0)
    f('Strategies','fact',f"In past ETF bear markets {wt[-1]['name']} did best ({p(wt[-1]['regimes']['Bear'])} a year) and {wt[0]['name']} did worst ({p(wt[0]['regimes']['Bear'])}).")
    tr_=[json.loads(r[0])|dict(acct=r[1]) for r in c.execute("select body,acct from events where type='trade' order by id desc limit 200")]; au=[t for t in tr_ if t['acct'].endswith(':auto')]; ls=[t for t in au if t['pl']<0]
    if not au: f('Trades','fact','The automatic traders have not closed a paper trade yet. There is nothing to learn from until they do.')
    else:
        f('Trades','fact',f"{len(au)} recent closed paper trades, {len(ls)} of them losses, {sum(t['costs'] for t in au):,.0f} dollars in costs.")
        if ls: g={}; [g.__setitem__(t['why_out'],g.get(t['why_out'],0)+t['pl']) for t in ls]; f('Losses','fact','Losses by exit: '+', '.join(f'{k} {v:,.0f}' for k,v in sorted(g.items(),key=lambda x:x[1]))+' dollars.')
    n=max([a['days'] for a in acc] or [0]); f('Learning','fact',f"The longest paper record is {n} day{'s' if n!=1 else ''}. A challenger needs 60 on-time days before it can replace a champion.")
    f('Next tests','idea','Breakouts that start in quiet markets looked better in Lab 2.0, but the ETF test here did not confirm it. It may only hold in crypto and single stocks.'); f('Next tests','idea','Averaging several trend speeds may be steadier than picking one. The ensemble trial will show whether that is true on new data.')
    return N
BOOK={'etf':'ETFs','crypto':'Crypto','stocks':'Stocks'}
def main(c=None,prices=None):
    os.makedirs(OUT,exist_ok=True); own=c is None; c=c or S.open_db(); t=time.time(); prices=prices or D.fetch(list(D.NAMES),True)[0]; ST={b:json.load(open(os.path.join(D.ROOT,'state',f'study_{b}.json'))) for b in D.BOOKS}
    J=[(b,k) for b in D.BOOKS for k in REG]
    with Pool(min(6,os.cpu_count() or 2)) as p: H=p.apply_async(D.fetch_hourly,(list(D.NAMES),)) if False else None; R=p.map(overlay,J,chunksize=3)
    hr=D.fetch_hourly(list(D.NAMES)) if '--offline' not in sys.argv else {}; OV={}; cal={}
    for b,k,T,now,q in R:
        if q: cal[b]=q
        for m in D.BOOKS[b]: OV.setdefault(m,{})[k]=dict(trades=T.get(m,[]),now=now.get(m))
    SC=[scan(m,a) for m,a in prices.items() if len(a)>260]
    for s in SC:
        o=OV.get(s['sym']); ks=[k for k in REG if k not in BENCH]; s['votes']=sum(bool(o[k]['now'] and o[k]['now'].get('held')) for k in ks) if o else None; s['of']=len(ks) if o else None; s['signals']=[k for k in ks if o and o[k]['now'] and o[k]['now']['state']=='buy signal']; s['bad']=D.check(prices[s['sym']],s['kind'])
    for m,a in prices.items():
        dump(f"m_{m.replace('=','_')}.json",dict(sym=m,name=D.NAMES[m],kind=D.KIND[m],source='Yahoo Finance, delayed, adjusted for splits and dividends',got=time.time(),day=a[-900:],hour=hr[m][-420:] if m in hr else None,strat=OV.get(m)))
    acc=[]
    for r in c.execute('select * from accounts').fetchall():
        A=json.loads(r['state']); d=c.execute('select day,eq,dd,on_time from days where acct=? order by day',(r['id'],)).fetchall(); acc.append(dict(id=r['id'],book=r['book'],strat=r['strat'],name=REG[r['strat']][1],role=r['role'],started=r['started'],days=len(d),late=sum(not x['on_time'] for x in d),eq=A['eq'],start=A['start'],dd=A['dd'],halted=A['halted'],paused=A['pause'],day=A['day'],curve=[[x['day'],x['eq']] for x in d],pos=[dict(sym=s,qty=p['q'],entry=p['entry'],last=A['last'][s],value=p['q']*A['last'][s],opl=p['q']*(A['last'][s]-p['entry']),stop=p.get('stop'),stage=p.get('stage'),day=p['day'],why=p['why'],dist=p.get('dist'),plan=p.get('plan')) for s,p in A['pos'].items()],orders=[dict(sym=o['sym'],act=o['act'],qty=o.get('qty'),day=o['day'],why=o['why']) for o in A['orders']]))
    ev=[dict(acct=r['acct'],day=r['day'],type=r['type'],on_time=r['on_time'],**{k:v for k,v in json.loads(r['body']).items() if k not in('type','day')}) for r in c.execute("select * from events where type in('trade','risk','skip','expired') or (type in('fill','order') and acct like '%:auto') order by id desc limit 600")]
    for s in ST.values():
        for m in s['results'].values(): m['curve']=m['curve'][:270]
    HL=[dict(r) for r in c.execute('select at,level,what,body from health order by id desc limit 120')]
    dump('main.json',dict(made=time.time(),last_run=S.meta(c,'last_run'),last_research=S.meta(c,'last_research'),accounts=acc,events=ev,scan=SC,studies=ST,calibration=cal,reg={k:dict(name=v[1],family=v[2],idea=v[3],works=v[4],fails=v[5],source=v[6]) for k,v in REG.items()},gate=GATE,changes=[dict(at=r['at'],book=r['book'],kind=r['kind'],body=json.loads(r['body'])) for r in c.execute('select * from changes order by id desc limit 200')],experiments=[json.loads(r['body'])|dict(at=r['at']) for r in c.execute('select * from experiments order by at desc limit 200')],health=HL,notes=analyst(c,acc,ST,SC,HL),limits=dict(risk=AC.RISK,cap=AC.CAP,gross=AC.GROSS,dayloss=AC.DAYLOSS,maxdd=AC.MAXDD),stop=os.path.exists(L.STOPFILE),costs=D.COST,kinds=D.KIND,names=D.NAMES,gaps={k:v for k,v in D.GAPS.items() if v},backtest_span=SPAN))
    print('dashboard data written in %.0fs'%(time.time()-t)); 
    if own: c.close()
if __name__=='__main__': main()
