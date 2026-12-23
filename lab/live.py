"""The autonomous paper trader. Safe to run as often as you like: each account handles each day exactly once.
python -m lab.live            normal run          python -m lab.live stop / resume      emergency stop and restart"""
import json, os, sys, time, fcntl, traceback, numpy as np
from . import data as D, account as AC, store as S; from .strategies import REG, Ctx, CHAMPION0; from .validate import START
SHADOWS={'etf':['tsmom','faber','ensemble'],'crypto':['g1','kama','c1'],'stocks':['voltarget','g3','c1']}       # fewest failed gates; they get a forward trial, but are never promoted without passing every gate
STOPFILE=os.path.join(D.ROOT,'STOP')
def roster(c,book):
    ch=S.meta(c,'champion:'+book) or CHAMPION0; sh=S.meta(c,'shadows:'+book) or SHADOWS[book]; return [(f'{book}:auto',ch,'automatic trader')]+[(f'{book}:{k}',k,'challenger trial') for k in sh if k!=ch]+[(f'{book}:hold','hold','benchmark')]
def pending_gap(book,last):
    """a session the source lists but has no prices for, newer than what we have processed"""
    n={}; 
    for s in D.BOOKS[book]:
        for g in D.GAPS.get(s,[]): n[g]=n.get(g,0)+1
    return sorted(g for g,k in n.items() if g>last and k>=len(D.BOOKS[book])/2)
def process(c,book,prices,now=None,strats=None,crash=None,start_on_time=True):
    """brings every account in a book up to date"""
    now=now or time.time(); syms=[s for s in D.BOOKS[book]]; have=[s for s in syms if s in prices]; out=[]
    if len(have)<.8*len(syms): S.log(c,'error','data outage',f'{book}: only {len(have)} of {len(syms)} markets answered. No decisions made.'); return ['outage']
    days,P=D.panel(prices,syms,D.day(START[book])); X=Ctx(days,P,syms); bad={s:p for s in have if (p:=D.check(prices[s],D.KIND[s]))}
    for s,p in bad.items(): S.log(c,'warning','market quarantined',f'{s}: {"; ".join(p)}')
    fresh=[s for s in have if prices[s][-1,0]==days[-1]]; cost={s:D.COST[D.KIND[s]] for s in syms}; built={}
    stop='emergency stop switch is on' if os.path.exists(STOPFILE) else None
    for aid,k,role in (strats or roster(c,book)):
        if k not in built: built[k]=REG[k][0](X)
        st=built[k]; row=c.execute('select * from accounts where id=?',(aid,)).fetchone(); A=json.loads(row['state']) if row else AC.new()
        if row and row['strat']!=k: A['queue']=None; A['orders']=[dict(sym=s,act='close',day=A['day'],why='strategy changed') for s in A['pos']]
        last=A['day'] if A['day'] is not None else None; todo=[i for i in range(len(days)) if last is not None and days[i]>last]
        if last is None:
            i=len(days)-1
            if start_on_time and now>=D.fill_time(int(days[i]),book): out.append((aid,'waiting for the next on-time day')); continue
            todo=[i]
        gap=pending_gap(book,last if last is not None else int(days[-1])); gap=[g for g in gap if last is not None and any(days[i]>g for i in todo)]
        if gap and now-gap[0]*86400<4*86400: S.log(c,'warning','waiting for missing prices',f'{aid}: no prices yet for {D.date(gap[0])}'); todo=[i for i in todo if days[i]<gap[0]]
        if last is not None:                                                         # dividends and splits since the last run
            j0=int(np.searchsorted(days,last))
            for s in set(A['pos'])|{o['sym'] for o in A['orders']}:
                m=syms.index(s); new=P[4,j0,m] if j0<len(days) and days[j0]==last else np.nan; old=A['last'].get(s)
                if old and new==new and abs(new/old-1)>1e-5: AC.rescale(A,s,new/old); S.log(c,'info','price adjusted',f'{aid} {s} x{new/old:.5f} (dividend or split)')
        for i in todo:
            d=int(days[i]); b={syms[j]:tuple(float(v) for v in P[1:5,i,j]) for j in np.flatnonzero(X.ok[i])}; latest=i==len(days)-1
            if latest and len(fresh)<.6*len(have): S.log(c,'warning','partial data',f'{aid}: only {len(fresh)} markets have {D.date(d)}. Waiting.'); break
            plan=st.plan(i)
            if latest and bad:
                if 'w' in plan: plan['w']={s:w for s,w in plan['w'].items() if s not in bad}
                else:
                    for s in bad:
                        if s in plan['sig']: plan['sig'][s]['quarantine']=True
            ot=int(now<D.fill_time(d,book)); plan['ok']=ot; use=plan
            if D.WAIT[book]: use=A.get('queue'); A['queue']=plan
            was=A.get('ot',1)
            ev=AC.step(A,d,b,use,cost,D.BORROW,guard=True,stop_all=stop if latest else None); A['ot']=ot if not D.WAIT[book] else (use or {}).get('ok',1)
            c.execute('begin immediate')
            try:
                if c.execute('select 1 from days where acct=? and day=?',(aid,d)).fetchone(): raise RuntimeError(f'{aid} already handled {D.date(d)}')
                c.execute('insert into days values(?,?,?,?,?,?)',(aid,d,A['eq'],A['dd'],now,ot))
                for e in ev: c.execute('insert into events(acct,day,type,sym,body,on_time) values(?,?,?,?,?,?)',(aid,d,e['type'],e.get('sym',''),json.dumps(e),was if e['type'] in('fill','trade') else ot))
                if crash and crash==(aid,d): raise KeyboardInterrupt('simulated crash')
                c.execute('insert into accounts values(?,?,?,?,?,?,?) on conflict(id) do update set strat=excluded.strat,role=excluded.role,state=excluded.state,updated=excluded.updated',(aid,book,k,role,d,json.dumps(A),now)); c.execute('commit')
            except BaseException: c.execute('rollback'); raise
            out.append((aid,D.date(d)))
            for e in ev:
                if e['type']=='risk': S.log(c,'warning','risk limit',f"{aid}: {e['why']}")
    return out
def main():
    if len(sys.argv)>1 and sys.argv[1]=='stop': open(STOPFILE,'w').write('stopped by user'); print('Emergency stop is ON. The next run closes every paper position.'); return
    c=S.open_db()
    if len(sys.argv)>1 and sys.argv[1]=='resume':
        if os.path.exists(STOPFILE): os.remove(STOPFILE)
        for r in c.execute('select id,state from accounts').fetchall():
            A=json.loads(r['state']); 
            if A['halted']: A['halted']=None; A['peak']=A['eq']; A['dd']=0; c.execute('update accounts set state=? where id=?',(json.dumps(A),r['id']))
        S.change(c,'all','resume',{'note':'restarted by user'}); print('Resumed.'); return
    lk=open(os.path.join(D.ROOT,'state','.lock'),'w')
    try: fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError: print('Another run is active.'); return
    if c.execute('pragma integrity_check').fetchone()[0]!='ok': print('The record is damaged. Restore state/lab.db from a backup. Nothing was traded.'); sys.exit(2)
    t=time.time(); prices,err=D.fetch(list(D.NAMES)); fail=0
    for s,e in err.items(): S.log(c,'warning','no data',f'{s}: {e}')
    for b in D.BOOKS:
        try: r=process(c,b,prices); fail|=r==['outage']; print(b,r)
        except Exception as e: fail=1; S.log(c,'error','book failed',f'{b}: {e}'); traceback.print_exc()
    S.meta(c,'last_run',dict(at=time.time(),took=round(time.time()-t,1),ok=not fail,markets=len(prices),failed=list(err),where=os.environ.get('GITHUB_ACTIONS') and 'cloud' or 'this Mac')); S.log(c,'error' if fail else 'ok','run finished',f'{len(prices)} markets, {time.time()-t:.0f}s')
    from . import export
    try: export.main(c,prices)
    except Exception as e: fail=1; S.log(c,'error','dashboard export failed',e); traceback.print_exc()
    c.execute('vacuum'); old=[r['id'] for r in c.execute('select id,max(day) d from accounts join days on acct=id group by id') if time.time()/86400-r['d']>6]
    if old: fail=1; S.log(c,'error','stale accounts',', '.join(old)); print('ALERT: no new trading day for 6 days:',old)
    if not os.environ.get('GITHUB_ACTIONS'):                                      # local backups; in the cloud every run is saved in the git history
        b=os.path.join(D.ROOT,'state','backups'); os.makedirs(b,exist_ok=True); k=S.sqlite3.connect(os.path.join(b,time.strftime('lab_%Y-%m-%d.db',time.gmtime()))); c.backup(k); k.close(); [os.remove(os.path.join(b,f)) for f in sorted(x for x in os.listdir(b) if x.startswith('lab_20'))[:-30]]
    c.close(); sys.exit(fail)
if __name__=='__main__': main()
