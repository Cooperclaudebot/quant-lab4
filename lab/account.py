"""One simulated account. THE SAME step() runs in backtests and in daily paper trading, so they cannot drift apart.
Orders are decided on a finished day and fill at the next open. Stops fill at the worse of stop or open, and cost double.
If a day touches both stop and target, the stop is assumed first."""
import math
RISK, CAP, GROSS, BAND = .01, .25, 1.0, .02          # 1% risk per trade, 25% per position, 100% invested, ignore changes under 2%
DAYLOSS, MAXDD = .03, .20
def new(cash=100000.): return dict(cash=cash, start=cash, pos={}, orders=[], peak=cash, eq=cash, last={}, halted=None, pause=False, day=None, dd=0.)
def equity(A): return A['cash']+sum(p['q']*A['last'][s] for s,p in A['pos'].items())
def step(A, day, bar, plan, cost, borrow=0., guard=True, stop_all=None):
    """bar: {sym:(o,h,l,c)} for markets that traded today. plan: decisions made on today's close. Returns events."""
    ev=[]; prev=A['eq']
    def fill(s, dq, px, why, m=1, extra=None):
        p=A['pos'].get(s); c=abs(dq)*px*cost[s]*m; A['cash']-=dq*px+c; r=None
        if p is None: p=A['pos'][s]=dict(q=0.,entry=px,day=day,kind='weight',stage=0,q0=0.,pl=0.,fee=0.,why=why)|(extra or {})
        old=p['q']; p['fee']+=c; p['pl']-=c
        if old==0 or old*dq>0: p['entry']=(abs(old)*p['entry']+abs(dq)*px)/(abs(old)+abs(dq))
        else: p['pl']+=min(abs(dq),abs(old))*(px-p['entry'])*(1 if old>0 else -1)
        p['q']=old+dq; p['q0']=max(p['q0'],abs(p['q'])); closed=abs(p['q'])<=1e-9*max(p['q0'],1e-12)
        ev.append(dict(type='fill',day=day,sym=s,qty=dq,price=px,cost=c,why=why))
        if closed:
            ev.append(dict(type='trade',day=day,sym=s,side='Long' if old>0 else 'Short',opened=p['day'],entry=p['entry'],exit=px,qty=p['q0'],pl=p['pl'],costs=p['fee'],why_in=p['why'],why_out=why,risk=p.get('risk'),ret=p['pl']/max(prev,1e-9))); del A['pos'][s]
    # 1. yesterday's orders fill at today's open
    keep=[]
    for o in A['orders']:
        s=o['sym']
        if s not in bar: 
            if day-o['day']<=7: keep.append(o)
            else: ev.append(dict(type='expired',day=day,sym=s,why='no price for 7 days'))
            continue
        px=bar[s][0]; p=A['pos'].get(s); q=p['q'] if p else 0.
        if o['act']=='close':
            if p: fill(s,-q,px,o['why'])
        elif o['act']=='open':
            if p and q*o['qty']<0: fill(s,-q,px,'reversed'); p=None
            if not p:
                x=dict(kind=o['kind'],stop=px-math.copysign(o['dist'],o['qty']),dist=o['dist'],risk=abs(o['qty'])*o['dist'],plan=o['plan']); fill(s,o['qty'],px,o['why'],extra=x)
        elif o['act']=='adjust':
            t=o['qty']
            if p and q*t<0: fill(s,-q,px,'reversed'); q=0.
            if abs(t-q)>1e-12: fill(s,t-q,px,o['why'])
    A['orders']=keep
    # 2. stops and targets inside today's range
    for s in list(A['pos']):
        p=A['pos'][s]
        if s in bar and p.get('stop') is not None:
            o,h,l,c=bar[s]; g=1 if p['q']>0 else -1
            if (o-p['stop'])*g<=0: fill(s,-p['q'],o,'stop, gapped through',2)
            elif ((l if g>0 else h)-p['stop'])*g<=0: fill(s,-p['q'],p['stop'],'stop' if p['stage']==0 else 'protected stop',2)
            elif p.get('plan'):
                for k in (1,2,3):
                    if s in A['pos'] and p['stage']==k-1:
                        tp=p['entry']+g*k*p['dist']
                        if ((h if g>0 else l)-tp)*g>=0: p['stage']=k; fill(s,-p['q'] if k==3 else -g*p['q0']/3,o if (o-tp)*g>0 else tp,f'target {k}')
                if s in A['pos'] and p['stage']>=1: p['stop']=max(p['stop'],p['entry']) if g>0 else min(p['stop'],p['entry'])
    # 3. value the account
    for s,b in bar.items(): A['last'][s]=b[3]
    if borrow: A['cash']-=sum(-p['q']*A['last'][s] for s,p in A['pos'].items() if p['q']<0)*borrow/252
    E=equity(A); A['eq']=E; A['peak']=max(A['peak'],E); A['dd']=1-E/A['peak']; A['day']=day; A['pause']=False
    # 4. risk limits
    if guard:
        if E/prev-1<=-DAYLOSS: A['pause']=True; ev.append(dict(type='risk',day=day,sym='',why=f'daily loss {E/prev-1:.1%}: no new trades today'))
        if A['dd']>=MAXDD and not A['halted']: A['halted']=f'drawdown {A["dd"]:.1%}'; ev.append(dict(type='risk',day=day,sym='',why=f'drawdown {A["dd"]:.1%}: closing everything and halting'))
        if stop_all and not A['halted']: A['halted']=stop_all; ev.append(dict(type='risk',day=day,sym='',why='emergency stop: '+stop_all))
        if A['halted']:
            A['orders']=[dict(sym=s,act='close',day=day,why='halted') for s in A['pos']]; return ev
    # 5. new decisions become orders for the next open
    waiting={o['sym'] for o in A['orders']}; gross=sum(abs(p['q'])*A['last'][s] for s,p in A['pos'].items())
    def order(**o): A['orders'].append(dict(day=day,**o)); ev.append(dict(type='order',day=day,sym=o['sym'],why=o['why'],act=o['act'],qty=o.get('qty')))
    if plan is None: return ev
    if 'w' in plan:                                                                                    # portfolio strategies: move to target weights
        for s,w in plan['w'].items():
            if s in waiting or s not in A['last']: continue
            q=A['pos'][s]['q'] if s in A['pos'] else 0.; now=q*A['last'][s]/E; w=max(-CAP,min(CAP,w)) if plan.get('cap',True) else w
            if abs(w-now)>=BAND or (w==0 and q!=0):
                if A['pause'] and abs(w)>abs(now): continue
                order(sym=s,act='close' if w==0 else 'adjust',qty=w*E/A['last'][s],why=plan['why'].get(s,'rebalance'))
    else:                                                                                              # signal strategies: entries, exits, stops
        for s,e in plan['sig'].items():
            p=A['pos'].get(s)
            if s in waiting: continue
            if p:
                g=1 if p['q']>0 else -1
                if (not p.get('plan') and p['kind']==1) or (p.get('plan') and p['stage']>=2): t=A['last'][s]-g*3*e['atr']; p['stop']=max(p['stop'],t) if g>0 else min(p['stop'],t)
                flip=(e['short'] if g>0 else e['long'])
                if flip or (not p.get('plan') and (e['xl'] if g>0 else e['xs'])): order(sym=s,act='close',why='exit signal'); gross-=abs(p['q'])*A['last'][s]
                elif e.get('quarantine'): pass
                continue
            k=e['long'] or -e['short']
            if not k or A['pause'] or e.get('quarantine') or not e['dist']>0: continue
            val=min(RISK*E/e['dist']*A['last'][s],CAP*E,max(0.,GROSS*E-gross))
            if val<.005*E: ev.append(dict(type='skip',day=day,sym=s,why='already fully invested')); continue
            gross+=val; order(sym=s,act='open',qty=math.copysign(val/A['last'][s],k),dist=e['dist'],kind=abs(k),plan=plan['targets'],why=e['why'])
    return ev
def rescale(A, s, f):
    """a new dividend or split changed past prices by factor f: change the holding to match, so its value stays the same"""
    if s in A['pos']:
        p=A['pos'][s]; p['q']/=f; p['q0']/=f; p['entry']*=f
        for k in('stop','dist'):
            if p.get(k) is not None: p[k]*=f
    for o in A['orders']:
        if o['sym']==s and o.get('qty'): o['qty']/=f
        if o['sym']==s and o.get('dist'): o['dist']*=f
    if s in A['last']: A['last'][s]*=f
