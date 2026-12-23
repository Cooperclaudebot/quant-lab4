import sys,os,numpy as np; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lab import data as D; from lab.explain import checks; from lab.strategies import *
if __name__=='__main__':
    d,_=D.fetch(['SPY','QQQ','GLD','NVDA','BTC-USD'],True); n=bad=0
    for s,a0 in d.items():
        days,P=D.panel(d,[s]); c=Ctx(days,P,[s]); a=P[:,:,0].T
        for k in('c1','c2','g1','g3','g5','g7','b1','b3'):
            L=REG[k][0](c).L[:,0]; q=np.all([x[1] for x in checks(k,a,s,None)],0)[210:]; bad+=int((q!=(L[210:]>0)).sum()); n+=len(q)
    print('PASS' if not bad else 'FAIL',f'explanations match signals on {n:,} bars, mismatches {bad}'); sys.exit(bool(bad))
