"""Prices for 25 markets: daily (all history), hourly (~2 years), 15 and 5 minute (~60 days). Edit MARKETS to add more."""
import json, os, subprocess, urllib.parse, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__))
MARKETS = {**{s:'ETF' for s in ('SPY','QQQ','IWM','DIA')}, **{s:'Stock' for s in ('NVDA','AMD','AAPL','MSFT','TSLA','AMZN','META','GOOGL')},
  **{s+'-USD':'Crypto' for s in ('BTC','ETH','SOL','XRP')}, **{s+'=X':'Forex' for s in ('EURUSD','GBPUSD','USDJPY','AUDUSD')}, **{s+'=F':'Futures' for s in ('ES','NQ','YM','GC','CL')}}
FEEDS = {'1D':('1d','period1=946684800&period2=%d'%time.time()),'1H':('60m','range=730d'),'15m':('15m','range=60d'),'5m':('5m','range=60d')}
def get(job):
    s, tf = job; iv, rg = FEEDS[tf]; u = f'https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(s)}?{rg}&interval={iv}&includePrePost=false'
    try:
        r = json.loads(subprocess.run(['curl','-sf','-m','40','--retry','2','-A','Mozilla/5.0',u],capture_output=True,check=True).stdout)['chart']['result'][0]
        q = r['indicators']['quote'][0]; ad = r['indicators'].get('adjclose',[{}])[0].get('adjclose') or q['close']; rows=[]; bad=0; now=time.time()
        for t,o,h,l,c,v,x in zip(r['timestamp'],q['open'],q['high'],q['low'],q['close'],q['volume'],ad):
            if None in (o,h,l,c,x) or min(o,h,l,c)<=0: bad+=1; continue
            k=x/c; rows.append((t,o*k,max(o,h,c)*k,min(o,l,c)*k,c*k,v or 0))
        a=np.array(rows,float); a=a[np.r_[np.diff(a[:,0])>0,True]]; a=a[:-1]                # last bar may be unfinished
        np.save(f'{H}/data2/{s}_{tf}.npy',a); return s,tf,len(a),bad,np.mean(a[:,5]==0)*100,np.ptp(a[:,0])/86400
    except Exception as e: return s,tf,0,str(e)[:60],0,0
if __name__=='__main__':
    with ThreadPoolExecutor(6) as ex: R=list(ex.map(get,[(s,t) for s in MARKETS for t in FEEDS]))
    for s in MARKETS: print(f'{s:10}'+'  '.join(f"{t}: {n:5} bars {d:5.0f}d gaps {b} novol {z:.0f}%" for (x,t,n,b,z,d) in R if x==s))
