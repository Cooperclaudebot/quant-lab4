"""Download daily history from Yahoo Finance, adjust for splits and dividends, and report data quality."""
import json, os, subprocess, urllib.parse, datetime as dt, numpy as np
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__))
U = {'SPY':'Index ETF','QQQ':'Index ETF','IWM':'Index ETF','EFA':'Index ETF','TLT':'Bond ETF',
     'AAPL':'Stock','XOM':'Stock','KO':'Stock','INTC':'Stock','GE':'Stock','C':'Stock',
     'EURUSD=X':'Currency','USDJPY=X':'Currency','GBPUSD=X':'Currency','AUDUSD=X':'Currency',
     'GLD':'Commodity','SLV':'Commodity','USO':'Commodity','DBA':'Commodity','BTC-USD':'Crypto'}
def get(s):
    u = f'https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(s)}?period1=946684800&period2={int(dt.datetime.now().timestamp())}&interval=1d'
    r = json.loads(subprocess.run(['curl','-sf','-m','40','--retry','2','-A','Mozilla/5.0',u],capture_output=True,check=True).stdout)['chart']['result'][0]
    q = r['indicators']['quote'][0]; adj = r['indicators']['adjclose'][0]['adjclose']; rows = []; bad = 0; off = r['meta'].get('gmtoffset', 0)
    for t,o,h,l,c,v,a in zip(r['timestamp'], q['open'], q['high'], q['low'], q['close'], q['volume'], adj):
        if None in (o,h,l,c,a) or min(o,h,l,c) <= 0: bad += 1; continue
        k = a/c; d = (dt.datetime(1970,1,1)+dt.timedelta(seconds=t+off)).toordinal()
        fix = h < max(o,c)-1e-9 or l > min(o,c)+1e-9; bad += fix
        rows.append((d, o*k, max(o,h,c)*k, min(o,l,c)*k, c*k, v or 0))
    a = np.array(rows, float); a = a[np.r_[np.diff(a[:,0]) > 0, True]]
    a = a[a[:,0] < dt.date.today().toordinal()]                      # finished days only
    return s, a, bad
if __name__ == '__main__':
    with ThreadPoolExecutor(5) as ex:
        for s, a, bad in ex.map(get, U):
            np.save(f'{H}/data/{s}.npy', a); r = np.diff(np.log(a[:,4])); i = int(np.argmax(abs(r)))
            print(f'{s:9} {len(a):5} bars {dt.date.fromordinal(int(a[0,0]))} to {dt.date.fromordinal(int(a[-1,0]))} repaired/dropped={bad:3} flat bars={int((a[:,2]==a[:,3]).sum()):3} open==prevclose={np.mean(np.isclose(a[1:,1],a[:-1,4]))*100:3.0f}% no-volume={np.mean(a[:,5]==0)*100:3.0f}% biggest day={100*(np.exp(r[i])-1):+.0f}% on {dt.date.fromordinal(int(a[i+1,0]))} maxgap={int(np.diff(a[:,0]).max())}d')
