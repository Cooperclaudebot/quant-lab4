"""Market data: download, check, cache. Source: Yahoo Finance (free, delayed, unofficial). Nothing is ever filled in or invented."""
import json, os, subprocess, time, urllib.parse, datetime as dt, numpy as np
from concurrent.futures import ThreadPoolExecutor
GAPS = {}      # sessions the source lists but has no price for
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CACHE = os.path.join(ROOT,'cache'); os.makedirs(CACHE,exist_ok=True)
ETF = {'SPY':'US large companies','QQQ':'Nasdaq 100','IWM':'US small companies','DIA':'Dow 30','EFA':'Developed markets','EEM':'Emerging markets','VNQ':'US real estate','XLK':'Technology','XLF':'Banks','XLE':'Energy','XLV':'Health care','XLI':'Industrials','XLP':'Staples','XLU':'Utilities','XLY':'Consumer','XLB':'Materials','TLT':'Long US bonds','IEF':'Medium US bonds','LQD':'Company bonds','HYG':'High-yield bonds','GLD':'Gold','SLV':'Silver','USO':'Oil','DBC':'Commodities','UUP':'US dollar'}
CRYPTO = {'BTC-USD':'Bitcoin','ETH-USD':'Ethereum','SOL-USD':'Solana','XRP-USD':'XRP'}
STOCK = {'NVDA':'Nvidia','AMD':'AMD','AAPL':'Apple','MSFT':'Microsoft','TSLA':'Tesla','AMZN':'Amazon','META':'Meta','GOOGL':'Alphabet'}
FUT = {'ES=F':'S&P 500 futures','NQ=F':'Nasdaq futures','YM=F':'Dow futures','GC=F':'Gold futures','CL=F':'Oil futures'}
NAMES = {**ETF,**CRYPTO,**STOCK,**FUT}
KIND = {**{s:'ETF' for s in ETF},**{s:'Crypto' for s in CRYPTO},**{s:'Stock' for s in STOCK},**{s:'Futures' for s in FUT}}
BOOKS = {'etf':list(ETF),'crypto':list(CRYPTO),'stocks':list(STOCK)}          # futures are scanned only: joined contracts leave false jumps
COST = {'ETF':.0003,'Stock':.0004,'Crypto':.0015,'Futures':.0002}              # ASSUMED per side: fee + half spread + slippage at the open
WAIT = {'etf':0,'crypto':1,'stocks':0}      # crypto never closes, so its orders wait one more full day to be honest about timing
BORROW = .01                                                                  # ASSUMED yearly cost of holding shorts
def _get(s, q):
    for i,h in enumerate(('query1','query2','query1')):
        r = subprocess.run(['curl','-sf','-m','30','-A','Mozilla/5.0',f'https://{h}.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(s)}?{q}'],capture_output=True)
        if r.returncode==0:
            try: return json.loads(r.stdout)['chart']['result'][0]
            except Exception: pass
        time.sleep(1+2*i)
    raise RuntimeError('no answer from the data source')
def parse(j, kind, daily=True, now=None, gaps=None):
    """rows [day or unix time, open, high, low, close, volume], adjusted for splits and dividends. The unfinished bar is dropped."""
    now = now or time.time(); q = j['indicators']['quote'][0]; ad = (j['indicators'].get('adjclose') or [{}])[0].get('adjclose') or q['close']; off = j['meta'].get('gmtoffset',0); out=[]
    for t,o,h,l,c,v,a in zip(j.get('timestamp',[]),q['open'],q['high'],q['low'],q['close'],q['volume'],ad):
        if None in (o,h,l,c,a) or min(o,h,l,c)<=0:
            if gaps is not None and now>=done_at((t+off)//86400,kind): gaps.append(int((t+off)//86400))
            continue
        k=a/c; row=[(t+off)//86400 if daily else t,o*k,max(o,h,c)*k,min(o,l,c)*k,c*k,v or 0]
        if daily and now < done_at(int(row[0]),kind): continue
        if daily and out and out[-1][0]==row[0]: out[-1]=row
        else: out.append(row)
    return np.array(out,float).reshape(-1,6)
def done_at(day, kind):
    """unix time after which that day's bar is final: midnight UTC for crypto, 22:30 UTC (after any US close) for the rest"""
    return (day+1)*86400+600 if kind=='Crypto' else day*86400+81000
def fill_time(day, book):
    """earliest moment an order decided on `day` can fill: next morning, or for crypto the midnight after next"""
    return (day+2)*86400 if WAIT[book] else (day+1)*86400+48600
def check(a, kind):
    """problems that make a series unsafe to trade today"""
    p=[]
    if len(a)<300: return ['less than 300 days of history']
    if (np.diff(a[:,0])<=0).any(): p.append('dates out of order')
    r=abs(a[-1,4]/a[-2,4]-1); s=np.std(np.diff(np.log(a[-120:-1,4])))
    if r>max(.12,12*s): p.append(f'suspicious {r:.0%} jump on the last bar')
    if (a[-5:,2]==a[-5:,3]).all(): p.append('price has not moved for 5 days')
    return p
def fetch(syms, offline=False):
    """returns ({symbol: rows}, {symbol: problem})"""
    def one(s):
        f=f'{CACHE}/{s}_1D.npy'
        if offline: return s,np.load(f),None
        g=[]
        try: a=parse(_get(s,'period1=946684800&period2=%d&interval=1d'%(time.time()+86400)),KIND[s],gaps=g); GAPS[s]=[x for x in g if x>time.time()//86400-15]; assert len(a)>50; np.save(f,a); return s,a,None
        except Exception as e: return s,None,str(e)[:120]
    with ThreadPoolExecutor(4) as ex: R=list(ex.map(one,syms))
    return {s:a for s,a,e in R if a is not None},{s:e for s,a,e in R if e}
def fetch_hourly(syms):
    def one(s):
        try: return s,parse(_get(s,'range=60d&interval=60m&includePrePost=false'),KIND[s],False)[:-1]
        except Exception: return s,None
    with ThreadPoolExecutor(4) as ex: return {s:a for s,a in ex.map(one,syms) if a is not None}
def panel(D, syms, start=None):
    """one calendar for a book. Missing days stay NaN and cannot be traded."""
    days=np.unique(np.concatenate([D[s][:,0] for s in syms if s in D])).astype(int); P=np.full((6,len(days),len(syms)),np.nan)
    for j,s in enumerate(syms):
        if s in D: i=np.searchsorted(days,D[s][:,0].astype(int)); P[:,i,j]=D[s].T
    if start is not None: k=days>=start; days=days[k]; P=P[:,k]
    return days,P
date = lambda d: (dt.date(1970,1,1)+dt.timedelta(days=int(d))).isoformat()
day = lambda s: (dt.date.fromisoformat(s)-dt.date(1970,1,1)).days
