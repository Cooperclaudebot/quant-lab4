import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from test_core import *
if __name__=='__main__':
    with Pool(3) as p: v=np.array([x[1] for x in p.map(rnd,[(s,'pca') for s in range(500,740)])])
    print('pca on fresh random prices: mean Sharpe %.3f, t %.1f'%(v.mean(),v.mean()/(v.std()/len(v)**.5)))
