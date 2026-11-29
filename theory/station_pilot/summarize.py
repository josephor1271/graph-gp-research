import json
from pathlib import Path
import numpy as np
import pandas as pd
from station import HERE,dataset

points, costs = [], []
for file in sorted((HERE/'runs').glob('*.json')):
    arm = json.loads(file.read_text())
    for row in arm['rows']:
        tag = dict(model=arm['name'],seed=arm['seed'],month=row['month'],mask=row['regime'])
        costs.append(dict(**tag,common=arm['common_s'],setup=arm['setup_s'],train=row['train_s'],
                          predict=row['predict_s'],rss=row['peak_rss_bytes']/2**20))
        for j,t in enumerate(row['test']):
            points.append(dict(**tag,vertex=t,**{k:row[k][j] for k in ['sq','nlpd','km','hops']}))
p = pd.DataFrame(points)
c = pd.DataFrame(costs)
def scores(groups):
    out = groups.agg(mse=('sq','mean'),nlpd=('nlpd','mean'),evaluations=('sq','size'))
    out['rmse'] = np.sqrt(out.pop('mse'))
    return out[['rmse','nlpd','evaluations']]

scores(p.groupby(['model','mask'])).to_csv(HERE/'scores.csv')
scores(p.groupby(['model','seed'])).to_csv(HERE/'by_seed.csv')
for k,bounds in [('km',[0,100,200,np.inf]),('hops',[0,5,9,np.inf])]:
    p['bin'] = pd.cut(p[k],bounds,right=False)
    scores(p.groupby(['model','mask','bin'],observed=True)).to_csv(HERE/f'by_{k}.csv')
timing = c.groupby('model').agg(common=('common','mean'),setup=('setup','mean'),train=('train','mean'),
                                predict=('predict','mean'),peak_MiB=('rss','max'))
timing.to_csv(HERE/'cost.csv')
print(scores(p.groupby(['model','mask'])).round(3))
print(scores(p.groupby(['model','seed'])).round(3))
print(timing.round(4))
