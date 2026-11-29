from pathlib import Path
import tarfile
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.sparse import csgraph

HERE = Path(__file__).resolve().parent

def distances(a,b):
    def sphere(x):
        lat, lon = np.deg2rad(x).T
        return np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))
    return 12742*np.arcsin(np.clip(cdist(sphere(a),sphere(b))/2,0,1))

def dataset():
    lines = sorted((HERE/'data/stations.txt').read_text().splitlines())
    xy = np.array([[float(x[12:20]),float(x[21:30])] for x in lines])
    ids = np.argsort(distances(xy,[[41,-93]]).ravel(),kind='stable')[:144]
    stations = [lines[i][:11] for i in ids]
    d = distances(xy[ids],xy[ids])
    order = np.argsort(d,axis=1,kind='stable')[:,1:7]
    adj = np.zeros_like(d)
    w = np.exp(-.5*(d/np.median(d[np.arange(144),order[:,-1]]))**2)
    np.put_along_axis(adj,order,np.take_along_axis(w,order,axis=1),axis=1)
    adj = sparse.csr_matrix(np.maximum(adj,adj.T))
    assert csgraph.connected_components(adj)[0]==1 and d[d>0].min()>0
    y = np.full((2,144),np.nan)
    with tarfile.open(HERE/'data/tavg.tar.gz') as archive:
        for member in archive:
            code = Path(member.name).name.split('.')[0]
            if code not in stations:
                continue
            for row in archive.extractfile(member):
                if row[12:16]!=b'2010':
                    continue
                for season, offset in enumerate((16,70)):
                    value = int(row[offset:offset+6])
                    if value != -9999 and row[offset+6:offset+7]!=b'E' and row[offset+7:offset+8]==b' ':
                        y[season,stations.index(code)] = value/100
    return csgraph.laplacian(adj,normed=True).tocsr(),d,csgraph.shortest_path(adj,unweighted=True),y,stations

def masks(values,d,month):
    rng = np.random.default_rng(4100+month)
    order = rng.permutation(np.flatnonzero(np.isfinite(values)))
    assert len(order)>=80
    yield 'random',order[:48],order[48:80]
    train = order[np.argsort(d[order[0],order],kind='stable')[:48]]
    yield 'cluster',train,order[~np.isin(order,train)][:32]
