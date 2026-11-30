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

def dataset(*, full=False, years=(2010,)):
    lines = sorted((HERE/'data/stations.txt').read_text().splitlines())
    xy = np.array([[float(x[12:20]),float(x[21:30])] for x in lines])
    ids = np.argsort(distances(xy,[[41,-93]]).ravel(),kind='stable')
    if not full:
        ids = ids[:144]
    stations = [lines[i][:11] for i in ids]
    d = distances(xy[ids],xy[ids])
    order = np.argsort(d,axis=1,kind='stable')[:,1:7]
    adj = np.zeros_like(d)
    edge_km = np.take_along_axis(d,order,axis=1)
    w = np.exp(-.5*(edge_km/np.median(edge_km[:,-1]))**2)
    np.put_along_axis(adj,order,w,axis=1)
    adj = sparse.csr_matrix(np.maximum(adj,adj.T))
    assert csgraph.connected_components(adj)[0]==1 and d[d>0].min()>0
    lap = csgraph.laplacian(adj, normed=True).tocsr()
    if full:
        assert len(set(stations)) == len(ids) == 1218
        assert np.all(d[np.triu_indices(len(ids), 1)] > 0) and np.all(w > 0)
        np.testing.assert_allclose((lap - lap.T).data, 0, atol=1e-14)
        np.testing.assert_allclose(lap @ np.sqrt(adj.sum(1).A1), 0, atol=1e-12)
    offsets = {str(year).encode(): 2*i for i,year in enumerate(years)}
    y = np.full((2*len(years),len(ids)),np.nan)
    with tarfile.open(HERE/'data/tavg.tar.gz') as archive:
        for member in archive:
            code = Path(member.name).name.split('.')[0]
            if code not in stations:
                continue
            for row in archive.extractfile(member):
                if row[12:16] not in offsets:
                    continue
                for season, offset in enumerate((16,70)):
                    value = int(row[offset:offset+6])
                    if value != -9999 and row[offset+6:offset+7]!=b'E' and row[offset+7:offset+8]==b' ':
                        y[offsets[row[12:16]]+season,stations.index(code)] = value/100
    return lap,d,csgraph.shortest_path(adj,unweighted=True),y,stations

def masks(values,d,month,*,budget=48,seed_base=4100):
    rng = np.random.default_rng(seed_base+month)
    order = rng.permutation(np.flatnonzero(np.isfinite(values)))
    assert len(order)>=budget+32
    cluster = order[np.argsort(d[order[0],order],kind='stable')]
    for regime, ranked in [('random',order), ('cluster',cluster)]:
        # Lock the original 48-observation test sites before adding any observations.
        test = order[~np.isin(order,ranked[:48])][:32]
        train = ranked[~np.isin(ranked,test)][:budget]
        yield regime,train,test
