"""Independent dense references on the recorded development splits and parameters."""
import argparse
import json
import numpy as np
import torch
from scipy import linalg
from run import HERE,dataset,precision_fit,pilot,GeneralGRFKernel
from station import masks

def check_gradient(name, lap, eig, train, y, walks):
    """Compare the fitting kernel's autograd to differences of a dense reference NLL."""
    lam, vec = eig
    if walks is not None:
        start = np.array([1., -.4, .12, 0., 0., -2.])
        kernel = GeneralGRFKernel([torch.from_numpy(w) for w in walks], 5)
        with torch.no_grad():
            kernel.raw_modulation_function.copy_(torch.from_numpy(start[:-1]))
    else:
        start = next(pilot.starts(name))[0]
        data, _ = pilot.setup(name, lap)
    p = torch.tensor(start, requires_grad=True)
    if walks is None:
        block = pilot.block(name, data, p, train, train, torch.eye(lap.shape[0])[:,train])
    else:
        ids = torch.tensor(train)
        block = kernel.forward(ids, ids)
    eye = torch.eye(len(train))
    chol = torch.linalg.cholesky(block + p[-1].exp()*eye)
    target = torch.from_numpy(y)
    nll = chol.diag().log().sum() + .5*target@torch.cholesky_solve(target[:,None],chol)[:,0]
    if walks is None:
        grad = torch.autograd.grad(nll, p)[0].numpy()
    else:
        mod, noise = torch.autograd.grad(nll, (kernel.raw_modulation_function, p))
        grad = np.r_[mod.numpy(), noise[-1].item()]

    def reference(x):
        if walks is not None:
            phi = np.einsum("k,kij->ij",x[:-1],walks[:,train,:])
            cov = phi@phi.T
        else:
            if name == "Heat":
                response = np.exp(-np.exp(x[1])*lam)
                response /= response.mean()
            else:
                c = np.r_[0, x[1:-1]]
                response = (1+np.polynomial.chebyshev.chebval(lam-1,c)
                            -np.polynomial.chebyshev.chebval(-1,c))**2
            cov = (vec[train]*(np.exp(x[0])*response))@vec[train].T
        cov += np.eye(len(train))*np.exp(x[-1])
        return .5*(np.linalg.slogdet(cov)[1]+y@linalg.solve(cov,y,assume_a="pos"))

    steps = np.eye(len(start))*1e-5
    fd = np.array([(reference(start+h)-reference(start-h))/2e-5 for h in steps])
    error = np.max(abs(fd-grad)/np.maximum(1,abs(grad)))
    assert error <= 1e-4, (name,error)
    return float(error)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--full', action='store_true')
full = parser.parse_args().full
directory = HERE.parents[1]/'results/ushcn_full/runs' if full else HERE/'runs'
L,d,hops,fields,stations = dataset(full=full)
A = L.toarray()
n = len(stations)
assert np.allclose(A,A.T) and np.all(d[np.triu_indices(n,1)]>0)
assert len(list(directory.glob('*.json'))) == (17 if full else 12)
errors = dict(mean=0.,variance=0.,objective=0.)
eig = linalg.eigh(A) if full else None
gradient_errors = []
for path in sorted(directory.glob('*.json')):
    arm = json.loads(path.read_text())
    name = arm['name']
    assert arm['stations'] == stations
    expected = {(m,g):(tr,te) for i,m in enumerate((1,7))
                for g,tr,te in masks(fields[i],d,i)}
    assert len(arm['rows']) == len(expected)
    walks = None
    if name.startswith('GRF'):
        coo = L.tocoo()
        op = torch.sparse_coo_tensor(np.stack((coo.row,coo.col)),coo.data,L.shape).coalesce()
        loads = pilot.GRFSampler(op,int(name[3:]),.1,5,seed=arm['seed'],n_processes=1,use_tqdm=False)()
        walks = np.stack([m.sparse_csr_tensor.to_dense().numpy() for m in loads])
    for row in arm['rows']:
        tr,te = np.array(row['train']),np.array(row['test'])
        assert len(np.unique(tr))==48 and len(np.unique(te))==32 and not np.intersect1d(tr,te).size
        etr,ete = expected.pop((row['month'],row['regime']))
        np.testing.assert_array_equal(tr,etr)
        np.testing.assert_array_equal(te,ete)
        np.testing.assert_allclose(row['km'], d[np.ix_(te,tr)].min(1))
        np.testing.assert_array_equal(row['hops'], hops[np.ix_(te,tr)].min(1))
        raw = fields[int(row['month']==7),tr]
        sd,avg = raw.std(),raw.mean()
        y = (raw-avg)/sd
        if full and row['month']==1 and row['regime']=='random' and name not in ('IDW','Matern2'):
            gradient_errors.append(check_gradient(name,L,eig,tr,y,walks))
        p = np.array(row['parameters'])
        if name=='IDW':
            dist = d[np.ix_(te,tr)]
            pred = np.average(np.broadcast_to(y,dist.shape),weights=1/dist**2,axis=1)
            residuals = [raw[i]-np.average(np.delete(raw,i),weights=1/d[t,np.delete(tr,i)]**2) for i,t in enumerate(tr)]
            var = np.full(len(te),np.mean(np.square(residuals))/sd**2)
        else:
            if name.startswith('Poly'):
                lam,U = eig if full else linalg.eigh(A)
                base = np.r_[0,p[1:-1]]
                q = 1+np.polynomial.chebyshev.chebval(lam-1,base)-np.polynomial.chebyshev.chebval(-1,base)
                K = (U*(np.exp(p[0])*q**2))@U.T
            elif name=='Heat':
                K = linalg.expm(-np.exp(p[1])*A)
                K *= np.exp(p[0])/np.diagonal(K).mean()
            elif name.startswith('Matern'):
                inv = linalg.inv(A+np.exp(p[1])*np.eye(n))
                K = np.exp(p[0])*np.linalg.matrix_power(inv,int(name[-1]))
            else:
                phi = np.einsum('k,kij->ij',p[:-1],walks)
                K = phi@phi.T
            K += np.exp(p[-1])*np.eye(n)
            S = K[np.ix_(tr,tr)]
            cross = K[np.ix_(te,tr)]
            pred = cross@linalg.solve(S,y,assume_a='pos')
            var = np.diag(K)[te]-np.diag(cross@linalg.solve(S,cross.T,assume_a='pos'))
            if full or name.startswith('Matern'):
                dense = .5*(np.linalg.slogdet(S)[1]+y@linalg.solve(S,y,assume_a='pos'))
                actual = row['objective'] if full else precision_fit(p,L,tr,y,int(name[-1]))
                assert np.isfinite(actual) and np.isfinite(dense)
                errors['objective'] = max(errors['objective'],abs(dense-actual))
        for key,actual in [('mean',avg+sd*pred),('variance',var*sd**2)]:
            assert np.isfinite(actual).all() and np.isfinite(row[key]).all()
            errors[key] = max(errors[key],np.max(abs(actual-row[key])))
        truth = fields[int(row['month']==7),te]
        sq = (avg+sd*pred-truth)**2
        obsvar = var*sd**2
        assert np.all(obsvar>0)
        np.testing.assert_allclose(row['sq'],sq,atol=1e-6,rtol=1e-8)
        np.testing.assert_allclose(row['nlpd'],.5*(np.log(2*np.pi*obsvar)+sq/obsvar),atol=1e-6,rtol=1e-8)
if full:
    print("Dense-reference gradient max scaled difference", max(gradient_errors))
print(errors)
assert max(errors.values())<1e-6
