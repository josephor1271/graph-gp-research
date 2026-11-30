"""Run one development arm per process so RSS is attributable to that arm."""
import json
import resource
import sys
from time import perf_counter as clock

import numpy as np
import torch
from scipy import linalg,sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

from station import HERE,dataset,masks
sys.path.insert(0,str(HERE.parent/'hybrid_pilot'))
import pilot
from grf_gp.kernels.general import GeneralGRFKernel

def precision(p,L,power):
    shape = L+sparse.eye(L.shape[0],format='csc')*np.exp(p[1])
    Q = shape if power==1 else shape@shape
    return Q.tocsc()*np.exp(-p[0])

def precision_fit(p,L,train,y,power,test=None):
    n = L.shape[0]
    noise = np.exp(p[-1])
    Q = precision(p,L,power)
    obs = np.bincount(train,minlength=n)
    post = splu(Q+sparse.diags(obs/noise,format='csc'))
    rhs = np.zeros(n)
    rhs[train] = y/noise
    mu = post.solve(rhs)
    if test is not None:
        cols = post.solve(np.eye(n)[:,test])
        return mu[test],cols[test,np.arange(len(test))]+noise
    def logdet(factor):
        return np.log(np.abs(factor.U.diagonal())).sum()
    return .5*(logdet(post)-logdet(splu(Q))+len(y)*np.log(noise)+
               np.sum((y-mu[train])**2)/noise+mu@(Q@mu))

def idw(dist,y):
    weights = dist**-2
    return (weights@y)/weights.sum(1)

def run(name,seed,*,full=False,phase=None,budget=48):
    start = clock()
    years = (2012,2014) if phase=="evaluation" else (2010,)
    L,d,hops,fields,stations = dataset(full=full,years=years)
    common = clock()-start
    start = clock()
    n = L.shape[0]
    grf = name.startswith('GRF')
    matern = name.startswith('Matern')
    if grf:
        coo = L.tocoo()
        op = torch.sparse_coo_tensor(np.stack((coo.row,coo.col)),coo.data,L.shape).coalesce()
        loads = pilot.GRFSampler(op,int(name[3:]),.1,5,seed=seed,n_processes=1,use_tqdm=False)()
        kernel = GeneralGRFKernel([x.sparse_csr_tensor.to_dense() for x in loads],5)
        del loads
    elif not matern and name!='IDW':
        data,_ = pilot.setup(name,L)
    else:
        L = L.tocsc()
    prep = clock()-start
    report = []
    if phase == 'qualification':
        saved = HERE.parents[1]/'results/ushcn_full/runs'/f'{name}-17.json'
        old = json.loads(saved.read_text())
        assert old['stations'] == stations
        endpoints = {(r['month'],r['regime']):r['parameters'] for r in old['rows']}
    for month,values in enumerate(fields):
        for regime,train,test in masks(values,d,month,budget=budget,seed_base=4200 if phase=="evaluation" else 4100):
            start = clock()
            mean,sd = values[train].mean(),values[train].std()
            y = (values[train]-mean)/sd
            Y = torch.from_numpy(y)
            def block(p,rows,cols):
                if grf:
                    return kernel.forward(torch.tensor(rows),torch.tensor(cols))
                return pilot.block(name,data,p,rows,cols,torch.eye(n)[:,cols])
            def objective(x):
                if matern:
                    return precision_fit(x,L,train,y,int(name[-1]))
                p = torch.tensor(x,requires_grad=True)
                if grf:
                    with torch.no_grad():
                        kernel.raw_modulation_function.copy_(p[:-1])
                K = block(p,train,train)+torch.eye(len(train))*p[-1].exp()
                chol = torch.linalg.cholesky(K)
                loss = chol.diag().log().sum()+.5*Y@torch.cholesky_solve(Y[:,None],chol)[:,0]
                if grf:
                    mod,noise = torch.autograd.grad(loss,(kernel.raw_modulation_function,p))
                    grad = torch.cat((mod,noise[-1:]))
                else:
                    grad, = torch.autograd.grad(loss,p)
                return loss.item(),grad.numpy()
            check_s = 0.
            gradient_error = None
            status = []
            params = []
            if name=='IDW':
                sub = d[np.ix_(train,train)].copy()
                np.fill_diagonal(sub,np.inf)
                variance = np.mean((idw(sub,y)-y)**2)
            else:
                starts = pilot.starts(name)
                if matern:
                    starts = [(np.array([0.,h,-2.]),[(-9,6),(-6,4),(-9,3)]) for h in (-1.,-3.)]
                if grf:
                    starts = [(np.r_[1.,s,.12,0.,0.,-2.],[(-10,10)]*5+[(-9,3)]) for s in (-.4,-.75)]
                if full and phase != 'evaluation' and month == 0 and regime == 'random':
                    check_start = clock()
                    starts = list(starts)
                    x = starts[0][0]
                    if matern:
                        shape = L.toarray()+np.exp(x[1])*np.eye(n)
                        inv = linalg.solve(shape, np.eye(n)[:,train], assume_a='pos')
                        K = np.exp(x[0])*(inv.T@inv)
                        S = K+np.exp(x[-1])*np.eye(len(train))
                        # dQ^-2/dlog(shift) = -2 shift Q^-3.
                        dshift = -2*np.exp(x[0]+x[1])*inv.T@linalg.solve(shape,inv,assume_a='pos')
                        alpha_ref = linalg.solve(S,y,assume_a='pos')
                        weight = linalg.inv(S)-np.outer(alpha_ref,alpha_ref)
                        grad = np.array([.5*np.sum(weight*dk) for dk in
                                         (K,dshift,np.exp(x[-1])*np.eye(len(train)))])
                    else:
                        grad = objective(x)[1]
                    def value(z):
                        result = objective(z)
                        return result if matern else result[0]
                    steps = np.eye(len(x))*1e-5
                    fd = np.array([(value(x+h)-value(x-h))/2e-5 for h in steps])
                    gradient_error = float(np.max(abs(fd-grad)/np.maximum(1,abs(grad))))
                    assert gradient_error <= 1e-4, (name,gradient_error)
                    check_s = clock()-check_start
                if phase == 'qualification':
                    params = endpoints[([1,7][month],regime)]
                    result = objective(np.array(params))
                    selected_nll = float(result if matern else result[0])
                    selected_success = None  # Fixed historical parameters; no optimizer call.
                else:
                    fits = [minimize(objective,x,jac=None if matern else True,bounds=bounds,method='L-BFGS-B',
                                     options=dict(maxiter=100,ftol=1e-9)) for x,bounds in starts]
                    fit = min(fits,key=lambda r:r.fun)
                    status = [str(r.message) for r in fits]
                    params = fit.x.tolist()
                    selected_nll = float(fit.fun)
                    selected_success = bool(fit.success)
                p = torch.tensor(params)
                if grf:
                    with torch.no_grad():
                        kernel.raw_modulation_function.copy_(p[:-1])
                if not matern:
                    chol = torch.linalg.cholesky(block(p,train,train)+torch.eye(len(train))*p[-1].exp())
                    alpha = torch.cholesky_solve(Y[:,None],chol)
            train_s = clock()-start-check_s
            start = clock()
            if name=='IDW':
                pred = idw(d[np.ix_(test,train)],y)
                var = np.full(len(test),variance)
            elif matern:
                pred,var = precision_fit(params,L,train,y,int(name[-1]),test)
            else:
                with torch.no_grad():
                    cross = block(p,test,train)
                    pred = (cross@alpha)[:,0].numpy()
                    var = (block(p,test,test).diag()+p[-1].exp()-
                           torch.linalg.solve_triangular(chol,cross.T,upper=False).square().sum(0)).numpy()
            prediction_s = clock()-start
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform.startswith("linux"):
                peak *= 1024  # Linux reports KiB, macOS reports bytes.
            assert np.all(var>0) and np.all(np.isfinite(var))
            pred = mean+sd*pred
            var = sd**2*var
            sq = (pred-values[test])**2
            nlpd = .5*(np.log(2*np.pi*var)+sq/var)
            report.append(dict(month=[1,7][month%2],regime=regime,train=train.tolist(),test=test.tolist(),
                mean=pred.tolist(),variance=var.tolist(),sq=sq.tolist(),nlpd=nlpd.tolist(),parameters=params,
                status=status,km=d[np.ix_(test,train)].min(1).tolist(),hops=hops[np.ix_(test,train)].min(1).tolist(),
                train_s=train_s,predict_s=prediction_s,peak_rss_bytes=peak))
            if full:
                report[-1].update(selected_success=True if name=='IDW' else selected_success,
                                  objective=None if name=='IDW' else selected_nll,
                                  gradient_error=gradient_error,check_s=check_s)
            if phase:
                report[-1].update(year=years[month//2],budget=budget)
    directory = HERE.parents[1]/'results/ushcn_full/runs' if full else HERE/'runs'
    if phase:
        directory = HERE.parents[1]/'results/ushcn_density'/phase/str(budget)/'runs'
    directory.mkdir(exist_ok=True,parents=True)
    (directory/f'{name}-{seed}.json').write_text(json.dumps(dict(name=name,seed=seed,stations=stations,
        common_s=common,setup_s=prep,rows=report)))
if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('seed', type=int)
    parser.add_argument('--full', action='store_true', help='complete graph, development months only')
    parser.add_argument('--phase', choices=('qualification','evaluation'))
    parser.add_argument('--budget', type=int, choices=(48,150,300), default=48)
    args = parser.parse_args()
    if args.phase and not args.full or args.budget != 48 and not args.phase:
        parser.error('the density panel requires --full and --phase')
    if args.full:
        allowed = ('GRF64','GRF256','GRF1024') if args.model.startswith('GRF') else ('IDW','Heat','Poly2','Poly4','Matern2')
        seeds = (17,39,61,83) if args.model.startswith('GRF') else (17,)
        if args.phase and args.model.startswith('GRF'):
            allowed, seeds = ('GRF256','GRF1024'), (101,127)
        if args.model not in allowed or args.seed not in seeds:
            parser.error('arm or seed outside the frozen full-graph development panel')
    run(args.model,args.seed,full=args.full,phase=args.phase,budget=args.budget)
