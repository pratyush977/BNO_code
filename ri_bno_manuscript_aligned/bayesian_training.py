"""Shared Gaussian-likelihood training utilities for the MRI application.

The likelihood is evaluated in nodal coordinates using exact sufficient
statistics for the affine POD decoder. Noise is selected by a discrete profile
Laplace-evidence search, with a fresh MAP fit per candidate. The candidate grid
and optimizer tolerances are implementation choices, not reported paper values.
"""
import math
import logging
import numpy as np
import torch

LOG = logging.getLogger(__name__)


def mass_pod(snapshots, rank, energy, meta):
    """Snapshot POD with the CG1 mass inner product, row encoder/decoder."""
    from train_tumor_gp import assemble_cg1_grams
    meta = dict(meta)
    if 'dof_coordinates' not in meta: meta['dof_coordinates'] = meta['coordinates']
    M, _, _ = assemble_cg1_grams(meta)
    mean = snapshots.mean(0); z = snapshots-mean
    gram = z @ (M @ z.T)
    e, v = np.linalg.eigh((gram+gram.T)/2)
    e, v = e[::-1], v[:, ::-1]
    keep = e > max(e[0], 1e-300)*np.finfo(float).eps*max(z.shape)
    e, v = e[keep], v[:, keep]
    if not len(e): raise ValueError('Constant POD snapshots.')
    r = min(rank, len(e), int(np.searchsorted(np.cumsum(e)/e.sum(),energy))+1)
    B = (v[:, :r].T @ z)/np.sqrt(e[:r,None])
    E = (M @ B.T).T
    return mean,E,B,float(e[:r].sum()/e.sum())


def noise_candidates(args):
    if args.data_std <= 0: raise ValueError('data_std must be positive.')
    return [args.data_std] if args.fixed_data_std else sorted(set(args.data_std * 10.**k for k in (-1.,-.5,0.,.5,1.)))


@torch.no_grad()
def gaussian_statistics(decoder, centered, std, projection=None, physical=None):
    """Return pseudo-observations, covariance Cholesky, and additive NLL constants.

    For r=B.T c-z, expand r.T Sigma^-1 r = ||L^-1(c-y)||²+constant.
    In RI mode Sigma = Kxx + sigma²I + low-rank update. Factor the fixed
    spatial matrix once, then use inducing-dimensional QR/Woodbury algebra.
    """
    B, z = decoder, centered
    d = B.shape[1]; n = len(z)
    if projection is None:
        W = B/std; Z = z/std
        P = W@W.T
        P = P.expand(n,-1,-1)
        b = Z@W.T; zz = Z.square().sum(-1)
        logdet = z.new_full((n,), 2*d*math.log(std))
    else:
        gp = projection; block=gp.block_size
        K = z.new_empty((d,d))
        for i in range(0,d,block): K[i:i+block] = gp.scale**2*gp.spatial(gp.x[i:i+block],gp.x)
        K.diagonal().add_(std**2)
        L0=torch.linalg.cholesky(K); del K
        W=torch.linalg.solve_triangular(L0,B.T,upper=False).T
        Z=torch.linalg.solve_triangular(L0,z.T,upper=False).T
        Q,R=torch.linalg.qr(torch.linalg.solve_triangular(L0,gp.scale*gp.Kzx.T,upper=False),mode='reduced')
        Wq=W@Q; Zq=Z@Q; Wp=W-Wq@Q.T; Zp=Z-Zq@Q.T
        baseP=Wp@Wp.T; baseb=Zp@Wp.T; basezz=Zp.square().sum(-1)
        ldet=2*L0.diagonal().log().sum(); del L0,Q,W,Z,Wp,Zp
        Ps=[]; bs=[]; zs=[]; ds=[]
        for i in range(n):
            rho=gp.rho(physical[i:i+1])[0]
            A=torch.linalg.solve_triangular(gp.L,rho[:,None]*R.T,upper=False)
            C=gp.C.T@A
            S=torch.eye(A.shape[1],device=z.device,dtype=z.dtype)-A.T@A+C.T@C
            L=torch.linalg.cholesky((S+S.T)/2)
            w=torch.linalg.solve_triangular(L,Wq.T,upper=False).T
            zz_=torch.linalg.solve_triangular(L,Zq[i,:,None],upper=False).ravel()
            Ps.append(baseP+w@w.T); bs.append(baseb[i]+w@zz_)
            zs.append(basezz[i]+zz_.square().sum()); ds.append(ldet+2*L.diagonal().log().sum())
        P,b,zz,logdet=map(torch.stack,(Ps,bs,zs,ds))
    P=(P+P.transpose(-1,-2))/2
    root=torch.linalg.cholesky(P)
    y=torch.cholesky_solve(b.unsqueeze(-1),root).squeeze(-1)
    cov=torch.cholesky_inverse(root)
    L=torch.linalg.cholesky((cov+cov.transpose(-1,-2))/2)
    constants=.5*(zz-(b*y).sum(-1)+logdet+d*math.log(2*math.pi))
    return y,L,constants


def fit_evidence(model_factory, x, decoder, centered, tr, va, args, projection=None, physical=None):
    """Train candidates by LRSFN; select maximum approximate log evidence."""
    from train_tumor_bno import get_param_layout, randomized_hessian_subspace
    from train_ri_bno import GaussianObjective, train_lrsfn
    best=None; trials=[]
    if not len(va): va=tr  # monitoring only; no extra FE labels or selection on test
    for std in noise_candidates(args):
        torch.manual_seed(args.seed)
        model=model_factory(); layout=get_param_layout(model)
        y,L,const=gaussian_statistics(decoder,centered,std,projection,physical)
        obj=GaussianObjective(model,layout,x[tr],y[tr],L[tr],args.prior_precision,args.chunk_size)
        w,history,reason,grad=train_lrsfn(model,obj,x[va],y[va],L[va],args)
        # Re-evaluate signed likelihood curvature in the final retained
        # LRSFN subspace (fall back to a sketch for zero-iteration fits).
        class LikelihoodHessian:
            def hvp(self,w,v): return obj.n*obj.hvp(w,v)-args.prior_precision*v
        H=LikelihoodHessian()
        V=getattr(obj,'retained_basis',None)
        if V is None:
            eig,V=randomized_hessian_subspace(H,w,args.hessian_rank,args.hessian_power_iter,args.oversampling,args.seed+777)
        else:
            HV=torch.stack([H.hvp(w,v) for v in V.T],1)
            mat=V.T@HV; eig,U=torch.linalg.eigh((mat+mat.T)/2); V=V@U
        raw=eig+args.prior_precision; prec=raw.clamp_min(args.posterior_floor)
        nlp=float(obj.n*obj.value(w)+const[tr].sum())
        # Normalized weight prior cancels isotropic complement determinant.
        evidence=-nlp-.5*float((prec/args.prior_precision).log().sum())
        trials.append(dict(data_std=std,log_evidence=evidence,termination=reason,gradient_norm=grad,clipped=int((raw<args.posterior_floor).sum())))
        LOG.info('Evidence trial: %s',trials[-1])
        if best is None or evidence>best['evidence']:
            best=dict(model=model,w=w,layout=layout,history=history,reason=reason,grad=grad,eig=eig,V=V,precision=prec,std=std,evidence=evidence)
    best['trials']=trials
    return best
