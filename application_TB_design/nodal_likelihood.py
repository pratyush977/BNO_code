"""Full nodal Gaussian likelihood compressed to a small quadratic in POD outputs.

Independent scalar GP blocks use their latent covariance, approximated as
conditional diagonal plus inducing covariance (or dense exact for small spaces).
Evidence noise updates use approximate Laplace EM with common posterior draws.
"""
from pathlib import Path
import math
import logging
import numpy as np
import torch
from bno_train import PosteriorObjective, LRSFN, LaplacePosterior

LOG = logging.getLogger(__name__)

class NodalObjective(PosteriorObjective):
    def __init__(self, network, x, quadratic, prior_precision):
        self.model, self.x, self.quadratic, self.gamma = network,x,quadratic,prior_precision

    def likelihood(self,w):
        a=self.model(w,self.x)
        v=torch.cat((a,-torch.ones_like(a[:,:1])),dim=1)
        return .5*torch.einsum('ni,nij,nj->',v,self.quadratic,v)

class NodalData:
    def __init__(self, basis, solution_dir, slices, X, ynorm, gp=None, chunk=2048, exact=False):
        self.X,self.gp,self.chunk,self.exact=X,gp,chunk,exact
        self.fields={}; self.scales={}
        with np.load(basis,allow_pickle=False) as data:
            for f,(a,b) in slices.items():
                truth=np.load(Path(solution_dir)/f'{f}_train_full.npy',mmap_mode='r')
                mean=data[f+'_mean']; decoder=data[f+'_decoder']; enc=data[f+'_encoder']
                if len(truth)!=len(X): raise ValueError('Nodal training rows do not match AS inputs')
                fixed=np.isin(data[f+'_mixed_dofs'],data['constrained_mixed_dofs'])
                ids=np.flatnonzero(~fixed)
                if not len(ids): continue
                # Empirical per-field scale, fixed for evidence optimization.
                variance=sum(float(np.sum((row[ids]-mean[ids])**2)) for row in truth)/(len(truth)*len(ids))
                scale=max(math.sqrt(variance),1e-12)
                self.scales[f]=scale
                D=torch.as_tensor(decoder,device=X.device,dtype=X.dtype)
                shift=torch.as_tensor(mean,device=X.device,dtype=X.dtype)+D@ynorm.mean[a:b]
                A=X.new_zeros((len(mean),len(ynorm.mean))); A[:,a:b]=D*ynorm.scale[a:b]
                self.fields[f]=(truth,ids,shift,A/scale,enc,scale)
        self.r=len(ynorm.mean)

    @torch.no_grad()
    def statistics(self, noises):
        X=self.X; r=self.r; N=len(X)
        H=X.new_zeros((len(noises),N,r+1,r+1)); logdet=X.new_zeros(len(noises))
        for i,xi in enumerate(X):
            for f,(truth,ids,shift,A,_,scale) in self.fields.items():
                residual=(torch.as_tensor(np.array(truth[i]),device=X.device,dtype=X.dtype)-shift)/scale
                ids=torch.as_tensor(ids,device=X.device,dtype=torch.long)
                if self.gp is None:
                    B=torch.cat((A[ids],residual[ids,None]),dim=1); G=B.T@B
                    for j,s in enumerate(noises):
                        H[j,i]+=G/s**2; logdet[j]+=len(ids)*math.log(s**2)
                    continue
                if self.exact:
                    mu,C=self.gp.dense_moments(f,xi,max_dofs=4000)
                    B=torch.cat((A[ids],(residual-mu/scale)[ids,None]),dim=1)
                    C=C[ids][:,ids]/scale**2; eye=torch.eye(len(ids),device=X.device,dtype=X.dtype)
                    for j,s in enumerate(noises):
                        L=torch.linalg.cholesky((C+C.T)*.5+s*s*eye)
                        Z=torch.linalg.solve_triangular(L,B,upper=False)
                        H[j,i]+=Z.T@Z; logdet[j]+=2*L.diagonal().log().sum()
                    continue
                moments=self.gp.field_moments(f,xi,chunk=self.chunk,return_factors=True)
                residual=residual-moments['mean']/scale
                # Process each scalar component independently, including constant GP components.
                covered=torch.zeros(len(residual),dtype=torch.bool,device=X.device)
                for idx,U in moments['factors']:
                    covered[idx]=True; U=U/scale
                    B=torch.cat((A[idx],residual[idx,None]),dim=1)
                    d=moments['diagonal'][idx]/scale**2
                    eye=torch.eye(U.shape[1],device=X.device,dtype=X.dtype)
                    for j,s in enumerate(noises):
                        v=d+s*s; B0=B/v.sqrt()[:,None]; U0=U/v.sqrt()[:,None]
                        L=torch.linalg.cholesky(eye+U0.T@U0)
                        Z=torch.linalg.solve_triangular(L,U0.T@B0,upper=False)
                        H[j,i]+=B0.T@B0-Z.T@Z
                        logdet[j]+=v.log().sum()+2*L.diagonal().log().sum()
                idx=ids[~covered[ids]]
                if len(idx):
                    B=torch.cat((A[idx],residual[idx,None]),dim=1); G=B.T@B
                    for j,s in enumerate(noises):
                        H[j,i]+=G/s**2; logdet[j]+=len(idx)*math.log(s**2)
            if (i+1)%25==0: LOG.info('Nodal likelihood statistics: %d/%d',i+1,N)
        return (H+H.transpose(-1,-2))*.5,logdet

    def projected_noise_std(self, noise):
        v=np.zeros(self.r)
        for f,(_,ids,_,_,E,scale) in self.fields.items():
            # joint layout is shared; for legacy non-joint use matching encoder slices
            if E.shape[0]!=self.r: return None
            v+=np.sum(E[:,ids]**2,axis=1)*(noise*scale)**2
        return np.sqrt(v)


def fit_evidence(network,x,data,args,cfg,generator):
    """Approximate evidence maximization: Laplace E step, grid search M step.

    Uses the full nodal log determinant and expected quadratic. The small
    scalar noise search is a generalized EM update, not exact marginalization.
    A final MAP/Laplace fit is always performed at the selected noise.
    """
    w=network.initial_weights(); noise=float(args.noise_std); all_history=[]; evidence=[]
    if noise<=0: raise ValueError('Nodal likelihood requires positive initial noise')
    for outer in range(args.evidence_steps+1):
        candidates=sorted(set([noise]+([max(noise/2,1e-6),min(noise*2,10.)] if outer<args.evidence_steps else [])))
        H,ld=data.statistics(candidates); j=candidates.index(noise)
        obj=NodalObjective(network,x,H[j],args.prior_precision)
        w,history,status=LRSFN(cfg,generator).minimize(obj,w)
        all_history.extend(dict(evidence_iteration=outer,**row) for row in history)
        lap,stats=LaplacePosterior.fit(obj,w,args.laplace_rank,args.oversample,args.power,generator,args.precision_floor_ratio,args.laplace_policy)
        if outer==args.evidence_steps: break
        with torch.no_grad():
            draws=torch.stack([network(lap.sample(generator),x) for _ in range(args.evidence_draws)])
            v=torch.cat((draws,-torch.ones_like(draws[...,:1])),dim=-1)
            scores=.5*(torch.einsum('sni,cnij,snj->c',v,H,v)/len(v)+ld)
            best=int(scores.argmin()); next_noise=candidates[best]
            evidence.append(dict(iteration=outer,noise=noise,candidates=candidates,expected_nll=scores.cpu().tolist(),next_noise=next_noise))
        LOG.info('Laplace EM noise update %.6g -> %.6g',noise,next_noise)
        if next_noise==noise: break
        noise=next_noise
    args.noise_std=noise
    return w,all_history,status,lap,stats,evidence
