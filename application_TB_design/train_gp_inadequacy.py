"""Sparse variational inadequacy GPs for the six-field thermal-break BNO.

Dependencies: NumPy and PyTorch >= 2.0. No FE runtime required.
Train ten independent scalar GPs on (H1-transformed AS coefficients, xyz), using
uniform stochastic pairs from training realizations and free spatial DOFs.
The posterior uses whitened inducing variables and a full variational covariance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FIELDS = ('theta_s', 'theta_g', 'theta_f', 'p', 'u_s', 'u_f')
LOG = logging.getLogger(__name__)


def components(field):
    return range(3) if field in ('u_s', 'u_f') else range(1)


def key(field, component):
    return f'{field}_{component}' if field in ('u_s', 'u_f') else field


def hash_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def normalizer(x):
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-12*np.maximum(1., np.abs(x).max(0)), scale, 1.)
    return mean, scale


class ErrorDataset:
    """Memory-mapped data and native FE layout from generate_error_dataset.py."""
    def __init__(self, path):
        self.path = Path(path)
        self.metadata = json.loads((self.path/'settings.json').read_text())
        if self.metadata.get('complete') is not True:
            raise ValueError('Error dataset is incomplete.')
        if tuple(self.metadata['field_order']) != FIELDS:
            raise ValueError('Unexpected field order.')
        with np.load(self.path/'layout.npz', allow_pickle=False) as f:
            self.layout = {k: f[k] for k in f.files}
        self.z = np.load(self.path/'parameter_as.npy', mmap_mode='r')
        self.train = self.layout['train_indices']
        self.test = self.layout['test_indices']
        n = len(self.train)+len(self.test)
        if (self.z.ndim != 2 or len(self.z) != n or self.z.shape[1] < 1 or
                len(self.train) != self.metadata['n_train'] or
                len(self.test) != self.metadata['n_test'] or
                min(len(self.train), len(self.test)) < 1 or
                not np.array_equal(np.sort(np.r_[self.train,self.test]), np.arange(n)) or
                not np.isfinite(self.z).all()):
            raise ValueError('Invalid AS coefficients or split indices.')
        enc, avg = self.layout['input_encoder'], self.layout['input_mean']
        if enc.shape != (self.z.shape[1],len(avg)) or not np.isfinite(enc).all() or not np.isfinite(avg).all():
            raise ValueError('Invalid original AS encoder.')
        self.z_mean = self.z[self.train].mean(0)
        self.z_scale = np.ones(self.z.shape[1])
        centered=self.z[self.train]-self.z_mean
        Gs=[]
        for key_name in ('gram_l2','gram_grad'):
            G=self.layout[key_name]/float(self.layout['domain_volume'])
            variance=np.mean(np.einsum('ni,ij,nj->n',centered,G,centered))
            Gs.append(G/max(float(variance),1e-30))
        G=sum(Gs); ev,V=np.linalg.eigh((G+G.T)/2)
        self.z_transform=V*np.sqrt(np.maximum(ev,0.))
        self.errors = {}
        for field in FIELDS:
            self.errors[field] = y = np.load(self.path/f'e_est_{field}.npy', mmap_mode='r')
            coords = self.layout[f'{field}_dof_coordinates']
            comp = self.layout[f'{field}_components']
            mask = self.layout[f'{field}_constrained_mask']
            if (y.shape != (n,len(coords)) or coords.shape != (len(coords),3) or
                    comp.shape != (len(coords),) or mask.shape != comp.shape or
                    mask.dtype != np.bool_ or not np.isin(comp,list(components(field))).all() or
                    not np.isfinite(coords).all()):
                raise ValueError(f'Invalid FE layout: {field}')

    def select(self, field, component):
        return np.flatnonzero((self.layout[f'{field}_components']==component) &
                              ~self.layout[f'{field}_constrained_mask'])

    def stats(self, field, ids, row_chunk=8):
        """Stable training-only population mean/variance, in bounded row blocks."""
        count, mean, m2, maxabs = 0, 0., 0., 0.
        for start in range(0,len(self.train),row_chunk):
            v = np.asarray(self.errors[field][np.ix_(self.train[start:start+row_chunk],ids)],dtype=np.float64)
            if not np.isfinite(v).all():
                raise ValueError(f'Nonfinite error observations: {field}')
            k = v.size; mu = float(v.mean()); ss = float(np.sum((v-mu)**2))
            delta = mu-mean
            m2 += ss+delta**2*count*k/(count+k)
            mean += delta*k/(count+k); count += k
            maxabs = max(maxabs,float(np.abs(v).max()))
        scale = math.sqrt(max(m2/count,0.))
        return mean, scale, maxabs

    def draw(self, field, ids, rows, count, rng):
        """Uniform with replacement over the row/free-DOF Cartesian product."""
        i = rng.choice(rows, size=count)
        j = rng.choice(ids, size=count)
        return self.z[i], self.layout[f'{field}_dof_coordinates'][j], self.errors[field][i,j]


def inv_softplus(x):
    return x + math.log(-math.expm1(-x))


class SparseVariationalGP(nn.Module):
    """Whitened q(v)=N(a,SS^T), with u=Lzz v and Kzz=Lzz Lzz^T."""
    def __init__(self, inducing, n_as, jitter=1e-6, learn_inducing=False):
        super().__init__()
        self.n_as, self.jitter = n_as, jitter
        self.inducing = nn.Parameter(inducing.clone(), requires_grad=learn_inducing)
        M = len(inducing)
        make = inducing.new_full
        self.raw_lm = nn.Parameter(make((1,),inv_softplus(1.)))
        self.raw_lx = nn.Parameter(make((3,),inv_softplus(1.)))
        self.raw_signal = nn.Parameter(make((),inv_softplus(1.)))
        self.raw_noise = nn.Parameter(make((),inv_softplus(.05))) # variance
        self.a = nn.Parameter(inducing.new_zeros(M))
        self.raw_S = nn.Parameter(torch.eye(M,device=inducing.device,dtype=inducing.dtype)*inv_softplus(1.))

    @property
    def lm(self): return F.softplus(self.raw_lm)+1e-5
    @property
    def lx(self): return F.softplus(self.raw_lx)+1e-5
    @property
    def signal(self): return F.softplus(self.raw_signal)+1e-8
    @property
    def noise(self): return F.softplus(self.raw_noise)+1e-6

    def variational_root(self):
        return torch.tril(self.raw_S,-1)+torch.diag(F.softplus(self.raw_S.diagonal())+1e-6)

    def kernel(self, x, y):
        r2 = torch.cdist(x[:,:self.n_as]/self.lm,y[:,:self.n_as]/self.lm).square()
        d = torch.cdist(x[:,self.n_as:]/self.lx,y[:,self.n_as:]/self.lx)
        r = math.sqrt(5.)*d
        return self.signal*torch.exp(-.5*r2-r)*(1.+r+r.square()/3.)

    def inducing_root(self):
        K = self.kernel(self.inducing,self.inducing)
        eye = torch.eye(len(K),dtype=K.dtype,device=K.device)
        return torch.linalg.cholesky((K+K.T)*.5+self.jitter*eye)

    def features(self, x, L=None, S=None):
        """Return mean, conditional diagonal and variational covariance factor."""
        L = self.inducing_root() if L is None else L
        S = self.variational_root() if S is None else S
        A = torch.linalg.solve_triangular(L,self.kernel(self.inducing,x),upper=False)
        root = A.T@S
        conditional = (self.signal-A.square().sum(0)).clamp_min(0.)
        return A.T@self.a, conditional, root, A

    def kl(self, S):
        return .5*(self.a.square().sum()+S.square().sum()-len(self.a)-2*S.diagonal().log().sum())

    def objective(self, x, y, n_pairs):
        S = self.variational_root()
        mean, d, B, _ = self.features(x,S=S)
        var = d+B.square().sum(1)
        nll = .5*(math.log(2*math.pi)+self.noise.log()+((y-mean).square()+var)/self.noise).mean()
        return nll+self.kl(S)/n_pairs


def tensor(a, device, dtype):
    return torch.as_tensor(np.array(a,copy=True) if isinstance(a,np.ndarray) else a, device=device,dtype=dtype)


def inputs(z, x, norm, device, dtype):
    z = ((np.asarray(z)-norm['z_mean'])/norm['z_scale'])@norm['z_transform']
    x = (np.asarray(x)-norm['x_mean'])/norm['x_scale']
    return tensor(np.concatenate((z,x),axis=-1),device,dtype)


@torch.no_grad()
def evaluate(gp, ds, field, ids, norm, count, batch, rng, device, dtype):
    sums = dict(se=0., zero=0., baseline=0., latent_covered=0, noisy_covered=0, nlpd=0.)
    L,S = gp.inducing_root(),gp.variational_root()
    for start in range(0,count,batch):
        n = min(batch,count-start)
        z,x,y = ds.draw(field,ids,ds.test,n,rng)
        if not np.isfinite(y).all(): raise ValueError('Nonfinite held-out errors.')
        mu,d,B,_ = gp.features(inputs(z,x,norm,device,dtype),L,S)
        mean = mu.cpu().numpy()*norm['y_scale']+norm['y_mean']
        var = (d+B.square().sum(1)).cpu().numpy()*norm['y_scale']**2
        noisy = np.maximum(var+float(gp.noise)*norm['y_scale']**2,1e-300)
        r = y-mean
        sums['se'] += float(np.sum(r*r)); sums['zero'] += float(np.sum(y*y))
        sums['baseline'] += float(np.sum((y-norm['y_mean'])**2))
        sums['latent_covered'] += int(np.sum(np.abs(r)<=1.96*np.sqrt(var)))
        sums['noisy_covered'] += int(np.sum(np.abs(r)<=1.96*np.sqrt(noisy)))
        sums['nlpd'] += float(.5*np.sum(np.log(2*np.pi*noisy)+r*r/noisy))
    return dict(n_pairs_sampled=count,rmse=math.sqrt(sums['se']/count),
                zero_rmse=math.sqrt(sums['zero']/count),constant_mean_rmse=math.sqrt(sums['baseline']/count),
                latent_coverage95=sums['latent_covered']/count,noisy_coverage95=sums['noisy_covered']/count,
                noisy_nlpd=sums['nlpd']/count)


def fit_component(ds, field, component, args, device, dtype, seed):
    ids = ds.select(field,component)
    rng = np.random.default_rng(seed)
    ck = dict(field=field,component=component,ids=torch.tensor(ids),n_as=ds.z.shape[1])
    if len(ids)==0:
        ck.update(kind='constant',value=0.)
        return ck,dict(kind='all_constrained')
    ym,ys,maxabs = ds.stats(field,ids)
    if ys == 0. or ys <= 1e-14*maxabs:
        # Exact/near-constant training data: no identifiable covariance.
        total=0.; covered=0
        for start in range(0,args.eval_pairs,args.batch_size):
            n=min(args.batch_size,args.eval_pairs-start)
            _,_,y=ds.draw(field,ids,ds.test,n,rng)
            if not np.isfinite(y).all(): raise ValueError('Nonfinite held-out errors.')
            total+=float(np.sum((y-ym)**2)); covered+=int(np.sum(y==ym))
        ck.update(kind='constant',value=ym)
        return ck,dict(kind='constant',rmse=math.sqrt(total/args.eval_pairs),coverage95=covered/args.eval_pairs)
    xm,xs=normalizer(ds.layout[f'{field}_dof_coordinates'][ids])
    norm=dict(z_mean=ds.z_mean,z_scale=ds.z_scale,z_transform=ds.z_transform,x_mean=xm,x_scale=xs,y_mean=ym,y_scale=ys)
    n_pairs=len(ds.train)*len(ids)
    M=min(args.inducing,n_pairs)
    # Unique inducing pair indices, sampled without materializing the population.
    initial=rng.choice(n_pairs,size=M,replace=False)
    i=ds.train[initial//len(ids)]; j=ids[initial%len(ids)]
    Z=inputs(ds.z[i],ds.layout[f'{field}_dof_coordinates'][j],norm,device,dtype)
    gp=SparseVariationalGP(Z,ds.z.shape[1],args.jitter,args.learn_inducing)
    opt=torch.optim.Adam(gp.parameters(),lr=args.lr)
    history=[]
    for step in range(1,args.steps+1):
        z,x,y=ds.draw(field,ids,ds.train,args.batch_size,rng)
        X=inputs(z,x,norm,device,dtype); Y=tensor((y-ym)/ys,device,dtype)
        opt.zero_grad(set_to_none=True)
        loss=gp.objective(X,Y,n_pairs)
        if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss: {key(field,component)}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gp.parameters(),args.grad_clip,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%args.log_every==0 or step==args.steps:
            history.append(dict(step=step,negative_elbo_per_pair=float(loss.detach())))
            LOG.info('%s | %d/%d | -ELBO/pair %.6g',key(field,component),step,args.steps,float(loss.detach()))
    gp.eval()
    metrics=evaluate(gp,ds,field,ids,norm,args.eval_pairs,args.batch_size,np.random.default_rng(seed+100000),device,dtype)
    metrics.update(kind='svgp',n_train_pairs=n_pairs,inducing=M,noise_std=float(gp.noise.detach().sqrt())*ys,
                   signal_std=float(gp.signal.detach().sqrt())*ys,
                   material_lengthscales=gp.lm.detach().cpu().tolist(),spatial_lengthscales=gp.lx.detach().cpu().tolist())
    ck.update(kind='svgp',norm={k:torch.as_tensor(v) for k,v in norm.items()},jitter=args.jitter,
              state_dict={k:v.detach().cpu() for k,v in gp.state_dict().items()},history=history)
    return ck,metrics


class GPInadequacy:
    """Reload trained GPs; predict in native FE DOF order.

    For scalability, field_moments returns covariance as D + BB^T (diagonal
    conditional GP plus inducing covariance). This approximation preserves all
    marginal variances but omits off-diagonal conditional covariance. Exact
    dense covariance and exact projected covariance are also available.
    Methods are differentiable w.r.t. the AS coordinates/material input.
    """
    def __init__(self, directory, device='cpu', dtype=torch.float64):
        root=Path(directory); self.device=torch.device(device); self.dtype=dtype
        self.metadata=json.loads((root/'settings.json').read_text())
        if self.metadata.get('complete') is not True: raise ValueError('GP training incomplete.')
        if hash_file(root/'layout.npz')!=self.metadata['layout_sha256']: raise ValueError('GP layout checksum mismatch.')
        with np.load(root/'layout.npz',allow_pickle=False) as f:
            self.layout={k:f[k] for k in f.files}
        self.input_mean=tensor(self.layout['input_mean'],self.device,dtype)
        self.input_encoder=tensor(self.layout['input_encoder'],self.device,dtype)
        self.models={}
        for field in FIELDS:
            for c in components(field):
                k=key(field,c)
                p=torch.load(root/f'{k}.pt',map_location='cpu',weights_only=True)
                expected=np.flatnonzero((self.layout[f'{field}_components']==c)&~self.layout[f'{field}_constrained_mask'])
                if (p['field']!=field or p['component']!=c or p['n_as']!=self.input_encoder.shape[0] or
                        not np.array_equal(p['ids'].numpy(),expected)):
                    raise ValueError(f'GP checkpoint layout mismatch: {k}')
                p['ids']=p['ids'].to(self.device)
                if p['kind']=='svgp':
                    p['norm']={a:b.to(self.device,dtype) for a,b in p['norm'].items()}
                    gp=SparseVariationalGP(p['state_dict']['inducing'].to(self.device,dtype),p['n_as'],p['jitter'])
                    gp.load_state_dict(p['state_dict']); gp.requires_grad_(False); gp.eval()
                    p['gp']=gp
                self.models[k]=p

    def encode(self,m):
        """Map one physical material realization to original unstandardized AS coordinates."""
        m=torch.as_tensor(m,device=self.device,dtype=self.dtype)
        if m.shape!=self.input_mean.shape: raise ValueError('Expected a single full material field.')
        return self.input_encoder@(m-self.input_mean)

    def _z(self,xi):
        z=torch.as_tensor(xi,device=self.device,dtype=self.dtype)
        if z.shape!=(self.input_encoder.shape[0],): raise ValueError('Expected one AS coefficient vector.')
        return z

    def _blocks(self,field,p,z,chunk):
        gp,norm=p['gp'],p['norm']; ids=p['ids']; L=gp.inducing_root(); S=gp.variational_root()
        coords=self.layout[f'{field}_dof_coordinates']; zz=((z-norm['z_mean'])/norm['z_scale'])@norm['z_transform']
        for start in range(0,len(ids),chunk):
            idx=ids[start:start+chunk]
            x=tensor(coords[idx.cpu().numpy()],self.device,self.dtype)
            x=(x-norm['x_mean'])/norm['x_scale']
            X=torch.cat((zz.expand(len(idx),-1),x),dim=1)
            mu,d,B,A=gp.features(X,L,S); scale=norm['y_scale']
            yield idx,mu*scale+norm['y_mean'],d*scale.square(),B*scale,A*scale,X

    def field_moments(self,field,xi,chunk=4096,include_noise=False,return_factors=False):
        """Return mean, latent variance and optional (diagonal, component factors).

        Factors are tuples (native DOF indices, B) so independent components
        need not be padded to the full field dimension. Noise is optional and
        represents error-observation noise, not latent inadequacy uncertainty.
        """
        if chunk<1: raise ValueError('chunk must be positive')
        z=self._z(xi); n=len(self.layout[f'{field}_components'])
        mean=z.new_zeros(n); var=z.new_zeros(n); diag=z.new_zeros(n); factors=[]
        for c in components(field):
            p=self.models[key(field,c)]; ids=p['ids']
            if p['kind']=='constant':
                mean=mean.index_fill(0,ids,float(p['value'])); continue
            roots=[]
            for idx,mu,d,B,_,_ in self._blocks(field,p,z,chunk):
                if include_noise: d=d+p['gp'].noise*p['norm']['y_scale'].square()
                mean=mean.index_copy(0,idx,mu); var=var.index_copy(0,idx,d+B.square().sum(1))
                if return_factors:
                    diag=diag.index_copy(0,idx,d); roots.append(B)
            if return_factors: factors.append((ids,torch.cat(roots,dim=0)))
        result=dict(mean=mean,variance=var)
        if return_factors: result.update(diagonal=diag,factors=factors)
        return result

    def predict(self,m,**kwargs):
        xi=self.encode(m)
        return {f:self.field_moments(f,xi,**kwargs) for f in FIELDS}

    def projected_moments(self,field,xi,encoder,chunk=2048,exact=False,include_noise=False):
        """Mean E mu and covariance E C E^T, without dense full FE covariance.

        Default: diagonal conditional approximation + inducing factor. Exact:
        stream all spatial kernel blocks; O(n_dof^2) kernel work. All results
        include cross-POD-coordinate covariance within each field.
        """
        if chunk<1: raise ValueError('chunk must be positive')
        z=self._z(xi); E=torch.as_tensor(encoder,device=self.device,dtype=self.dtype)
        if E.ndim!=2 or E.shape[1]!=len(self.layout[f'{field}_components']):
            raise ValueError('Encoder must have shape (r, field_dofs).')
        mean=z.new_zeros(E.shape[0]); cov=z.new_zeros((E.shape[0],E.shape[0]))
        for c in components(field):
            p=self.models[key(field,c)]; ids=p['ids']
            if p['kind']=='constant':
                mean=mean+E[:,ids].sum(1)*float(p['value']); continue
            gp=p['gp']; scale=p['norm']['y_scale']; M=len(gp.a)
            EB=z.new_zeros((E.shape[0],M)); EA=torch.zeros_like(EB); records=[]
            for idx,mu,d,B,A,X in self._blocks(field,p,z,chunk):
                Q=E[:,idx]; mean=mean+Q@mu; EB=EB+Q@B
                if exact:
                    EA=EA+Q@A.T; records.append((Q,X))
                    if include_noise: cov=cov+gp.noise*scale.square()*(Q@Q.T)
                else:
                    if include_noise: d=d+gp.noise*scale.square()
                    cov=cov+(Q*d)@Q.T
            cov=cov+EB@EB.T
            if exact:
                cov=cov-EA@EA.T
                for i,(Qi,Xi) in enumerate(records):
                    for j in range(i+1):
                        Qj,Xj=records[j]; block=scale.square()*(Qi@gp.kernel(Xi,Xj)@Qj.T)
                        cov=cov+block if i==j else cov+block+block.T
        return mean,(cov+cov.T)*.5

    def dense_moments(self,field,xi,max_dofs=4000,include_noise=False):
        """Exact dense covariance for small spaces only; do not use on full 3D mesh."""
        n=len(self.layout[f'{field}_components'])
        if n>max_dofs: raise MemoryError('Use projected_moments or field_moments for large FE fields.')
        z=self._z(xi); mean=z.new_zeros(n); C=z.new_zeros((n,n))
        for c in components(field):
            p=self.models[key(field,c)]; ids=p['ids']
            if p['kind']=='constant':
                mean=mean.index_fill(0,ids,float(p['value'])); continue
            idx,mu,d,B,A,X=next(self._blocks(field,p,z,len(ids)))
            gp=p['gp']; scale=p['norm']['y_scale']
            block=scale.square()*gp.kernel(X,X)-A.T@A+B@B.T
            if include_noise: block=block+torch.eye(len(ids),device=self.device,dtype=self.dtype)*gp.noise*scale.square()
            mean=mean.index_copy(0,idx,mu); C=C.index_put((idx[:,None],idx[None,:]),block)
        return mean,(C+C.T)*.5


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('error_data'))
    p.add_argument('--output',type=Path,default=Path('gp_results'))
    p.add_argument('--inducing',type=int,default=256)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch-size',type=int,default=2048)
    p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--jitter',type=float,default=1e-6)
    p.add_argument('--grad-clip',type=float,default=10.)
    p.add_argument('--eval-pairs',type=int,default=20000)
    p.add_argument('--log-every',type=int,default=100)
    p.add_argument('--seed',type=int,default=9012)
    p.add_argument('--device',default='cpu')
    p.add_argument('--dtype',choices=('float32','float64'),default='float64')
    p.add_argument('--learn-inducing',action=argparse.BooleanOptionalAction,default=True,help='Optimize inducing locations as well as variational parameters')
    args=p.parse_args()
    if min(args.inducing,args.steps,args.batch_size,args.eval_pairs,args.log_every)<1 or args.seed<0 or min(args.lr,args.jitter,args.grad_clip)<=0:
        p.error('Invalid GP training settings.')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    ds=ErrorDataset(args.data); device=torch.device(args.device); dtype=getattr(torch,args.dtype)
    root=args.output
    if root.exists() and any(root.iterdir()): raise FileExistsError(f'Output directory not empty: {root}')
    root.mkdir(parents=True,exist_ok=True)
    # Self-contained inference layout, preserving original native ordering.
    import shutil
    shutil.copyfile(args.data/'layout.npz',root/'layout.npz')
    metadata=dict(complete=False,source_data=str(args.data.resolve()),source_metadata=ds.metadata,
                  layout_sha256=hash_file(root/'layout.npz'),field_order=list(FIELDS),
                  kernel='normalized H1 RBF (AS basis) x ARD Matern-5/2 (xyz)',variational='whitened full covariance',
                  settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  covariance='independent scalar components; latent GP covariance excludes observation noise')
    write_json(root/'settings.json',metadata)
    torch.manual_seed(args.seed); metrics={}; i=0
    for field in FIELDS:
        for c in components(field):
            name=key(field,c); ck,metrics[name]=fit_component(ds,field,c,args,device,dtype,args.seed+i)
            torch.save(ck,root/f'{name}.pt'); i+=1
            write_json(root/'metrics.json',metrics)
    metadata['complete']=True; write_json(root/'settings.json',metadata)
    LOG.info('Saved all component GPs to %s',root)


if __name__=='__main__':
    main()
