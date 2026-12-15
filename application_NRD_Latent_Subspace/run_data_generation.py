"""Generate independent FE datasets and train-only AS/POD bases (Table S1)."""
from __future__ import annotations
import argparse
import pickle
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, solve_triangular, eigh
from nrd_model import NRDModel, nrd_settings

STAGES = {'pre': 0, 'fit': 1, 'test': 2, 'vanilla': 3, 'error': 4, 'diagnostic': 5}
COUNTS = {'pre': 256, 'fit': 256, 'test': 256, 'vanilla': 1024}


def stage_seed(seed, stage):
    return int(np.random.SeedSequence([seed,STAGES[stage]]).generate_state(1)[0]) % (2**31-2)+1


def save(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f: pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)


def load(path):
    with open(path,'rb') as f: return pickle.load(f)


def pod(states, mass, rank):
    mean = states.mean(0); X = states-mean
    K = X @ (mass @ X.T) / (len(X)-1)
    vals, V = eigh((K+K.T)/2)
    order = np.argsort(vals)[::-1]; vals, V = vals[order], V[:,order]
    if rank >= len(X) or vals[rank-1] <= max(vals[0],1e-30)*1e-12:
        raise ValueError('Requested POD rank exceeds snapshot rank.')
    phi = X.T @ V[:,:rank] / np.sqrt((len(X)-1)*vals[:rank])
    enc = (mass @ phi).T
    if not np.allclose(enc @ phi,np.eye(rank),atol=1e-7):
        raise ValueError('POD mass orthogonality failed.')
    return mean, enc, phi, vals[:rank], float(vals[:rank].sum()/np.maximum(vals,0).sum())


def active_subspace(model, parameters, states, rank, n_samples, n_probes, seed):
    """Solve H_AS psi=lambda C_m^-1 psi using the prior covariance factor."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(parameters), min(n_samples,len(parameters)), replace=False)
    rows = []
    for j,i in enumerate(indices):
        rows.append(model.sensitivity_rows(parameters[i], states[i], n_probes, rng))
        print(f'AS sensitivity {j+1}/{len(indices)}', flush=True)
    G = np.vstack(rows)/np.sqrt(len(indices)*n_probes)
    L = cholesky(model.prior_covariance(), lower=True)
    # L.T H L = (G L).T (G L), so psi=L v and encoder=v.T L^-1.
    _, s, vt = np.linalg.svd(G @ L, full_matrices=False)
    if rank > len(s) or s[rank-1] <= s[0]*1e-12:
        raise ValueError('Requested AS rank exceeds estimated rank.')
    V = vt[:rank].T
    decoder = L @ V
    encoder = solve_triangular(L.T, V, lower=False).T
    if not np.allclose(encoder@decoder,np.eye(rank),atol=1e-7):
        raise ValueError('Prior-weighted AS orthogonality failed.')
    return encoder, decoder, s[:rank]**2, float(np.sum(s[:rank]**2)/np.sum(s**2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=tuple(COUNTS),default='pre')
    p.add_argument('--n_samples',type=int,default=None)
    p.add_argument('--output_path',default='data')
    p.add_argument('--basis_file',default='data/pre/data.pkl')
    p.add_argument('--nx',type=int,default=40)
    p.add_argument('--m_mean',type=float,default=0.)
    p.add_argument('--variance',type=float,default=.2)
    p.add_argument('--corr_len',type=float,default=.3)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--n_input_bases',type=int,default=20)
    p.add_argument('--n_output_bases',type=int,default=20)
    p.add_argument('--n_as_samples',type=int,default=100)
    p.add_argument('--n_probes',type=int,default=32)
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args(); n=a.n_samples if a.n_samples is not None else COUNTS[a.stage]
    if min(n,a.n_as_samples,a.n_probes,a.n_input_bases,a.n_output_bases)<1: p.error('Positive counts required.')
    path=Path(a.output_path)/a.stage/'data.pkl'
    if path.exists() and not a.overwrite: raise FileExistsError(path)
    settings={**nrd_settings(), **{k:getattr(a,k) for k in ('nx','m_mean','variance','corr_len','seed')}}
    model=NRDModel(settings); seed=stage_seed(a.seed,a.stage)
    m=np.empty((n,model.Vm.dim())); u=np.empty((n,model.V.dim())); sampler=model.sampler(seed)
    for i in range(n):
        m[i]=next(sampler); u[i]=model.solve(m[i])
        if (i+1)%max(1,n//20)==0: print(f'{a.stage} FE {i+1}/{n}',flush=True)
    mass=model.state_mass()
    data=dict(parameter=m,observable=u,targets=model.coords,parameter_dof_coordinates=model.param_coords,
              boundary_dofs=model.bottom,state_mass=mass,metadata=dict(**settings,stage=a.stage,effective_seed=seed,n_samples=n))
    if a.stage in ('pre','vanilla'):
        shift, oe, od, ov, energy=pod(u,mass,a.n_output_bases)
        ie,id_,iv,as_energy=active_subspace(model,m,u,a.n_input_bases,a.n_as_samples,a.n_probes,a.seed+99)
        data.update(input_encoder=ie,input_decoder=id_,input_eigenvalues=iv,output_encoder=oe,output_decoder=od,
                    output_eigenvalues=ov,parameter_mean=np.full(m.shape[1],a.m_mean),observable_mean=shift,
                    n_input_bases=a.n_input_bases,n_output_bases=a.n_output_bases,
                    as_energy=as_energy,pod_energy=energy)
        print(f'AS/POD retained energy: {as_energy:.6f}, {energy:.6f}')
    elif a.stage=='fit':
        base=load(a.basis_file)
        for key in ('nx','m_mean','variance','corr_len','state_degree','parameter_degree'):
            if base['metadata'][key]!=settings[key]: raise ValueError(f'Preliminary settings differ: {key}')
        for key in ('targets','parameter_dof_coordinates'):
            if not np.array_equal(base[key],data[key]): raise ValueError(f'FE ordering differs: {key}')
        for key in ('input_encoder','input_decoder','input_eigenvalues','output_encoder','output_decoder',
                    'output_eigenvalues','parameter_mean','observable_mean','n_input_bases','n_output_bases','as_energy','pod_energy'):
            data[key]=base[key]
    save(path,data); print(f'Saved {path}')


if __name__=='__main__': main()
