"""Independent common-sample FE validation of the FE, vBNO and RI-BNO designs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def tail_statistics(values, confidence=.95):
    """Empirical upper-tail CVaR, with fractional weight at the quantile."""
    x=np.sort(np.asarray(values,dtype=float))
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not 0<confidence<1:
        raise ValueError('Invalid samples or confidence')
    n=len(x); mass=n*(1-confidence); k=int(np.floor(mass+1e-12)); frac=max(0.,mass-k)
    total=x[-k:].sum() if k else 0.
    if frac>1e-12: total+=frac*x[-k-1]
    return dict(mean=float(x.mean()),VaR=float(x[max(0,int(np.ceil(confidence*n))-1)]),
                CVaR=float(total/mass),failure_fraction=float(np.mean(x>0)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='topology_pre',help='Original FE dataset (mesh and model settings)')
    p.add_argument('--fe',required=True); p.add_argument('--vbno',required=True); p.add_argument('--ri-bno',required=True)
    p.add_argument('--output',default='fe_validation'); p.add_argument('--n-samples',type=int,default=5000)
    p.add_argument('--seed',type=int,default=9876); p.add_argument('--q-critical',type=float,default=2.32)
    a=p.parse_args()
    if a.n_samples<1 or a.q_critical<=0: p.error('Invalid validation settings')
    import dolfin as df
    from mixture_model import MixtureModel,load_mesh
    from run_FE_mixture import FESampleProblem,sample_prior
    from qoi_constraint import stress_chain
    root=Path(a.data); meta=json.loads((root/'settings.json').read_text()); model=MixtureModel(load_mesh(root/'mesh.xml'),meta['model'])
    designs={}; settings={}
    for key,folder in [('FE',a.fe),('vBNO',a.vbno),('RI-BNO',a.ri_bno)]:
        folder=Path(folder); m=json.loads((folder/'settings.json').read_text()); settings[key]=m
        if m['model']!=meta['model'] or m['arguments'].get('loading','displacement')!='displacement': raise ValueError('Design model mismatch: '+key)
        if m['arguments'].get('weight_mode','map')!='map': raise ValueError('Paper design validation expects MAP-based designs')
        if int(m['arguments']['seed'])==a.seed: raise ValueError('Validation seed must differ from optimization')
        z=np.load(folder/'optimized_design.npy',allow_pickle=False)
        if z.shape!=(model.Vm.dim(),) or not np.isfinite(z).all() or np.any((z<0)|(z>1)): raise ValueError('Invalid design '+key)
        designs[key]=z
    if a.seed==int(meta['sampling']['seed']): raise ValueError('Choose independent validation seed')
    ref=settings['FE']['arguments']; keys=('corr_len','std','anisotropy','prior_dim','robin_bc','exponent','threshold','alpha_Q','alpha_f','eps_Q','eps_g','beta')
    for key,s in settings.items():
        if any(s['arguments'][k]!=ref[k] for k in keys): raise ValueError('Risk or prior settings differ: '+key)
    opts=SimpleNamespace(**{k:ref[k] for k in keys},seed=a.seed,n_samples=a.n_samples)
    samples,prior=sample_prior(model.Vm,opts)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False); np.save(out/'uncertainty_samples.npy',samples)
    problem=FESampleProblem(model,opts); report={}
    for key,z in designs.items():
        values=np.lib.format.open_memmap(out/f'{key}_qoi.npy',mode='w+',dtype='float64',shape=(len(samples),4))
        for i,m in enumerate(samples):
            _,(Q,I)=problem.forward(z,m); g=stress_chain(I,opts.exponent,opts.threshold)[0]
            values[i]=Q,g,(Q-a.q_critical)/a.q_critical,g/opts.threshold
            if (i+1)%25==0: values.flush(); print(f'{key}: {i+1}/{len(samples)}',flush=True)
        values.flush(); report[key]={name:tail_statistics(values[:,j],.95) for j,name in enumerate(('Q','g_MPa','r_Q','r_T'))}
        # Q and g use different failure definitions; failure fractions belong to indicators.
        report[key]['Q'].pop('failure_fraction')
        (out/'risk_statistics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (out/'settings.json').write_text(json.dumps(dict(arguments=vars(a),prior=prior,columns=['Q','g_MPa','r_Q','r_T'],complete=True),indent=2)+'\n')

if __name__=='__main__': main()
