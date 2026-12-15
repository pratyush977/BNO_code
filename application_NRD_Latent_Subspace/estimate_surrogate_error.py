"""Residual-based a posteriori error estimation at the preliminary MAP."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from nrd_model import NRDModel
from run_data_generation import stage_seed, load
from train_bno_ls import load_surrogate, predict, write_json


def load_preliminary(checkpoint, data_file, device='cpu'):
    net,ck=load_surrogate(checkpoint,device); data=load(data_file)
    if data['metadata']['stage']!='pre' or ck['dataset_metadata']['stage']!='pre':
        raise ValueError('Residual observations must use the Dpre model and basis.')
    if data['metadata']!=ck['dataset_metadata']: raise ValueError('Preliminary dataset metadata differs.')
    for key in ('input_encoder','input_decoder','output_decoder','parameter_mean','targets','parameter_dof_coordinates'):
        if not np.array_equal(ck[key],data[key]): raise ValueError(f'Preliminary checkpoint mismatch: {key}')
    model=NRDModel(ck['dataset_metadata'])
    if not np.array_equal(model.coords,data['targets']) or not np.array_equal(model.param_coords,data['parameter_dof_coordinates']):
        raise ValueError('Reconstructed FE layout differs from Dpre.')
    return model,net,ck,data


def estimate_error(model,net,ck,parameter):
    """One Newton correction at the native CG2 prediction."""
    u=predict(net,ck,parameter).detach().cpu().numpy()
    u[model.bottom]=0.
    return u,model.correction(parameter,u)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_file',default='data/pre/data.pkl')
    p.add_argument('--checkpoint',default='training_result/surrogate_lrsfn_laplace.pt')
    p.add_argument('--output_path',default='error_estimation')
    p.add_argument('--n_samples',type=int,default=25)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--device',default='cpu')
    p.add_argument('--skip_reference',action='store_true')
    p.add_argument('--skip_paraview',action='store_true');a=p.parse_args()
    if a.n_samples<1: p.error('Positive sample count required.')
    model,net,ck,_=load_preliminary(a.checkpoint,a.data_file,a.device)
    out=Path(a.output_path);out.mkdir(parents=True,exist_ok=True)
    sampler=model.sampler(stage_seed(a.seed,'diagnostic'));M=model.state_mass();rows=[]
    def norm(v):return np.sqrt(max(0.,v@(M@v)))
    for i in range(a.n_samples):
        m=next(sampler);u,e=estimate_error(model,net,ck,m);fields=dict(u_pred=u,error_estimated=e,u_corrected=u+e)
        row=dict(sample=i,estimated_error_l2=float(norm(e)))
        if not a.skip_reference:
            ref=model.solve(m);fields.update(u_true=ref,error_true=ref-u)
            row.update(relative_prediction_error=float(norm(ref-u)/max(norm(ref),1e-15)),
                       relative_corrected_error=float(norm(ref-u-e)/max(norm(ref),1e-15)))
        np.savez_compressed(out/f'sample_{i:04d}.npz',parameter=m,targets=model.coords,**fields)
        if not a.skip_paraview:
            for name,v in fields.items():model.export(out/f'{name}_{i:04d}.pvd',v,name)
        rows.append(row);print(row,flush=True)
    write_json(out/'metrics.json',rows)


if __name__=='__main__':main()
