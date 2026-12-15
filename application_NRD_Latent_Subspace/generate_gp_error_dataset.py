"""Generate 512 independent RI or direct FE-error observations for Example 1."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import time
import numpy as np
from estimate_surrogate_error import load_preliminary, estimate_error
from train_bno_ls import predict, write_json
from run_data_generation import stage_seed, save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_file',default='data/pre/data.pkl')
    p.add_argument('--checkpoint',default='training_result/surrogate_lrsfn_laplace.pt')
    p.add_argument('--output_path',default='error_data')
    p.add_argument('--n_samples',type=int,default=512)
    p.add_argument('--ntargets',type=int,default=26,help='GP observation points per axis (not the FE resolution).')
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--mode',choices=('residual','fe_error'),default='residual')
    p.add_argument('--device',default='cpu')
    p.add_argument('--n_export',type=int,default=5)
    p.add_argument('--skip_paraview',action='store_true')
    p.add_argument('--overwrite',action='store_true');a=p.parse_args()
    if a.n_samples<1 or a.ntargets<2 or a.n_export<0:p.error('Invalid sample, grid or export count.')
    out=Path(a.output_path);out.mkdir(parents=True,exist_ok=True);path=out/'error_data.pkl'
    if path.exists() and not a.overwrite:raise FileExistsError(path)
    model,net,ck,data=load_preliminary(a.checkpoint,a.data_file,a.device)
    seed=stage_seed(a.seed,'error')
    if seed==data['metadata']['effective_seed']:raise ValueError('Error and preliminary streams coincide.')
    sampler=model.sampler(seed);axis=np.linspace(0,1,a.ntargets);targets=np.array([(x,y) for x in axis for y in axis])
    m=np.empty((a.n_samples,model.Vm.dim()));e=np.empty((a.n_samples,model.V.dim()));y=np.empty((a.n_samples,len(targets)));times=[]
    for i in range(a.n_samples):
        m[i]=next(sampler);start=time.perf_counter()
        if a.mode=='residual':_,e[i]=estimate_error(model,net,ck,m[i])
        else:e[i]=model.solve(m[i])-predict(net,ck,m[i]).detach().cpu().numpy()
        e[i,model.bottom]=0.;y[i]=model.evaluate(e[i],targets);y[i,np.isclose(targets[:,1],0.)]=0.
        times.append(time.perf_counter()-start)
        if i<a.n_export and not a.skip_paraview:model.export(out/f'error_{i:04d}.pvd',e[i],'EstimatedError')
        if (i+1)%max(1,a.n_samples//20)==0:print(f'{a.mode} {i+1}/{a.n_samples}',flush=True)
    ie,dec,mean=(data[k] for k in ('input_encoder','input_decoder','parameter_mean'))
    meta={**model.settings,**vars(a),'effective_seed':seed,'pre_seed':data['metadata']['effective_seed'],'pre_checkpoint_sha256':hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()}
    result=dict(parameter=m,error_estimated=e,observable=y,targets=targets,parameter_dof_coordinates=model.param_coords,
                error_dof_coordinates=model.coords,input_encoder=ie,input_decoder=dec,parameter_mean=mean,
                reduced_parameter=(m-mean)@ie.T,metadata=meta,prediction_estimation_seconds=np.array(times),
                error_estimated_mean=e.mean(0),observable_mean=y.mean(0))
    save(path,result);write_json(out/'config.json',meta)
    M,K=model.parameter_grams();np.savez_compressed(out/'gram_matrices.npz',W_L2=M.toarray(),W_grad=K.toarray(),area=1.,parameter_dof_coordinates=model.param_coords)
    np.save(out/'mean_error.npy',e.mean(0))
    if not a.skip_paraview:model.export(out/'mean_error.pvd',e.mean(0),'MeanError')
    print(f'Saved {path}')


if __name__=='__main__':main()
