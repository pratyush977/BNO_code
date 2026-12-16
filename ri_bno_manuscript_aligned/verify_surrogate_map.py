"""Propagate a surrogate-inferred MAP through patient-initialized FE dynamics.

Interpolate log mobility/proliferation from the registered common domain to the
patient mesh. No extrapolation and no refitting. Output is vertex sampled.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from invert_tumor_fe import df, require_dolfin, Physics, TumorTrajectory, field
from train_tumor_gp import export_vtu, assemble_cg1_grams


def mesh_from_archive(data):
    mesh=df.Mesh(); editor=df.MeshEditor(); editor.open(mesh,'triangle',2,2)
    editor.init_vertices(len(data['mesh_coordinates'])); editor.init_cells(len(data['mesh_cells']))
    for i,x in enumerate(data['mesh_coordinates']): editor.add_vertex(i,np.asarray(x,dtype=float))
    for i,c in enumerate(data['mesh_cells']): editor.add_cell(i,np.asarray(c,dtype=np.uintp))
    editor.close(); return mesh


def permutation(source,target):
    dist,ids=cKDTree(source).query(target)
    if dist.max()>1e-7 or len(np.unique(ids))!=len(ids): raise ValueError('Coordinate ordering mismatch.')
    return ids


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--surrogate-map',type=Path,required=True)
    p.add_argument('--fe-result',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=Path('verification'))
    a=p.parse_args(argv); require_dolfin()
    with np.load(a.surrogate_map,allow_pickle=False) as data: src={k:data[k] for k in data.files}
    with np.load(a.fe_result,allow_pickle=False) as data: dst={k:data[k] for k in data.files}
    cfg=json.loads((a.fe_result.parent/'config.json').read_text()); physics=Physics(**cfg['physics'])
    source=mesh_from_archive(src); target=mesh_from_archive(dst)
    Vs,Vt=df.FunctionSpace(source,'CG',1),df.FunctionSpace(target,'CG',1)
    ps=permutation(src['dof_coordinates'],Vs.tabulate_dof_coordinates()); pt=permutation(dst['dof_coordinates'],Vt.tabulate_dof_coordinates())
    logs=[]
    for values in src['m']:
        f=field(Vs,np.log(values[ps]))
        f.set_allow_extrapolation(False)
        try: logs.append(df.interpolate(f,Vt).vector().get_local())
        except RuntimeError as e: raise ValueError('Patient mesh is outside common domain or not registered.') from e
    model=TumorTrajectory(Vt,dst['u_0'][pt],dst['n_0'][pt],physics,log_parameters=True)
    m=np.concatenate(logs); traj=model.forward(m); u=traj[-1][model.obs_indices[0]]
    back=np.argsort(pt); physical=np.exp(m.reshape(2,-1))[:,back]; u=u[back]
    fields=dict(D_MAP=physical[0],G_MAP=physical[1],u_T_FE_verified=u,u_MRI=dst['u_MRI'])
    mass,_,_=assemble_cg1_grams(dst); weights=np.asarray(mass.sum(1)).ravel(); a1=u>.2; a2=dst['u_MRI']>=.5; den=weights@(a1.astype(float)+a2.astype(float)); dice=float(2*(weights@(a1&a2))/den) if den else 1.
    a.output_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output_dir/'verified_map.npz',m=physical,**fields,dof_coordinates=dst['dof_coordinates'])
    export_vtu(a.output_dir/'verified_map.vtu',dst,fields)
    (a.output_dir/'metrics.json').write_text(json.dumps({'area_weighted_dice':dice},indent=2)+'\n')

if __name__=='__main__': main()
