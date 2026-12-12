"""Differentiable Bayesian neural operator for design optimization.

Loads the trained operator, verifies FE layout, and computes sample
quantities of interest and design derivatives through autograd.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import numpy as np
import torch
import dolfin as df
from mixture_model import FIELDS, MixtureModel, load_mesh, set_vector
from bno_train import BayesianNeuralOperator
from torch_postprocess import TetraPostprocessor

LOG = logging.getLogger(__name__)


def vertex_map(V, dim):
    """Verify vertex-major layout and vector component identities explicitly."""
    mesh = V.mesh()
    x = mesh.coordinates()
    ids = np.asarray(df.vertex_to_dof_map(V),dtype=np.int64).reshape(len(x),dim)
    coords = V.tabulate_dof_coordinates().reshape(-1,3)
    if len(coords) != ids.size or not np.array_equal(np.sort(ids.ravel()),np.arange(len(coords))):
        raise ValueError('Expected complete CG1 vertex-to-DOF map.')
    if not np.allclose(coords[ids],x[:,None,:],atol=1e-12,rtol=0):
        raise ValueError('Vertex/DOF coordinate mismatch.')
    if dim > 1:
        for c in range(dim):
            if not np.array_equal(np.sort(ids[:,c]),np.sort(V.sub(c).dofmap().dofs())):
                raise ValueError('Vector vertex-to-DOF component mismatch.')
    return ids[:,0] if dim == 1 else ids


def load_model(data_dir, checkpoint, device, gp_directory=None):
    """Recover exact FE spaces and trained artifact; refuse incompatible layouts."""
    root = Path(data_dir)
    metadata = json.loads((root/'settings.json').read_text())
    if metadata.get('complete') is not True or tuple(metadata['field_order']) != FIELDS:
        raise ValueError('Incomplete or incompatible six-field dataset.')
    if metadata.get('boundary_condition') != 'displacement-controlled holes':
        raise ValueError('Expected the displacement-controlled training dataset.')
    model = MixtureModel(load_mesh(root/'mesh.xml'), metadata['model'])
    path = root/'reduced_data.npz'
    with np.load(path,allow_pickle=False) as d:
        for V,name in [(model.Vm,'input')]+list(zip(model.spaces,FIELDS)):
            x = V.tabulate_dof_coordinates().reshape(-1,3)
            if x.shape != d[name+'_dof_coordinates'].shape or not np.allclose(x,d[name+'_dof_coordinates'],atol=1e-12,rtol=0):
                raise ValueError(f'DOF coordinate mismatch: {name}')
        for f,idx in zip(FIELDS,model.maps):
            if not np.array_equal(idx,d[f+'_mixed_dofs']):
                raise ValueError(f'Mixed DOF mapping mismatch: {f}')
        if not np.array_equal(model.constrained_dofs,d['constrained_mixed_dofs']):
            raise ValueError('Boundary layout mismatch.')
    # Avoid accidentally using an RI checkpoint as an uncorrected vBNO.
    ckpt = torch.load(checkpoint,map_location='cpu',weights_only=True)
    is_ri = ckpt.get('model_type') == 'ri_bno'
    del ckpt
    if is_ri != (gp_directory is not None):
        raise ValueError('Supply --gp only for an RI-BNO checkpoint (required for RI).')
    if is_ri:
        from train_ri_bno import ResidualInformedBNO
        bno = ResidualInformedBNO.load(checkpoint,path,gp_directory,device=device)
    else:
        bno = BayesianNeuralOperator.load(checkpoint,path,device=device)
    if set((bno.base if is_ri else bno).slices) != set(FIELDS):
        raise ValueError('BNO must predict the six mixture state fields.')
    return model,bno,metadata


class BNOSampleProblem:
    """No FE forward, adjoint or incremental solve; one sample at a time.

    A sample is (latent GRF row, fixed posterior weight vector or None).
    Returned derivatives are with respect to physical design coefficients z.
    The risk layer applies the logistic y-to-z chain rule separately.
    """
    def __init__(self,model,bno,args):
        self.model,self.bno,self.V,self.args = model,bno,model.Vm,args
        self.device,self.dtype = bno.device,bno.dtype
        self.base = getattr(bno,'base',bno)
        self.gp = None
        if hasattr(bno,'gp'):
            from gp_mean import GPMeanCorrection
            self.gp = GPMeanCorrection(bno.gp,args.gp_chunk,args.cache_gp_spatial)
        self.input_ids = self.index(vertex_map(self.V,1))
        self.field_ids = {f:self.index(vertex_map(V,3 if f in ('u_s','u_f') else 1))
                          for f,V in zip(FIELDS,model.spaces)}
        values = {}
        for bc in model.bcs:
            values.update(bc.get_boundary_values())
        self.fixed = {}
        for f,mixed in zip(FIELDS,model.maps):
            local = np.array([i for i,j in enumerate(mixed) if j in values],dtype=np.int64)
            self.fixed[f] = (self.index(local),self.tensor([values[mixed[i]] for i in local]))
        self.post = TetraPostprocessor(model.mesh.coordinates(),model.mesh.cells(),model.cfg,
                    device=self.device,dtype=self.dtype,exponent=args.exponent,
                    degree=args.quadrature_degree or model.cfg['quadrature_degree'],
                    rule=args.quadrature_rule,chunk=args.cell_chunk,
                    material_quadrature=args.material_quadrature,recompute=not args.no_checkpoint)
        # Prime the fixed basis cache outside differentiation.
        with torch.no_grad():
            self.base.basis('input_mean'); self.base.basis('input_encoder')
            for f in FIELDS:
                self.base.basis(f+'_mean'); self.base.basis(f+'_decoder')
        if self.dtype != torch.float64:
            LOG.warning('Checkpoint uses %s; float64 recommended for derivative checks/Newton-CG.',self.dtype)

    def tensor(self,x):
        return torch.as_tensor(x,device=self.device,dtype=self.dtype)

    def index(self,x):
        return torch.as_tensor(x,device=self.device,dtype=torch.long)

    def state(self,z,sample):
        latent,weights = sample
        m = self.tensor(latent)
        phi = self.post.fraction(z,m)
        xi = self.base.encode(phi)
        fields = self.base.decode(self.base.predict_latent(xi,weights))
        if self.gp is not None:
            correction = self.gp(xi)
            fields = {f:fields[f]+correction[f] for f in FIELDS}
        for f in FIELDS:
            ids,values = self.fixed[f]
            if len(ids):
                fields[f] = fields[f].index_copy(0,ids,values)
        return phi,m,fields

    def qois(self,z,sample):
        phi,m,fields = self.state(z,sample)
        temps = torch.stack([fields[f][self.field_ids[f]] for f in FIELDS[:3]],dim=-1)
        us = fields['u_s'][self.field_ids['u_s']]
        uf = fields['u_f'][self.field_ids['u_f']]
        return self.post(z[self.input_ids],m[self.input_ids],phi[self.input_ids],temps,us,uf)

    def forward(self,z,sample):
        with torch.no_grad():
            values = self.qois(self.tensor(z),sample).cpu().numpy().astype(np.float64)
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite BNO sample QoI.')
        return None,values  # No cached full state in sample-average risk.

    def derivatives(self,z,sample,direction=None):
        """Autograd gradient and optional exact Hessian-vector product of Q,I_T."""
        x = self.tensor(z).detach().clone().requires_grad_(True)
        values = self.qois(x,sample)
        G,H = [],[]
        for i in range(2):
            grad, = torch.autograd.grad(values[i],x,create_graph=direction is not None,
                                        retain_graph=(direction is not None or i==0))
            G.append(grad.detach().cpu().numpy().astype(np.float64))
            if direction is not None:
                hv, = torch.autograd.grad((grad*self.tensor(direction)).sum(),x,retain_graph=i==0)
                H.append(hv.detach().cpu().numpy().astype(np.float64))
        G = np.array(G)
        if not np.isfinite(G).all() or (H and not np.isfinite(H).all()):
            raise FloatingPointError('Nonfinite BNO sample derivatives.')
        return G if direction is None else (G,np.array(H))

    def numpy_state(self,z,sample):
        with torch.no_grad():
            phi,_,fields = self.state(self.tensor(z),sample)
            u = np.empty(self.model.W.dim(),dtype=np.float64)
            for f,idx in zip(FIELDS,self.model.maps):
                u[idx] = fields[f].cpu().numpy()
            p = phi.cpu().numpy().astype(np.float64)
        if not np.isfinite(u).all() or not np.isfinite(p).all():
            raise FloatingPointError('Nonfinite predicted state.')
        return p,u

    def verify_qoi(self,z,sample):
        """Compare Torch QoIs with UFL assembly on identical predicted states.

        Does NOT solve the PDE. Nonpolynomial symbolic sigmoid quadrature
        differences may remain if a different quadrature rule is selected.
        """
        from qoi import thermal_form
        from qoi_constraint import stress_power_form
        from types import SimpleNamespace
        model = self.model
        phi,u = self.numpy_state(z,sample)
        uf,zf,mf,pf = (df.Function(model.W),df.Function(self.V),df.Function(self.V),df.Function(self.V))
        for fun,arr in [(uf,u),(zf,z),(mf,sample[0]),(pf,phi)]:
            set_vector(fun.vector(),arr)
        mat = pf if self.args.material_quadrature == 'nodal' else 1/(1+df.exp(-(self.post.lo+(1-zf)*(self.post.hi-self.post.lo)+mf)))
        # Keep the original model untouched; only override dx in this view.
        view = SimpleNamespace(cfg=model.cfg,fractions=model.fractions,stress=model.stress,
            dx=df.Measure('dx',domain=model.mesh,metadata={'quadrature_degree':self.args.quadrature_degree or model.cfg['quadrature_degree']}))
        fe = np.array([df.assemble(thermal_form(view,uf,mat)),df.assemble(stress_power_form(view,uf,mat,self.args.exponent))])
        _,pt = self.forward(z,sample)
        return dict(torch=pt.tolist(),ufl=fe.tolist(),absolute_error=np.abs(pt-fe).tolist(),
                    relative_error=(np.abs(pt-fe)/np.maximum(np.abs(fe),1e-15)).tolist())
