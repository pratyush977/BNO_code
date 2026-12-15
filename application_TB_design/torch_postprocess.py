"""Differentiable thermal and mechanical post-processing.

Evaluates heat-flux and von Mises stress integrals on linear tetrahedra
using PyTorch, without additional PDE solves.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


def tetra_geometry(vertices, cells):
    """Physical basis gradients (cell, local vertex, xyz), |det J|."""
    vertices = np.asarray(vertices, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64)
    if cells.ndim != 2 or cells.shape[1] != 4:
        raise ValueError('Expected affine tetrahedra.')
    x = vertices[cells]
    jac = np.swapaxes(x[:, 1:] - x[:, :1], 1, 2)
    det = np.abs(np.linalg.det(jac))
    if not np.isfinite(det).all() or np.any(det <= 0):
        raise ValueError('Degenerate tetrahedron.')
    inv = np.linalg.inv(jac)
    gradients = np.concatenate((-inv.sum(axis=1, keepdims=True), inv), axis=1)
    return gradients, det


def tetra_quadrature(degree, rule='fiat'):
    """Reference tetrahedron barycentric nodes and weights (sum = 1/6)."""
    if rule == 'fiat':
        from FIAT.quadrature_schemes import create_quadrature
        from FIAT.reference_element import UFCTetrahedron
        q = create_quadrature(UFCTetrahedron(), degree, scheme='default')
        x, w = np.asarray(q.get_points()), np.asarray(q.get_weights())
    elif rule == 'duffy':
        # Jacobi weights include the Duffy Jacobian (1-a)^2 (1-b).
        from scipy.special import roots_jacobi
        n = (degree + 2) // 2
        a, wa = roots_jacobi(n, 2, 0)
        b, wb = roots_jacobi(n, 1, 0)
        c, wc = roots_jacobi(n, 0, 0)
        a, b, c = (a+1)/2, (b+1)/2, (c+1)/2
        A, B, C = np.meshgrid(a, b, c, indexing='ij')
        x = np.stack((A, (1-A)*B, (1-A)*(1-B)*C), -1).reshape(-1, 3)
        w = (wa[:,None,None]*wb[None,:,None]*wc[None,None,:]/64).ravel()
    else:
        raise ValueError(f'Unknown quadrature rule {rule}')
    bary = np.column_stack((1-x.sum(axis=1), x))
    if not np.isclose(w.sum(), 1/6) or np.any(bary < -1e-12):
        raise ValueError('Unexpected reference quadrature convention.')
    return bary, w


class TetraPostprocessor:
    """Integrate squared z-flux and von Mises stress power.

    Inputs are in vertex order, not FE coefficient order. The latter is
    converted by the driver. Chunking + non-reentrant checkpointing bounds
    temporary autograd activation memory, including second derivatives.
    """
    def __init__(self, vertices, cells, cfg, *, device='cpu', dtype=torch.float64,
                 exponent=2, degree=6, rule='fiat', chunk=16384,
                 material_quadrature='symbolic', recompute=True):
        if exponent < 2 or exponent % 2 or chunk < 1 or degree < 1:
            raise ValueError('Need positive chunk/degree and an even stress exponent >=2.')
        if material_quadrature not in ('symbolic', 'nodal'):
            raise ValueError('Invalid material quadrature mode.')
        gradients, det = tetra_geometry(vertices, cells)
        bary, w = tetra_quadrature(degree, rule)
        t = lambda x: torch.as_tensor(x, device=device, dtype=dtype)
        self.cells = torch.as_tensor(cells, device=device, dtype=torch.long)
        self.gradients, self.det = t(gradients), t(det)
        self.bary, self.w = t(bary), t(w)
        self.solid_share = float(cfg['solid_share'])
        self.phase_weighted_stress = bool(cfg.get('phase_weighted_stress',False))
        self.K = t(cfg['K'])
        self.mu_s = cfg['E_s']/(2*(1+cfg['nu_s']))
        self.mu_f = cfg['E_f']/(2*(1+cfg['nu_f']))
        self.lo = float(np.log(cfg['phi_min']/(1-cfg['phi_min'])))
        self.hi = float(np.log(cfg['phi_max']/(1-cfg['phi_max'])))
        self.exponent, self.chunk = exponent, chunk
        self.volume = float(det.sum()/6.)
        self.kappa = self.hi-self.lo
        self.material_quadrature, self.recompute = material_quadrature, recompute
        self.eye = torch.eye(3, device=device, dtype=dtype)

    def fraction(self, z, latent):
        return torch.sigmoid(self.kappa*(z + latent - 0.5))

    def deviatoric_strain(self, u, gradients):
        # grad(u)_{ij}=sum_a u_{a,i} grad(N_a)_j.
        G = torch.einsum('cai,caj->cij', u, gradients)
        sym = (G + G.transpose(-1,-2))/2
        return sym - sym.diagonal(dim1=-2,dim2=-1).sum(-1)[:,None,None]*self.eye/3

    def _block(self, z, m, fraction, temperatures, us, uf, start, stop):
        ids = self.cells[start:stop]
        grad = self.gradients[start:stop]
        if self.material_quadrature == 'symbolic':
            phi = self.fraction(z[ids]@self.bary.T, m[ids]@self.bary.T)
        else:
            phi = fraction[ids]@self.bary.T
        phis = self.solid_share*(1-phi)
        phig = (1-self.solid_share)*(1-phi)
        # CG1 gradients are constant on each affine tetrahedron.
        tz = torch.einsum('cai,ca->ci', temperatures[ids], grad[:,:,2])
        q = -(phis*self.K[0]*tz[:,0,None] + phig*self.K[1]*tz[:,1,None]
              + phi*self.K[2]*tz[:,2,None])
        # The hydrostatic pressure and Lamé volumetric terms vanish exactly
        # under dev(T); their omission here is algebraic, not a model change.
        S = 2*self.mu_s*self.deviatoric_strain(us[ids], grad)
        F = 2*self.mu_f*self.deviatoric_strain(uf[ids], grad)
        dev = (phis[:,:,None,None]*S[:,None]+phi[:,:,None,None]*F[:,None] if self.phase_weighted_stress else S[:,None]+F[:,None])
        vm2 = 1.5*(dev/1e6).square().sum((-1,-2))
        W = self.det[start:stop,None]*self.w[None,:]
        return torch.stack(((W*q.square()).sum(), (W*vm2.pow(self.exponent//2)).sum()/self.volume))

    def __call__(self, z, latent, fraction, temperatures, us, uf):
        n = z.numel()
        if (z.shape != (n,) or latent.shape != z.shape or fraction.shape != z.shape
                or temperatures.shape != (n,3) or us.shape != (n,3) or uf.shape != (n,3)):
            raise ValueError('Expected CG1 vertex arrays with correct scalar/vector shapes.')
        inputs = (z, latent, fraction, temperatures, us, uf)
        result = z.new_zeros(2)
        for start in range(0, len(self.cells), self.chunk):
            stop = min(start+self.chunk, len(self.cells))
            # Bind cell limits now, not by late-binding closure during backward.
            def block(*args, start=start, stop=stop):
                return self._block(*args, start, stop)
            if self.recompute and torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
                val = checkpoint(block, *inputs, use_reentrant=False)
            else:
                val = block(*inputs)
            result = result + val
        return result
