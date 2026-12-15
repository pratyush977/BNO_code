"""Exact separable SVGP mean for twice-differentiable RI-BNO design.

The saved GP uses torch.cdist, whose double backward is not implemented on
some PyTorch versions. Spatial distances are fixed; material distances use
explicit squared differences. No GP covariance or new fitting is required.
"""
import math
import torch
from torch.utils.checkpoint import checkpoint

from train_gp_inadequacy import FIELDS, components, key


class GPMeanCorrection:
    def __init__(self, gp, chunk=4096, cache_spatial=False):
        self.gp, self.chunk = gp, chunk
        self.models = {}
        if chunk < 1:
            raise ValueError('GP chunk must be positive.')
        with torch.no_grad():
            for field in FIELDS:
                for c in components(field):
                    k = key(field,c)
                    p = gp.models[k]
                    if p['kind'] == 'constant':
                        self.models[k] = (p, None, None, None, None)
                        continue
                    net, norm, ids = p['gp'], p['norm'], p['ids']
                    L = net.inducing_root()
                    alpha = torch.linalg.solve_triangular(L.T, net.a[:,None], upper=True).squeeze(1)
                    coords = torch.as_tensor(gp.layout[f'{field}_dof_coordinates'][ids.cpu().numpy()],
                                             device=gp.device, dtype=gp.dtype)
                    coords = ((coords-norm['x_mean'])/norm['x_scale'])/net.lx
                    centers = net.inducing[:,net.n_as:]/net.lx
                    scaled_inducing = net.inducing[:,:net.n_as]/net.lm
                    cached = None
                    if cache_spatial:
                        cached = torch.empty((len(ids),len(alpha)),device=gp.device,dtype=gp.dtype)
                        for i in range(0,len(ids),chunk):
                            cached[i:i+chunk] = self.spatial(coords[i:i+chunk], centers)
                    self.models[k] = (p, alpha, coords, scaled_inducing, cached)

    @staticmethod
    def spatial(coords, centers):
        with torch.no_grad():
            r = math.sqrt(5)*torch.cdist(coords,centers)
            return (1+r+r.square()/3)*torch.exp(-r)

    def field(self, field, xi):
        out = xi.new_zeros(len(self.gp.layout[f'{field}_components']))
        for c in components(field):
            p, alpha, coords, zm, cached = self.models[key(field,c)]
            ids = p['ids']
            if p['kind'] == 'constant':
                out = out.index_fill(0, ids, float(p['value']))
                continue
            gp, norm = p['gp'], p['norm']
            z = (((xi-norm['z_mean'])/norm['z_scale'])@norm['z_transform'])/gp.lm
            # Analytically identical to the RBF material factor in the GP.
            coef = gp.signal*alpha*torch.exp(-0.5*(zm-z).square().sum(1))
            centers = gp.inducing[:,gp.n_as:]/gp.lx
            chunks = []
            for i in range(0,len(ids),self.chunk):
                sl = slice(i,min(i+self.chunk,len(ids)))
                if cached is not None:
                    value = cached[sl]@coef
                else:
                    def block(a, sl=sl, coords=coords, centers=centers):
                        return self.spatial(coords[sl], centers)@a
                    value = (checkpoint(block, coef, use_reentrant=False)
                             if torch.is_grad_enabled() and coef.requires_grad else block(coef))
                chunks.append(value)
            if chunks:
                mean = torch.cat(chunks)*norm['y_scale']+norm['y_mean']
                out = out.index_copy(0,ids,mean)
        return out

    def __call__(self, xi):
        return {f:self.field(f,xi) for f in FIELDS}
