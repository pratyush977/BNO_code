"""Bayesian neural operator model and training algorithms.

Defines the latent ResNet, Bayesian objective, LRSFN optimization,
low-rank Laplace posterior, and differentiable field prediction.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

LOG = logging.getLogger(__name__)


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, width), nn.GELU(),
                                    nn.Linear(width, width))

    def forward(self, x):
        return x + self.layers(x)


class LatentResNet(nn.Module):
    def __init__(self, n_input: int, n_output: int, width: int = 64, depth: int = 3):
        super().__init__()
        self.input = nn.Linear(n_input, width)
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(depth)))
        self.output = nn.Linear(width, n_output)

    def forward(self, x):
        return self.output(self.blocks(self.input(x)))


class FlatNetwork:
    """Stateless evaluation; gradients flow through weights AND input tensors."""
    def __init__(self, net):
        self.net = net
        self.spec = [(name, p.shape, p.numel()) for name, p in net.named_parameters()]
        self.n_weights = sum(n for _, _, n in self.spec)

    def initial_weights(self):
        return torch.cat([p.detach().reshape(-1) for p in self.net.parameters()])

    def __call__(self, w, x):
        params = {}
        start = 0
        for name, shape, n in self.spec:
            params[name] = w[start:start+n].view(shape)
            start += n
        return functional_call(self.net, params, (x,), strict=True)


@dataclass
class Normalizer:
    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def fit(cls, x):
        mean = x.mean(0)
        scale = x.std(0, unbiased=False)
        # Constant coordinates are not divided by tiny floating-point values.
        tolerance = 100 * torch.finfo(x.dtype).eps * torch.maximum(
            x.abs().amax(0), torch.ones_like(scale))
        return cls(mean, torch.where(scale > tolerance, scale, torch.ones_like(scale)))

    def encode(self, x):
        return (x-self.mean)/self.scale

    def decode(self, x):
        return self.mean + self.scale*x


class PosteriorObjective:
    """Sum Gaussian negative log likelihood plus isotropic Gaussian prior."""
    def __init__(self, model, x, y, noise_std: float, prior_precision: float):
        self.model, self.x, self.y = model, x, y
        self.noise_std, self.gamma = noise_std, prior_precision

    def likelihood(self, w):
        residual = self.model(w, self.x) - self.y
        return residual.square().sum()/(2*self.noise_std**2)

    def value(self, w):
        return self.likelihood(w) + 0.5*self.gamma*w.square().sum()

    def linearize(self, w):
        """Return objective, posterior gradient and exact likelihood HVP closure."""
        z = w.detach().requires_grad_(True)
        loss = self.likelihood(z)
        gl = torch.autograd.grad(loss, z, create_graph=True)[0]
        value = (loss + 0.5*self.gamma*z.square().sum()).detach()
        gradient = (gl + self.gamma*z).detach()

        def hvp(v):
            return torch.autograd.grad(gl, z, grad_outputs=v, retain_graph=True)[0].detach()

        return value, gradient, hvp


def randomized_eigh(hvp, reference, rank, oversample, power, generator):
    """Randomized symmetric eigensolver targeting largest absolute eigenvalues.
    """
    n = reference.numel()
    k = min(n, rank + oversample)
    omega = torch.randn((n, k), dtype=reference.dtype, device=reference.device,
                        generator=generator)

    def apply(X):
        return torch.stack([hvp(v) for v in X.unbind(1)], dim=1)

    Q = torch.linalg.qr(apply(omega), mode='reduced')[0]
    for _ in range(power):
        Q = torch.linalg.qr(apply(Q), mode='reduced')[0]
    HQ = apply(Q)
    T = Q.T @ HQ
    eig, Z = torch.linalg.eigh((T+T.T)*0.5)
    order = torch.argsort(eig.abs(), descending=True)[:min(rank, n)]
    eig, Z = eig[order], Z[:, order]
    V = Q @ Z
    residual = torch.linalg.vector_norm(HQ @ Z - V*eig, dim=0)
    residual /= eig.abs().max().clamp_min(torch.finfo(eig.dtype).eps)
    return eig, V, residual


def saddle_free_direction(g, eigenvalues, vectors, gamma, damping):
    """Inverse of |approximate posterior Hessian|"""
    base = 1/(gamma+damping)
    inv = 1/((eigenvalues+gamma).abs()+damping)
    return -base*g - vectors @ ((inv-base)*(vectors.T@g))


@dataclass
class LRSFNConfig:
    max_iter: int = 200
    rank: int = 40
    oversample: int = 10
    power: int = 1
    damping: float = 1.0
    min_damping: float = 1e-6
    max_damping: float = 1e12
    grad_rtol: float = 1e-5
    grad_atol: float = 1e-6
    armijo: float = 1e-4
    max_backtracks: int = 20
    damping_retries: int = 6


class LRSFN:
    def __init__(self, config, generator):
        self.cfg, self.generator = config, generator

    def minimize(self, objective, initial):
        c, w = self.cfg, initial.detach().clone()
        damping, g0, history = c.damping, None, []
        reason = 'maximum_iterations'
        for step in range(c.max_iter):
            value, grad, hvp = objective.linearize(w)
            f, gn = float(value), float(grad.norm())
            if not math.isfinite(f) or not math.isfinite(gn):
                raise FloatingPointError('Nonfinite posterior objective or gradient.')
            if g0 is None:
                g0 = gn
            if gn <= max(c.grad_atol, c.grad_rtol*g0):
                reason = 'gradient_tolerance'
                del hvp
                break
            eig, V, residual = randomized_eigh(hvp, w, c.rank, c.oversample,
                                               c.power, self.generator)
            objective.last_basis = V.detach()
            del hvp
            accepted = False
            alpha = 0.
            for _ in range(c.damping_retries):
                direction = saddle_free_direction(grad, eig, V, objective.gamma, damping)
                slope = float(grad @ direction)
                if math.isfinite(slope) and slope < 0:
                    alpha = 1.
                    with torch.no_grad():
                        for bt in range(c.max_backtracks):
                            candidate = w + alpha*direction
                            trial = float(objective.value(candidate))
                            if math.isfinite(trial) and trial <= f + c.armijo*alpha*slope:
                                w = candidate.detach()
                                accepted = True
                                break
                            alpha *= 0.5
                if accepted:
                    break
                damping = min(c.max_damping, 10*damping)
            history.append(dict(iteration=step, objective=f, gradient_norm=gn,
                                accepted=accepted, step_size=alpha if accepted else 0.,
                                damping=damping, min_ritz=float(eig.min()),
                                max_ritz=float(eig.max()),
                                max_ritz_residual=float(residual.max()),
                                next_objective=trial if accepted else f))
            LOG.info('LRSFN %04d | J %.6e | |g| %.3e | step %.3g | damping %.3g | accepted %s',
                     step, f, gn, alpha if accepted else 0., damping, accepted)
            if not accepted:
                reason = 'line_search_failed'
                break
            # Reduce damping after successful steps, increase it after heavy backtracking.
            if alpha >= 0.5:
                damping = max(c.min_damping, damping*0.5)
            elif alpha < 0.0625:
                damping = min(c.max_damping, damping*2)
        value, grad, hvp = objective.linearize(w)
        del hvp
        final_norm = float(grad.norm())
        if not math.isfinite(float(value)) or not math.isfinite(final_norm):
            raise FloatingPointError('Nonfinite final objective or gradient.')
        if final_norm <= max(c.grad_atol, c.grad_rtol*max(g0 or 0., 0.)):
            reason = 'gradient_tolerance'
        summary = dict(reason=reason, converged=reason == 'gradient_tolerance',
                       final_objective=float(value), final_gradient_norm=final_norm,
                       initial_gradient_norm=g0, iterations=len(history))
        return w, history, summary


@dataclass
class LaplacePosterior:
    mean: torch.Tensor
    vectors: torch.Tensor
    likelihood_eigenvalues: torch.Tensor
    precision_eigenvalues: torch.Tensor
    prior_precision: float

    def sample(self, generator=None):
        """Square-root action of covariance, without a dense weight covariance."""
        z = torch.randn(self.mean.shape, device=self.mean.device, dtype=self.mean.dtype,
                        generator=generator)
        base = 1/math.sqrt(self.prior_precision)
        correction = self.precision_eigenvalues.rsqrt() - base
        return self.mean + base*z + self.vectors @ (correction*(self.vectors.T@z))

    def covariance_action(self, v):
        base = 1/self.prior_precision
        return base*v + self.vectors @ ((self.precision_eigenvalues.reciprocal()-base)
                                        *(self.vectors.T@v))

    @classmethod
    def fit(cls, objective, w, rank, oversample, power, generator,
            floor_ratio=1e-2, policy='floor'):
        _, _, hvp = objective.linearize(w)
        V = getattr(objective,'last_basis',None)
        if V is None or V.shape[1] != rank:
            eig,V,residual=randomized_eigh(hvp,w,rank,oversample,power,generator)
        else:
            HV=torch.stack([hvp(v) for v in V.unbind(1)],dim=1)
            T=V.T@HV; eig,Z=torch.linalg.eigh((T+T.T)/2)
            V=V@Z; residual=(HV@Z-V*eig).norm(dim=0)/eig.abs().max().clamp_min(torch.finfo(w.dtype).eps)
        del hvp
        precision = eig + objective.gamma
        floor = floor_ratio*objective.gamma
        affected = int((precision < floor).sum())
        if affected and policy == 'error':
            raise RuntimeError('Posterior curvature below precision floor; improve MAP or sketch.')
        if affected:
            LOG.warning('Regularizing %d posterior precision Ritz values below %.3g.', affected, floor)
        stats = dict(rank=len(eig), precision_floor=floor, regularized_modes=affected,
                     nonpositive_modes=int((precision <= 0).sum()),
                     min_raw_precision=float(precision.min()),
                     max_relative_ritz_residual=float(residual.max()))
        return cls(w.detach(), V, eig, precision.clamp_min(floor), objective.gamma), stats


class BayesianNeuralOperator:
    """Reusable differentiable inference interface for later PDE correction/design."""
    def __init__(self, network, posterior, xnorm, ynorm, slices, data_path):
        self.network, self.posterior = network, posterior
        self.xnorm, self.ynorm, self.slices = xnorm, ynorm, slices
        self.data_path = Path(data_path)
        self._basis = {}

    @property
    def device(self):
        return self.posterior.mean.device

    @property
    def dtype(self):
        return self.posterior.mean.dtype

    def basis(self, key):
        if key not in self._basis:
            with np.load(self.data_path, allow_pickle=False) as data:
                self._basis[key] = torch.as_tensor(data[key], dtype=self.dtype, device=self.device)
        return self._basis[key]

    def encode(self, m):
        return (m-self.basis('input_mean')) @ self.basis('input_encoder').T

    def predict_latent(self, xi, weights=None):
        w = self.posterior.mean if weights is None else weights
        return self.ynorm.decode(self.network(w, self.xnorm.encode(xi)))

    def decode(self, xi):
        return {name: self.basis(name+'_mean') + xi[..., a:b] @ self.basis(name+'_decoder').T
                for name, (a, b) in self.slices.items()}

    def predict_fields(self, m, weights=None):
        return self.decode(self.predict_latent(self.encode(m), weights))

    @classmethod
    def load(cls, checkpoint, data_path, device='cpu'):
        obj = torch.load(checkpoint, map_location=device, weights_only=True)
        w = obj['w_map']
        net = LatentResNet(**obj['architecture']).to(device=device, dtype=w.dtype)
        net.eval()
        flat = FlatNetwork(net)
        if flat.n_weights != w.numel():
            raise ValueError('Checkpoint architecture/weight size mismatch.')
        if obj['parameter_names'] != [name for name, _, _ in flat.spec]:
            raise ValueError('Checkpoint parameter ordering mismatch.')
        # Check the exact reduction artifact, not just matching dimensions.
        import hashlib
        with open(data_path, 'rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else None
        if digest is None:
            h = hashlib.sha256()
            with open(data_path, 'rb') as f:
                for chunk in iter(lambda: f.read(2**20), b''):
                    h.update(chunk)
            digest = h.hexdigest()
        if digest != obj['data_sha256']:
            raise ValueError('Reduction artifact does not match training checkpoint.')
        lap = LaplacePosterior(w, obj['laplace_vectors'], obj['likelihood_eigenvalues'],
                               obj['precision_eigenvalues'], obj['prior_precision'])
        return cls(flat, lap, Normalizer(obj['x_mean'], obj['x_scale']),
                   Normalizer(obj['y_mean'], obj['y_scale']), obj['output_slices'], data_path)
