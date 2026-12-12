"""Thermal quantity of interest for risk-averse design.

Integrates the squared through-thickness heat flux.
"""
import dolfin as df


def thermal_form(model, u, phi_f):
    ts, tg, tf, _, _, _ = df.split(u)
    phi = model.fractions(phi_f)
    q = -sum(phi[a]*model.cfg['K'][a]*df.grad(t)
             for a,t in enumerate((ts,tg,tf)))
    return q[2]**2 * model.dx
