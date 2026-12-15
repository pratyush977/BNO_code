"""Mechanical safety quantity of interest.

Defines the von Mises stress-power integral and the first- and second-order
chain rules for the stress-norm constraint.
"""

def stress_power_form(model, u, phi_f, exponent=6):
    import dolfin as df
    _, _, _, pressure, us, uf = df.split(u)
    phis, _, phif = model.fractions(phi_f)
    c = model.cfg
    T = (model.stress(us, c['E_s']*(phis if c.get('phase_weighted_stress',False) else 1.), c['nu_s'])
         + model.stress(uf, c['E_f']*(phif if c.get('phase_weighted_stress',False) else 1.), c['nu_f'])
         - pressure*df.Identity(3))
    dev = T - df.tr(T)*df.Identity(3)/3.
    vm2 = 1.5*df.inner(dev/1e6,dev/1e6)
    return vm2**(exponent//2) / df.assemble(df.Constant(1.)*model.dx) * model.dx


def stress_chain(integral, exponent, threshold, eps=1e-30):
    """Return g(I), g'(I), g''(I); I is the volume-averaged MPa^p integral."""
    if integral < -1e-14:
        raise ValueError('Negative stress-power integral.')
    a = max(0.,integral)+eps
    b = 1./exponent
    return a**b-threshold, b*a**(b-1), b*(b-1)*a**(b-2)
