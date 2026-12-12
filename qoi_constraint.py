"""Mechanical safety quantity of interest.

Defines the von Mises stress-power integral and the first- and second-order
chain rules for the stress-norm constraint.
"""

def stress_power_form(model, u, phi_f, exponent=2):
    import dolfin as df
    _, _, _, pressure, us, uf = df.split(u)
    phis, _, phif = model.fractions(phi_f)
    c = model.cfg
    T = (model.stress(us, phis*c['E_s'], c['nu_s'])
         + model.stress(uf, phif*c['E_f'], c['nu_f'])
         - pressure*df.Identity(3))
    dev = T - df.tr(T)*df.Identity(3)/3.
    vm2 = 1.5*df.inner(dev,dev)
    return vm2**(exponent//2) * model.dx


def stress_chain(integral, exponent, threshold, eps=1e-12):
    """Return g(I), g'(I), g''(I), for g=(I+eps)^(1/p)-Tcr."""
    if integral < -1e-14:
        raise ValueError('Negative stress-power integral.')
    a = max(0.,integral)+eps
    b = 1./exponent
    return a**b-threshold, b*a**(b-1), b*(b-1)*a**(b-2)
