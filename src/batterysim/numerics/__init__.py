"""Pure numerical computing package (no battery/EV/UI knowledge).

Everything here is implemented from scratch on top of NumPy. SciPy is used only in tests and
validation scripts to cross-check results.
"""

from batterysim.numerics import errors, fitting, integration, interpolation, ode, roots

__all__ = ["errors", "fitting", "integration", "interpolation", "ode", "roots"]
