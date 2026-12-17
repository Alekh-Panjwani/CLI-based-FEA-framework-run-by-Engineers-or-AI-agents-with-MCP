"""
Reference solution for a cantilever with a plastic section under a transverse
DEAD tip load at large deflection (validation case
"cantilever_plastic_large_deflection", plastic-cantilever-gate-and-tolerances
loop, PREREG_1).

Written from first principles, numpy and math only. Nothing here reads a
finite-element result and nothing here knows about the pipeline's run layout:
it takes numbers (a section law, a force, a length) and returns numbers. The
validator that compares the FE with it is postprocessing/plastic_ld_validation.py.

PROVISIONAL (one geometry, one material family: a rectangular section, a
LINEAR hardening table). Every number it produces is a reference for the
stated model, not a measurement of anything.

MODEL
-----
Plane sections, symmetric rectangular section b x h, monotone loading (for a
symmetric section and a monotone path, isotropic and kinematic hardening give
the same moment-curvature relation: INFERRED from plasticity theory).
Fibre law on TOTAL strain (small-strain reading of the material table, which
lists true stress against PLASTIC strain with the uniform slope H):

    sigma = E eps                      |eps| <= ey = sy/E
    sigma = sy + Et (|eps| - ey)       beyond,   Et = E H / (E + H)

Et is the tangent on the total-strain axis. Reading the table slope H as Et
would be a 20 percent hardening error for E = 21000, H = 5250.

Section moment against curvature (d = h/2, kappa_y = ey/d, r = kappa_y/kappa):

    M = E I kappa                                   kappa <= kappa_y
    M = 2 b d^3 [ Et kappa/3 + (E - Et) kappa_y (1/2 - r^2/6) ]    beyond

Dead load P (constant direction), inextensible axis, phi = tangent angle in
the load direction, M(s) = P (x_tip - x(s)) exactly. With the MOMENT M as the
independent variable:

    ds/dM = -1/(P cos phi),   d phi/dM = -kappa(M)/(P cos phi),
    dy/dM = -tan(phi)/P,      x_tip - x = M/P.

Substituting M = Ma - (Ma - Mb) tau^2 (tau 0 to 1) removes the singular
behaviour at a moment plateau. ONE unknown (the moment at the start
station) is fixed by the arclength condition; the solver is a bracketed
secant/bisection hybrid. A refusal inside the integration (outermost-fibre
plastic strain past the last table row, or a moment at the plateau of a
perfectly plastic section) counts as "moment too large" for the bracket and is
never turned into a number.

Shear is an additive Timoshenko term, dy_shear = integral P cos^2(phi)/(kGA) ds,
k = 5/6, G = E/(2(1+nu)).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from core.logging_setup import PipelineError

SHEAR_COEFF_RECTANGLE = 5.0 / 6.0
"""Timoshenko shear coefficient of a rectangular section (as validation.py)."""

N_STEPS_GATE = 800
"""RK4 steps over tau for every number that is compared with the FE (PREREG 1.3)."""

N_STEPS_SENSITIVITY = 200
"""RK4 steps for reference-only sizes (discrimination ceilings, breaks, variants).
Convergence from 200 to 800 steps is tested in the unit tests."""

ARCLENGTH_RESIDUAL_LIMIT = 1.0e-8
"""Relative residual of the arclength condition above which the shooting is refused."""


class ReferenceRefused(PipelineError):
    """The reference cannot give a trustworthy number here (outside the table, past a plateau,
    no convergence). Always a named error, never a number."""


class _TooLarge(Exception):
    """Internal: a trial moment was too large (refusal or tangent past vertical)."""


# --------------------------------------------------------------------------- #
# Section law
# --------------------------------------------------------------------------- #

class SectionLaw:
    """Moment against curvature of a rectangular section with a linear-hardening fibre law."""

    def __init__(self, youngs_modulus: float, yield_strength: float, hardening_slope: float,
                 width: float, height: float, plastic_strain_limit: float = math.inf,
                 elastic: bool = False):
        if not (youngs_modulus > 0 and yield_strength > 0 and width > 0 and height > 0):
            raise PipelineError("SectionLaw needs a positive modulus, yield strength, width and height.")
        if hardening_slope < 0:
            raise PipelineError("SectionLaw needs a non-negative hardening slope.")
        self.E = float(youngs_modulus)
        self.sy = float(yield_strength)
        self.H = float(hardening_slope)
        self.b = float(width)
        self.h = float(height)
        self.limit = float(plastic_strain_limit)
        self.elastic = bool(elastic)
        self.d = self.h / 2.0
        self.I = self.b * self.h ** 3 / 12.0
        self.ey = self.sy / self.E
        self.ky = self.ey / self.d
        self.My = self.sy * self.b * self.h ** 2 / 6.0
        self.Mp = 1.5 * self.My
        self.Et = self.E * self.H / (self.E + self.H)
        c0 = self.b * self.d ** 3
        self._c2 = 2.0 * c0
        self._A = 2.0 * c0 * self.Et / 3.0
        self._B = c0 * (self.E - self.Et) * self.ky
        self._C = c0 * (self.E - self.Et) * self.ky ** 3 / 3.0

    # -- constructors ------------------------------------------------------ #
    @classmethod
    def from_tangent(cls, youngs_modulus: float, yield_strength: float, tangent_modulus: float,
                     width: float, height: float, plastic_strain_limit: float = math.inf):
        """A law given its TANGENT modulus on the total-strain axis (Et < E)."""
        e, et = float(youngs_modulus), float(tangent_modulus)
        if not 0.0 <= et < e:
            raise PipelineError("The tangent modulus must satisfy 0 <= Et < E.")
        slope = e * et / (e - et)
        return cls(e, yield_strength, slope, width, height, plastic_strain_limit)

    @classmethod
    def purely_elastic(cls, youngs_modulus: float, width: float, height: float):
        """kappa = M/(E I) for every moment (elastic limit, for the elastica self-test)."""
        return cls(youngs_modulus, 1.0e9, 0.0, width, height, elastic=True)

    @classmethod
    def from_material(cls, material: dict[str, Any], width: float, height: float):
        """From a loaded pipeline material: E, yield strength and a LINEAR hardening table
        (true stress against plastic strain, first row at the yield strength with plastic
        strain 0, every segment the same slope, to 1e-9 relative). Anything else is refused:
        this reference is exact for a linear table only."""
        try:
            e = float(material["youngs_modulus"])
            sy = float(material["yield_strength"])
            curve = material["plasticity"]["hardening_curve"]
            strains = [float(p["plastic_strain"]) for p in curve]
            stresses = [float(p["true_stress"]) for p in curve]
        except (KeyError, TypeError, ValueError) as exc:
            raise ReferenceRefused(
                f"The material has no usable youngs_modulus / yield_strength / plasticity "
                f"hardening_curve for the large-deflection reference ({exc!r}).") from exc
        if len(strains) < 2 and len(strains) != 1:
            raise ReferenceRefused("The hardening curve is empty.")
        if abs(strains[0]) > 0.0 or abs(stresses[0] - sy) > 1e-9 * max(1.0, abs(sy)):
            raise ReferenceRefused(
                "The hardening curve must start at plastic strain 0 with the yield strength; "
                "the large-deflection reference does not support any other table.")
        if len(strains) == 1:
            return cls(e, sy, 0.0, width, height, math.inf)
        slopes = [(stresses[i + 1] - stresses[i]) / (strains[i + 1] - strains[i])
                  for i in range(len(strains) - 1)]
        if any(not math.isfinite(s) or s < 0 for s in slopes):
            raise ReferenceRefused("The hardening curve is not monotone.")
        if max(slopes) - min(slopes) > 1e-9 * max(slopes):
            raise ReferenceRefused(
                "The hardening table is not linear (its segment slopes differ). The "
                "large-deflection reference is exact for a uniform slope only and refuses any "
                "other table rather than approximate it.")
        return cls(e, sy, float(np.mean(slopes)), width, height, strains[-1])

    def scaled(self, yield_factor: float = 1.0, slope_factor: float = 1.0) -> "SectionLaw":
        """A copy with the yield strength and/or hardening slope scaled (break tests)."""
        return SectionLaw(self.E, self.sy * yield_factor, self.H * slope_factor, self.b, self.h,
                          self.limit, self.elastic)

    # -- the law ----------------------------------------------------------- #
    def moment(self, kappa: float) -> float:
        """M(kappa) for kappa >= 0, closed form."""
        k = abs(float(kappa))
        if self.elastic or k <= self.ky:
            return self.E * self.I * k
        r = self.ky / k
        return self._c2 * (self.Et * k / 3.0 + (self.E - self.Et) * self.ky * (0.5 - r * r / 6.0))

    def slope(self, kappa: float) -> float:
        """dM/dkappa."""
        k = abs(float(kappa))
        if self.elastic or k <= self.ky:
            return self.E * self.I
        r = self.ky / k
        return self._c2 * (self.Et / 3.0 + (self.E - self.Et) * r ** 3 / 3.0)

    def kappa_of_moment(self, moment: float) -> float:
        """Inverse of moment() for moment >= 0: elastic branch directly, plastic branch the
        positive root of A k^3 + (B - M) k^2 - C = 0 by Newton from the left (M(kappa) is concave
        and increasing, so Newton started below the root converges monotonically).

        Raises ReferenceRefused for a moment the table cannot carry: outermost-fibre plastic
        strain past the last table row; for a perfectly plastic law M >= (1 - 1e-6) Mp."""
        m = float(moment)
        if m < 0.0:
            raise ReferenceRefused("kappa_of_moment needs a non-negative moment.")
        if self.elastic or m <= self.My:
            return m / (self.E * self.I)
        if self.Et <= 0.0 and m >= (1.0 - 1.0e-6) * self.Mp:
            raise ReferenceRefused(
                f"Moment {m:.6g} is within 1e-6 of the fully plastic moment Mp = {self.Mp:.6g} "
                f"of a perfectly plastic section: curvature is unbounded here.")
        k = max(self.ky, m / (self.E * self.I))
        for _ in range(80):
            f = self.moment(k) - m
            step = f / self.slope(k)
            k_new = k - step
            if k_new < k:                      # numerical safety: never move left of the start
                k_new = k
            if abs(k_new - k) <= 1.0e-15 * k_new:
                k = k_new
                break
            k = k_new
        else:
            raise ReferenceRefused(f"kappa(M) did not converge for M = {m:.6g}.")
        if self.limit < math.inf:
            eps_p = (self.E * k * self.d - self.sy) / (self.E + self.H)
            if eps_p > self.limit:
                raise ReferenceRefused(
                    f"Moment {m:.6g} needs an outermost-fibre plastic strain of {eps_p:.4g}, "
                    f"past the last row of the hardening table ({self.limit:.4g}); the "
                    f"reference is refused there.")
        return k


class FiniteStrainLaw:
    """SENSITIVITY VARIANT (reported, never gated): the same section with a finite-strain fibre
    reading, stretch 1 + e0 + kappa z, logarithmic strain, true stress, current-area ignored,
    the axial strain e0 chosen so the axial force is zero. kappa(M) from a dense table (linear
    interpolation; an approximation good to about 1e-6 relative in kappa, far below the
    effect it measures, which is about 1e-3 percent of the deflection)."""

    def __init__(self, base: SectionLaw, kappa_max: float = 0.012, n_z: int = 1601):
        self.base = base
        z = np.linspace(-base.d, base.d, n_z)
        w = np.full(n_z, z[1] - z[0])
        w[0] = w[-1] = 0.5 * w[0]
        low = np.linspace(0.0, base.ky, 200, endpoint=False)
        high = base.ky * np.geomspace(1.0, kappa_max / base.ky, 900)
        ks = np.concatenate([low, high])
        moments = np.empty(ks.size)
        ey, e_mod, sy, et = base.ey, base.E, base.sy, base.Et

        def sigma(eps):
            a = np.abs(eps)
            s = np.where(a <= ey, e_mod * a, sy + et * (a - ey))
            return np.sign(eps) * s

        lo = np.full(ks.size, -0.2)
        hi = np.full(ks.size, 0.2)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            lam = 1.0 + mid[:, None] + ks[:, None] * z[None, :]
            axial = (sigma(np.log(np.maximum(lam, 1e-9))) * w[None, :]).sum(axis=1)
            hi = np.where(axial > 0.0, mid, hi)
            lo = np.where(axial > 0.0, lo, mid)
        e0 = 0.5 * (lo + hi)
        lam = 1.0 + e0[:, None] + ks[:, None] * z[None, :]
        moments[:] = base.b * (sigma(np.log(lam)) * z[None, :] * w[None, :]).sum(axis=1)
        if not np.all(np.diff(moments) > 0.0):
            raise ReferenceRefused("The finite-strain section table is not monotone.")
        self._ks = ks
        self._ms = moments
        self.My = base.My
        self.Mp = base.Mp

    def kappa_of_moment(self, moment: float) -> float:
        m = float(moment)
        if m < 0.0:
            raise ReferenceRefused("kappa_of_moment needs a non-negative moment.")
        if m > self._ms[-1]:
            raise ReferenceRefused("Moment past the finite-strain table.")
        return float(np.interp(m, self._ms, self._ks))


_FS_CACHE: dict[tuple, "FiniteStrainLaw"] = {}


def finite_strain_variant(base: SectionLaw) -> FiniteStrainLaw:
    """The finite-strain sensitivity law of `base`, built once per section law (the table build
    costs about a second)."""
    key = (base.E, base.sy, base.H, base.b, base.h)
    if key not in _FS_CACHE:
        _FS_CACHE[key] = FiniteStrainLaw(base)
    return _FS_CACHE[key]


# --------------------------------------------------------------------------- #
# Root finding (monotone increasing function, refusal means "too large")
# --------------------------------------------------------------------------- #

def _solve_monotone(f: Callable[[float], float], lo: float, hi: float, f_lo: float,
                    ftol: float, what: str) -> float:
    """Root of an INCREASING f on [lo, hi] with f(lo) = f_lo < 0 known. A _TooLarge raised by f
    counts as f > 0. Bracketed Illinois (secant) iteration with bisection safeguard."""
    a, fa = lo, f_lo
    b, fb = hi, None
    try:
        fb = f(hi)
    except _TooLarge:
        fb = None
    if fb is not None and fb < 0.0:
        raise ReferenceRefused(f"{what}: the upper bracket still gives a negative residual.")
    side = 0
    for it in range(300):
        if fb is None or it % 5 == 4:
            x = 0.5 * (a + b)
        else:
            x = a - fa * (b - a) / (fb - fa)
            if not (a < x < b):
                x = 0.5 * (a + b)
        try:
            fx = f(x)
        except _TooLarge:
            b, fb, side = x, None, 0
            continue
        if abs(fx) <= ftol:
            return x
        if fx < 0.0:
            a, fa = x, fx
            if side == -1 and fb is not None:
                fb *= 0.5
            side = -1
        else:
            b, fb = x, fx
            if side == 1:
                fa *= 0.5
            side = 1
        if b - a <= 1.0e-14 * max(1.0, abs(b)):
            return x
    raise ReferenceRefused(f"{what}: the bracketed solver did not converge.")


# --------------------------------------------------------------------------- #
# Dead-load large-deflection integration (M-parametrised)
# --------------------------------------------------------------------------- #

def shear_stiffness(youngs_modulus: float, poissons_ratio: float, width: float, height: float) -> float:
    """k G A of the rectangular section."""
    g = youngs_modulus / (2.0 * (1.0 + poissons_ratio))
    return SHEAR_COEFF_RECTANGLE * g * width * height


def _integrate(force: float, m_a: float, m_b: float, phi_a: float, law, kga: float,
               n: int) -> tuple[float, float, float, float]:
    """RK4 over tau in [0, 1] with M = m_a - (m_a - m_b) tau^2. State (phi, y, s, y_shear).
    Returns the state at m_b. Raises _TooLarge when the law refuses or the tangent goes vertical."""
    span = m_a - m_b
    p = force

    def rhs(tau, phi):
        c = math.cos(phi)
        if c <= 1.0e-6:
            raise _TooLarge()
        m = m_a - span * tau * tau
        if m < 0.0:
            m = 0.0
        try:
            k = law.kappa_of_moment(m)
        except ReferenceRefused:
            raise _TooLarge()
        g = 2.0 * span * tau
        return (g * k / (p * c), g * math.tan(phi) / p, g / (p * c), g * c / kga)

    phi, y, s, ysh = phi_a, 0.0, 0.0, 0.0
    h = 1.0 / n
    for i in range(n):
        t = i * h
        k1 = rhs(t, phi)
        k2 = rhs(t + 0.5 * h, phi + 0.5 * h * k1[0])
        k3 = rhs(t + 0.5 * h, phi + 0.5 * h * k2[0])
        k4 = rhs(t + h, phi + h * k3[0])
        phi += h * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
        y += h * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0
        s += h * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]) / 6.0
        ysh += h * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]) / 6.0
    return phi, y, s, ysh


def large_deflection_from_station(force: float, remaining_length: float, start_angle: float,
                                  law, shear_kga: float, n_steps: int = N_STEPS_GATE) -> dict[str, float]:
    """The beam beyond a station: dead force `force` (magnitude), arclength `remaining_length`
    from the station to the tip, tangent angle `start_angle` at the station (rad, in the load
    direction). Returns dict:

        dy          tip displacement beyond the station, load direction, bending + shear (mm)
        dy_bending, dy_shear
        phi_tip     tip tangent angle (rad); sin_tip = sin(phi_tip)
        d_sin       sin(phi_tip) - sin(start_angle)
        d_theta     phi_tip - start_angle (PREREG_2: the rotation observable of C3.e_Rs)
        moment_start  moment at the station (N mm); x_advance = moment_start/force (mm)
    """
    p = float(force)
    lrem = float(remaining_length)
    if not (p > 0.0 and lrem > 0.0 and shear_kga > 0.0):
        raise PipelineError("large_deflection_from_station needs a positive force, length and shear stiffness.")
    phi1 = float(start_angle)

    def residual(m1: float) -> float:
        return _integrate(p, m1, 0.0, phi1, law, shear_kga, n_steps)[2] - lrem

    m1 = _solve_monotone(residual, 0.0, p * lrem, -lrem, ARCLENGTH_RESIDUAL_LIMIT * lrem * 1e-3,
                         "large-deflection shooting")
    try:
        phi_t, y, s, ysh = _integrate(p, m1, 0.0, phi1, law, shear_kga, n_steps)
    except _TooLarge:
        raise ReferenceRefused("Large-deflection shooting: the converged moment is refused.")
    if abs(s - lrem) > ARCLENGTH_RESIDUAL_LIMIT * lrem:
        raise ReferenceRefused(
            f"Large-deflection shooting did not meet the arclength condition (residual "
            f"{abs(s - lrem):.3g} mm).")
    return {"dy": y + ysh, "dy_bending": y, "dy_shear": ysh, "phi_tip": phi_t,
            "sin_tip": math.sin(phi_t), "d_sin": math.sin(phi_t) - math.sin(phi1),
            "d_theta": phi_t - phi1,
            "moment_start": m1, "x_advance": m1 / p}


def large_deflection_from_clamp(force: float, length: float, station: float, law,
                                shear_kga: float, n_steps: int = N_STEPS_GATE) -> dict[str, float]:
    """The whole cantilever from the clamp (angle 0 at s = 0), with the pose at the arclength
    `station` (the FE gating station, reference coordinate X = station). Returns the tip pose
    (x_tip = M0/P, y_tip incl. shear, phi_tip), the clamp moment M0 and the station pose
    (phi_station, y_station incl. shear, moment_station)."""
    tip = large_deflection_from_station(force, length, 0.0, law, shear_kga, n_steps)
    m0 = tip["moment_start"]
    p = float(force)
    out = {"M0": m0, "x_tip": m0 / p, "y_tip": tip["dy"], "phi_tip": tip["phi_tip"],
           "sin_tip": tip["sin_tip"]}
    if station <= 0.0:
        out.update(phi_station=0.0, y_station=0.0, moment_station=m0)
        return out

    def residual(m: float) -> float:
        # m = moment drop from the clamp; arclength covered minus the station
        return _integrate(p, m0, m0 - m, 0.0, law, shear_kga, n_steps)[2] - station

    drop = _solve_monotone(residual, 0.0, p * station, -station, ARCLENGTH_RESIDUAL_LIMIT * station * 1e-3,
                           "station search from the clamp")
    phi_s, y_s, _, ysh_s = _integrate(p, m0, m0 - drop, 0.0, law, shear_kga, n_steps)
    out.update(phi_station=phi_s, y_station=y_s + ysh_s, moment_station=m0 - drop)
    return out


# --------------------------------------------------------------------------- #
# Geometrically linear twin (small angles, M = P (L - X)), exact in M space
# --------------------------------------------------------------------------- #

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


def _gauss_panels(fun: Callable[[float], float], a: float, b: float, panels: int) -> float:
    if b <= a:
        return 0.0
    edges = np.linspace(a, b, panels + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid, half = 0.5 * (hi + lo), 0.5 * (hi - lo)
        total += half * sum(w * fun(mid + half * x) for x, w in zip(_GL_X, _GL_W))
    return total


def _kappa_integral(law, m_hi: float, weight: Callable[[float], float], m_lo: float = 0.0) -> float:
    """Integral of kappa(M) weight(M) dM over [m_lo, m_hi], cut at the elastic limit."""
    my = law.My
    cuts = [m_lo]
    if m_lo < my < m_hi:
        cuts.append(my)
    cuts.append(m_hi)
    total = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        elastic_piece = b <= my
        total += _gauss_panels(lambda m: law.kappa_of_moment(m) * weight(m), a, b,
                               4 if elastic_piece else 10)
    return total


def linear_twin_from_station(force: float, remaining_length: float, start_angle: float,
                             law, shear_kga: float) -> dict[str, float]:
    """The geometrically linear (small-angle, undeformed lever arm) beam beyond a station: the
    same section law, M = P (L - X). `start_angle` is THETA1 of the twin (rad): the eta
    coefficient of u_x of the twin's station fit, taken as it is. It is NOT asin of that
    coefficient (a geometrically linear field carries theta, not sin theta in that
    coefficient; PREREG_2 section 2).

    Returns dy (bending + shear), phi_tip = start_angle + d_theta, sin_tip, moment_start and

        d_theta   d_phi = (1/P) integral kappa dM = phi_tip - start_angle (the section
                  rotation increment; independent of the start angle). THE rotation
                  observable of the twin that the validator compares with an FE twin.
        d_sin     sin(phi_tip) - sin(start_angle): REFERENCE-ONLY (effect sizes of the
                  ceilings); NOT comparable with an FE twin, whose rotation is theta.

    STATUS: round-1 calibration ended INCONCLUSIVE (stop rule S8): the linear-twin d(sin) observable was wrong (sin versus theta); round 2 fixed the observable (theta); verification passed V1, V2, V3 on out-of-sample cells; tolerances are PROVISIONAL; the case is still without a menu path (INCOMPLETE, PENDING: menu path)
    CURRENT (2026-12-17): the 'PENDING: menu path' above is dated; the case now has a menu path (guided setup, known-answer entry, tagging/setup_run.py). It stays tet-only with PROVISIONAL tolerances.
    PROVISIONAL. Do not change tolerances by hand."""
    p, lrem, phi1 = float(force), float(remaining_length), float(start_angle)
    m1 = p * lrem
    d_phi = _kappa_integral(law, m1, lambda m: 1.0) / p
    bend = phi1 * lrem + _kappa_integral(law, m1, lambda m: m) / (p * p)
    shear = p * lrem / shear_kga
    phi_tip = phi1 + d_phi
    return {"dy": bend + shear, "dy_bending": bend, "dy_shear": shear, "phi_tip": phi_tip,
            "sin_tip": math.sin(phi_tip), "d_theta": d_phi,
            "d_sin": math.sin(phi_tip) - math.sin(phi1),      # reference-only, see the docstring
            "moment_start": m1}


def linear_twin_station_angle(force: float, length: float, station: float, law) -> float:
    """phi at X = station of the linear twin from the clamp: (1/P) integral of kappa over
    M from P (L - station) to P L."""
    p = float(force)
    return _kappa_integral(law, p * length, lambda m: 1.0, m_lo=p * (length - station)) / p


def elastic_beyond_station(force: float, remaining_length: float, youngs_modulus: float,
                           poissons_ratio: float, width: float, height: float) -> float:
    """C4 closed form: P Lrem^3/(3 E I) + P Lrem/(k G A)."""
    second = width * height ** 3 / 12.0
    return (force * remaining_length ** 3 / (3.0 * youngs_modulus * second)
            + force * remaining_length / shear_kga_of(youngs_modulus, poissons_ratio, width, height))


def shear_kga_of(youngs_modulus: float, poissons_ratio: float, width: float, height: float) -> float:
    return shear_stiffness(youngs_modulus, poissons_ratio, width, height)


# --------------------------------------------------------------------------- #
# Break test B7 (reference-side): wrong lever arm M = P (L - s) with nl kinematics
# --------------------------------------------------------------------------- #

def wrong_lever_arm(force: float, length: float, station: float, start_angle: float, law,
                    shear_kga: float, n_steps: int = N_STEPS_SENSITIVITY) -> dict[str, float]:
    """Large-deflection kinematics (x' = cos, y' = sin) with the UNDEFORMED lever arm
    M = P (L - s), integrated forward in s from the station with the given start angle (the
    gated reference is started from the FE pose, so a reference-side break keeps that start).
    Used only as a break test: returns the beyond-station dy (bending + shear) and d_sin."""
    p = float(force)

    def rhs(s, phi):
        k = law.kappa_of_moment(max(p * (length - s), 0.0))
        c = math.cos(phi)
        return (k, math.sin(phi), c * c * p / shear_kga)

    h = (length - station) / n_steps
    phi, y, ysh = float(start_angle), 0.0, 0.0
    for i in range(n_steps):
        s = station + i * h
        k1 = rhs(s, phi)
        k2 = rhs(s + 0.5 * h, phi + 0.5 * h * k1[0])
        k3 = rhs(s + 0.5 * h, phi + 0.5 * h * k2[0])
        k4 = rhs(s + h, phi + h * k3[0])
        phi += h * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0
        y += h * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0
        ysh += h * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6.0
    return {"dy": y + ysh, "d_sin": math.sin(phi) - math.sin(start_angle), "phi_tip": phi}


# --------------------------------------------------------------------------- #
# Discrimination ceilings (PREREG 4.3): computed at run time from the reference
# --------------------------------------------------------------------------- #

def _variant_laws(law: SectionLaw) -> dict[str, SectionLaw]:
    """The reference-side break laws B2 to B6 (PREREG section 6)."""
    return {
        "B2": law.scaled(yield_factor=1.2, slope_factor=1.2),   # every table stress and yield x 1.2
        "B3": SectionLaw.from_tangent(law.E, law.sy, law.H, law.b, law.h, law.limit),  # Et = H
        "B4": law.scaled(yield_factor=1.2),
        "B5": law.scaled(slope_factor=1.2),
        "B6": law.scaled(yield_factor=0.8),
    }


def beyond_station_clamp_start(force: float, length: float, station: float, law,
                               shear_kga: float, n_steps: int) -> dict[str, float]:
    """Beyond-station dy and d_sin of the large-deflection reference started from its own
    clamp-start pose at the station (reference-only quantities of PREREG 1.6)."""
    pose = large_deflection_from_clamp(force, length, station, law, shear_kga, n_steps)
    beyond = large_deflection_from_station(force, length - station, pose["phi_station"], law,
                                           shear_kga, n_steps)
    beyond["phi_station"] = pose["phi_station"]
    return beyond


def discrimination_sizes(force: float, length: float, station: float, law: SectionLaw,
                         shear_kga: float, n_steps: int = N_STEPS_SENSITIVITY) -> dict[str, Any]:
    """Reference-only effect and break sizes at this load, as signed fractions of the nominal
    beyond-station quantity (dy and d_sin):

        LD_same   nominal large-deflection reference vs the linear twin started from the SAME phi1
        LD_own    ... linear twin started from its own clamp-start phi1  (B1)
        B2..B6    law variants; B7 wrong lever arm: reference-side breaks, started from the
                  nominal station angle (the gate starts its reference from the FE pose)

    Returns {"nominal": {...}, "sizes": {name: {"dy": f, "d_sin": f}}}."""
    base = beyond_station_clamp_start(force, length, station, law, shear_kga, n_steps)
    lrem = length - station
    sizes: dict[str, dict[str, float]] = {}
    lin_same = linear_twin_from_station(force, lrem, base["phi_station"], law, shear_kga)
    sizes["LD_same"] = {"dy": base["dy"] / lin_same["dy"] - 1.0, "d_sin": base["d_sin"] / lin_same["d_sin"] - 1.0}
    phi_lin = linear_twin_station_angle(force, length, station, law)
    lin_own = linear_twin_from_station(force, lrem, phi_lin, law, shear_kga)
    sizes["LD_own"] = {"dy": base["dy"] / lin_own["dy"] - 1.0, "d_sin": base["d_sin"] / lin_own["d_sin"] - 1.0}
    for name, variant in _variant_laws(law).items():
        # the gated reference is started from the FE pose, so a reference-side break keeps the
        # nominal station angle (PREREG section 6: B2 to B7 are applied to the reference function)
        v = large_deflection_from_station(force, lrem, base["phi_station"], variant, shear_kga, n_steps)
        sizes[name] = {"dy": v["dy"] / base["dy"] - 1.0, "d_sin": v["d_sin"] / base["d_sin"] - 1.0}
    wl = wrong_lever_arm(force, length, station, base["phi_station"], law, shear_kga, n_steps)
    sizes["B7"] = {"dy": wl["dy"] / base["dy"] - 1.0, "d_sin": wl["d_sin"] / base["d_sin"] - 1.0}
    return {"nominal": {"dy": base["dy"], "d_sin": base["d_sin"], "phi_station": base["phi_station"]},
            "sizes": sizes}


def discrimination_ceilings(sizes: dict[str, Any], divisor: float = 3.0) -> dict[str, float]:
    """tol_q <= min(effect, smallest break)/3 for each gated quantity (PREREG 4.3): the minimum of
    |size| over LD_same, LD_own, B2..B7, separately for dy and d_sin. The R ceiling (percentage
    points) equals the dy ceiling (the PREREG table)."""
    s = sizes["sizes"]
    ceil_dy = min(abs(v["dy"]) for v in s.values()) / divisor
    ceil_ds = min(abs(v["d_sin"]) for v in s.values()) / divisor
    return {"dy": ceil_dy, "d_sin": ceil_ds, "R": ceil_dy,
            "limiting_dy": min(s, key=lambda k: abs(s[k]["dy"])),
            "limiting_d_sin": min(s, key=lambda k: abs(s[k]["d_sin"]))}


def tolerance_c1(force: float, length: float, law, shear_kga: float, fraction: float,
                 n_steps: int = N_STEPS_GATE) -> tuple[float, float]:
    """Clause C1 tolerance: fraction x (L - x_tip_ref)/x_tip_ref with the reference x_tip of the
    from-clamp solution at this load. Returns (tolerance, x_tip_ref)."""
    tip = large_deflection_from_station(force, length, 0.0, law, shear_kga, n_steps)
    x_tip = tip["x_advance"]
    return fraction * (length - x_tip) / x_tip, x_tip
