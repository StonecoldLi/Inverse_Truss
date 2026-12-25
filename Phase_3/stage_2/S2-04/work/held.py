"""S2-04 v1.0.0. Evaluation only. Instantiate after the entire submission is fixed.

All fields use the same synthetic H4 free-force vector and zero noise/drift.
No file access. Each truth state (including double damage) uses direct assembly.
"""
import hashlib
import numpy as np
from numpy.linalg import norm
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu


def _perp(a, v):
    coeff = np.linalg.lstsq(a, v, rcond=None)[0]
    return v - a @ coeff


def _rel(a, v):
    size = norm(v)
    return float(norm(_perp(a, v)) / size) if size > 0 else 0.


def _rms(v):
    return float(norm(v) / np.sqrt(v.size))


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Hold:
    """Truth/prediction keys are tuples of (zero-based member index, loss)."""

    def __init__(self, g, x):
        self.checks = dict(
            g=int(g), valid=False, reason="", nZ="", p="", H4_free_f8le_sha256="",
            C06_N="", WX_N="", H4_N="", cos_C06="", cos_WX="",
            rank_fit="", rank_aug="", force_residual_fraction="",
            Z_healthy_RMS_mm="", pick_healthy_RMS_mm="",
            Z_residual_fraction="", pick_residual_fraction="", fit_base_max_mm="",
            test_index0="", test_d="", test_max_mm="", balance_max=0.,
            factorizations=0, direct_damage_solves=0, rank1_columns=0,
            truth_states=0, scored=0, scoring_failures=0, first_failure="",
        )
        self._truth = {}
        self._columns = {}
        try:
            self._init(int(g), x)
            self.checks["valid"] = True
        except (KeyError, ValueError, RuntimeError, IndexError, FloatingPointError,
                np.linalg.LinAlgError) as exc:
            self.checks["reason"] = f"{type(exc).__name__} {exc}"

    def _init(self, g, x):
        _require(25 <= g <= 54, "development graph required")
        c = self.checks
        xyz, ends, free = x["xyz_m"], x["connectivity"], x["free"]
        m = len(ends)
        _require(np.all(np.diff(free) > 0), "free order")
        self.z = free % 3 == 2
        zslots = free[self.z]
        self.at = np.searchsorted(zslots, 3*x["pick"] + 2)
        _require(np.array_equal(zslots[self.at], 3*x["pick"] + 2), "Z station order")
        c.update(nZ=len(zslots), p=len(self.at))
        f = x["force"].reshape(2, -1).T[free]
        sizes = norm(f, axis=0)
        _require(np.all(sizes > 0.), "zero fitting force")
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026122703, g])))
        z = _perp(f[self.z], rng.standard_normal(len(zslots)))
        _require(norm(z) > 0., "empty H4 projection")
        self.h = np.zeros(len(free))
        self.h[self.z] = z * (np.sqrt(sizes[0]*sizes[1]) / norm(z))
        angles = (f.T @ self.h) / (sizes * norm(self.h))
        c.update(
            H4_free_f8le_sha256=hashlib.sha256(self.h.astype("<f8").tobytes()).hexdigest(),
            C06_N=float(sizes[0]), WX_N=float(sizes[1]), H4_N=float(norm(self.h)),
            cos_C06=float(angles[0]), cos_WX=float(angles[1]),
            rank_fit=int(np.linalg.matrix_rank(f)),
            rank_aug=int(np.linalg.matrix_rank(np.column_stack((f, self.h)))),
            force_residual_fraction=_rel(f, self.h),
        )
        _require(c["rank_aug"] == c["rank_fit"] + 1 and np.max(abs(angles)) < 1e-10,
                 "force independence failed")

        length = x["length_m"]
        unit = (xyz[ends[:, 1]] - xyz[ends[:, 0]]) / length[:, None]
        self.b = csr_matrix(
            (np.c_[-unit, unit].ravel(),
             (3*ends[:, :, None] + np.arange(3)).ravel(), np.arange(0, 6*m+1, 6)),
            shape=(m, xyz.size),
        )[:, free]
        self.k = x["E_Pa"]*x["area_m2"] / length
        _require(np.all(self.k > 0.), "axial stiffness")
        K = self._matrix(self.k)
        self.lu = splu(K)
        c["factorizations"] += 1
        forces = np.column_stack((f, self.h))
        u = self.lu.solve(forces)
        self._balance(K, u, forces)
        fit = 1000.*u[self.z, :2]
        self.base = 1000.*u[self.z, 2]
        self.extension = self.b @ u[:, 2]
        c.update(
            Z_healthy_RMS_mm=_rms(self.base),
            pick_healthy_RMS_mm=_rms(self.base[self.at]),
            Z_residual_fraction=_rel(fit, self.base),
            pick_residual_fraction=_rel(fit[self.at], self.base[self.at]),
            fit_base_max_mm=float(np.max(np.abs(fit[self.at] - x["base"]))),
        )
        _require(c["fit_base_max_mm"] < 1e-6, "fitting channel reconstruction")
        _require(min(c["Z_residual_fraction"], c["pick_residual_fraction"]) > 1e-6,
                 "healthy Z response adds insufficient information")

        # Test the upper endpoint on the largest nominal absolute H4 axial force.
        # This index is used only in the numerical check, never in inference.
        i = int(np.argmax(abs(self.k * self.extension)))
        test = ((i, .8),)
        diff = self._prediction(test) - self._direct(test)
        c.update(test_index0=i, test_d=.8, test_max_mm=float(np.max(abs(diff))))
        _require(c["test_max_mm"] < 1e-6, "rank-one/direct disagreement")

    def _matrix(self, k):
        return (self.b.T @ diags(k) @ self.b).tocsc()

    def _balance(self, K, u, f):
        gap = float(np.max(norm(K @ u - f, axis=0) / norm(f, axis=0)))
        _require(np.isfinite(gap) and gap < 1e-8, "equilibrium residual")
        self.checks["balance_max"] = max(self.checks["balance_max"], gap)

    def _direct(self, items):
        if not items:
            return self.base
        k = self.k.copy()
        for i, d in items:
            k[i] *= 1. - d
        K = self._matrix(k)
        u = splu(K).solve(self.h)
        self.checks["factorizations"] += 1
        self.checks["direct_damage_solves"] += 1
        self._balance(K, u, self.h)
        return 1000.*u[self.z]

    def _prediction(self, items):
        if len(items) != 1:
            return self._direct(items)
        i, d = items[0]
        if i not in self._columns:
            b = self.b.getrow(i).toarray().ravel()
            v = self.lu.solve(b)
            rho = float(self.k[i] * (b @ v))
            update = 1000.*self.k[i]*self.extension[i]*v[self.z]
            self._columns[i] = (rho, update)
            self.checks["rank1_columns"] += 1
        rho, update = self._columns[i]
        _require(1. - rho*d > 0., "singular rank-one update")
        return self.base + (d / (1. - rho*d)) * update

    def _key(self, items):
        result = []
        for i, d in items:
            _require(int(i) == i and 0 <= i < len(self.k) and 0. <= d <= .8,
                     "invalid damage entry")
            result.append((int(i), float(d)))
        _require(len(result) <= 2 and len({i for i, d in result}) == len(result),
                 "invalid damage indices")
        return tuple(sorted(result))

    def errors(self, truth, pred):
        """Return (all free Z RMS, selected Z RMS) in mm. Blank means unscored."""
        c = self.checks
        if not c["valid"]:
            return "", ""
        try:
            truth, pred = self._key(truth), self._key(pred)
            if truth not in self._truth:
                self._truth[truth] = self._direct(truth)
                c["truth_states"] += 1
            gap = self._prediction(pred) - self._truth[truth]
            _require(np.all(np.isfinite(gap)), "nonfinite field error")
            c["scored"] += 1
            return _rms(gap), _rms(gap[self.at])
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            c["scoring_failures"] += 1
            if not c["first_failure"]:
                c["first_failure"] = f"{type(exc).__name__} {exc}"
            return "", ""
