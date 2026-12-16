"""Run from 05 with python -B modal/example.py. Only the nominal input is read."""
from validate import nominal, solve_modal
import numpy as np


if __name__ == "__main__":
    x, _ = nominal("dev_C1_S5_01")
    r = solve_modal(x, "2934", "A", .1)
    mask = r.free[[4, 13, 21]]
    y = r.observe(mask)
    jv = r.jvp(.37, mask)
    z = np.random.default_rng(2505).normal(size=len(y))
    jtz = r.vjp(z, mask)
    print("Member", r.member_id, r.mechanism, r.d, "kg", r.total_kg)
    print("Frequencies including witness (Hz)", r.f_Hz)
    print("First block dHz/dd", r.tangent[0].df_Hz)
    print("Global DOFs", mask, "first block [lambda, Hz, phi]", y[:5])
    print("Inner products", jv @ z, .37*jtz)

    # Anchor candidate values, directional derivatives and adjoints to one fixed frame.
    x, _ = nominal("dev_C2_S1_01")
    center = solve_modal(x, "233", "G", 0.)
    candidate = solve_modal(x, "233", "G", .0005).aligned_to(center)
    mask = [263, 272]
    residual = candidate.observe(mask)-center.observe(mask)
    weights = np.zeros_like(residual)
    weights.reshape(8, 4)[3, 2] = 1.  # mode 4, first observed displacement
    print("Aligned mode 4 increment", weights @ residual)
    print("Aligned JVP and VJP", weights @ candidate.jvp(1., mask), candidate.vjp(weights, mask))
