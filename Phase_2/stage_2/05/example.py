"""Standalone example. No truth, training labels or scorer required."""
from gate import nominal_model, forward, Mask, layout, observe, jvp, vjp
import numpy as np

def example(method="FE"):
    a = nominal_model("dev_C1_S3_01")
    m = "1035"
    rows = layout(a, "sparse")
    mask = Mask(a, rows, covariance=np.eye(len(rows))*1.e-8, baseline_visible=True)
    h = forward(a, "H", {}, "C06", method)
    p = forward(a, "G", {m: .1}, "C06", method)
    delta = observe(p, mask, baseline=h)
    noisy = observe(p, mask, baseline=h, noise_seed=2505)
    v = {m: 1.}
    col = jvp(p, v, mask)
    grad = vjp(p, delta, mask)  # gradient of 0.5 * sum(delta_i**2) in display units
    left, right = col @ delta, grad[a.members[m]]
    print(method, "rods", a.m, "points", mask.points, "components", len(rows))
    print(rows[0], "increment", delta[0], "noisy", noisy[0])
    print("Jv.z", left, "v.JTz", right, "true residual", p.residual)
    if method=="FE" and (abs(left-right)>1.e-8*max(1.,abs(left),abs(right)) or p.residual>1.e-10):
        raise ArithmeticError("example failed")
    return p, mask, delta, col, grad

if __name__=="__main__":
    import sys
    example(*sys.argv[1:])
