"""06.1B explicit check on one graph and a batch of loads, independent of Gram data."""
import model03 as b
import numpy as np


def audit(W, x, F, Y):
    """Return mean squared relative loss, derivatives [0,1,2,5,6], outputs and relative errors."""
    w0, w1, w2, w5, w6 = W
    G = b.graph(x)
    g = G['g']
    z = b.o.code(G, F)
    raw = z @ w0
    gate = np.tanh(g @ w1)
    hidden = raw * (1. + gate)
    slopes = np.tanh((g @ w5).reshape(4, 16))
    gates = 1. + .5 * slopes
    local = b.features(x, F, gates=gates)[0]
    u = (hidden @ w2) @ G['U'].T + local @ w6

    # Bar-end route: signed extension, axial force, nodal forces minus prescribed load.
    nodes = x['xyz_m']
    i, j = x['connectivity'].T
    edge = nodes[j] - nodes[i]
    length = np.linalg.norm(edge, axis=1)
    np.testing.assert_allclose(length, x['length_m'], rtol=0., atol=1.e-12)
    e = edge / length[:, None]
    k = x['E_Pa'] * x['area_m2'] / x['length_m']
    f, c = x['free'], x['fixed']
    m = len(F)

    def extension(v, dofs):
        full = np.zeros_like(F)
        full[:, dofs] = v
        disp = full.reshape(m, -1, 3)
        return np.sum((disp[:, j] - disp[:, i]) * e, axis=2)

    def scatter(n):
        force = np.zeros((len(nodes), m, 3))
        end = n.T[:, :, None] * e[:, None, :]
        np.add.at(force, i, -end)
        np.add.at(force, j, end)
        return force.transpose(1, 0, 2).reshape(F.shape)

    n = k * extension(u, f)
    r = scatter(n)[:, c] - F[:, c]
    outputs = [u, n, r]
    errors, adj = [], []
    for q, pred, floor in zip('uNR', outputs, (1.e-12, 1.e-6, 1.)):
        target = Y[q]
        assert target.shape == pred.shape
        denom = np.maximum(np.linalg.norm(target, axis=1), floor)
        diff = pred - target
        errors.append(np.linalg.norm(diff, axis=1) / denom)
        adj.append((2. / (3 * m)) * diff / denom[:, None]**2)
    rel = np.column_stack(errors)

    # R = Bc.T N - Fc, N = diag(k) Bf u. Apply both adjoints at the endpoints.
    dn = adj[1] + extension(adj[2], c)
    du = adj[0] + scatter(k * dn)[:, f]
    da = du @ G['U']
    dh = da @ w2.T
    dw2 = hidden.T @ da
    dw0 = z.T @ (dh * (1. + gate))
    dw1 = np.outer(g, (dh * raw).sum(axis=0) * (1. - gate**2))
    dw6 = np.einsum('mi,mik->k', du, local)

    # Each bank is linear in any one gate when the other three are fixed.
    # Replaying a chosen layer at unit gain yields its exact partial derivative.
    dgate = np.empty_like(gates)
    for layer in range(4):
        probe = gates.copy()
        probe[layer, :] = 1.
        jac = b.features(x, F, gates=probe)[0]
        dgate[layer] = np.einsum('mi,mik->k', du, jac) * w6
    dw5 = np.outer(g, (.5 * (1. - slopes**2) * dgate).ravel())
    grads = [dw0, dw1, dw2, dw5, dw6]
    assert all(a.shape == v.shape and np.isfinite(a).all() for a, v in zip(grads, W))
    return float(np.mean(rel**2)), grads, outputs, rel
