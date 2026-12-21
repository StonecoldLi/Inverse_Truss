"""06.2 supplement. Zero updates. Verify the free-force penalty in physical DOFs."""
from balance import *
from explicit_b import audit as explicit_supervision


def relative(a, ref):
    return float(norm(a-ref)/max(norm(ref), 1.e-14))


def grad_error(a, ref):
    return max(relative(v, t) for v, t in zip(a, ref, strict=True))


def constraint_test(tag, seed, x, G, W, F):
    """Exercise the N² floor, zero free force and the sign of the reaction offset."""
    f, c = x['free'], x['fixed']
    test = np.zeros_like(F[:3])
    test[0, c[0]] = -1000.
    test[1, f[0]] = 5.e-13
    test[2] = F[0]
    test[2, c] = 0.
    assert norm(F[0, c]) > 0.
    force = np.vstack((test, F[0]))
    Z = dict(z=b.o.code(G, force), g=np.repeat(G['g'][None], len(force), axis=0))
    T, _ = penalty_stats(x, force)
    assert T['den'][0] == T['den'][1] == FLOOR_N2 == 1.e-24
    assert T['ff2'][0] == 0. and 0. < T['ff2'][1] < FLOOR_N2
    assert T['den'][2] == T['den'][3] > FLOOR_N2
    pred, free = h.predict(x, G, force, W)
    val, grad, raw = penalty(W, Z, T, np.array([0]))
    assert val == 0. and not any(np.any(a) for a in [raw, *grad, pred[0][0], pred[1][0],
                                                    free[0], pred[2][0]+force[0, c]])
    vals, _, raw_all = penalty(W, Z, T, np.arange(len(force)))
    direct = np.sum(free**2, axis=1)
    np.testing.assert_allclose(raw_all, direct, rtol=1.e-9, atol=0.)
    assert relative(vals, np.mean(direct/T['den'])) < 1.e-9
    # C06 without and with Fc must differ only in the recovered constrained reactions.
    assert relative(raw_all[3], raw_all[2]) < 1.e-12
    assert max(relative(a[2], a[3]) for a in (pred[0], pred[1], free)) < 1.e-12
    offset = relative(pred[2][2]-pred[2][3], F[0, c])
    assert offset < 1.e-10
    return dict(tag=tag, seed=seed, dof0=c[0], Fc_N=-1000., R_N=pred[2][0, 0],
                den_N2=T['den'][0], u_norm=norm(pred[0][0]), N_norm=norm(pred[1][0]),
                free_N=norm(free[0]), penalty=val, grad_norm=magnitude(grad),
                tiny_Ff2_N2=T['ff2'][1], tiny_den_N2=T['den'][1],
                tiny_scaled=raw_all[1]/T['den'][1], C06_R_offset_rel=offset,
                C06_delta_raw_N2=raw_all[3]-raw_all[2])


def check(tag, seed):
    W = h.start(seed)
    x, loads, targets = h.fetch(tag)
    keys = ['C06', 'W+X', 'S300', 'W450', 'L_patch_1', 'L_point_2']
    I = np.array([b.keys.index(k) for k in keys])
    F = loads[I]
    Y = {q: targets[q][I] for q in Q}
    Z = b.load(h.cache_path(tag))
    T = b.load(P/'stats'/f'{tag}.npz')
    G = b.graph(x)
    ff = F[:, x['free']]
    ff2 = np.einsum('ij,ij->i', ff, ff)
    den = np.maximum(ff2, 1.e-24)
    np.testing.assert_allclose(T['ff2'][I], ff2, rtol=1.e-13, atol=0.)
    np.testing.assert_allclose(T['den'][I], den, rtol=1.e-13, atol=0.)
    k = x['E_Pa']*x['area_m2']/x['length_m']
    # Assemble the complete nodal operator first, then restrict it to free DOFs.
    _, _, K = b.o.matrix(x, k=k)
    def residual(u):
        return (K @ u.T).T - ff
    physical_fe = norm(residual(Y['u']), axis=1)/np.sqrt(den)
    assert max(physical_fe) < 1.e-10

    # Restore the global and local blocks independently at every RHS.
    V, L = G['U'], b.features(x, F)[0]
    KV = K @ V
    KL = np.stack([K @ part for part in L])
    M = T['M'][I]
    assert M.shape == (len(I), 70, 70)
    cross = KV.T @ KL
    ref_r = np.concatenate((ff @ KV, np.einsum('nf,nfi->ni', ff, KL)), axis=1)
    checks = dict(
        gg_diff=relative(M[:, :54, :54], np.broadcast_to(KV.T @ KV, (len(I), 54, 54))),
        gl_diff=relative(M[:, :54, 54:], cross),
        lg_diff=relative(M[:, 54:, :54], cross.transpose(0, 2, 1)),
        ll_diff=relative(M[:, 54:, 54:], KL.transpose(0, 2, 1) @ KL),
        rhs_diff=relative(T['r'][I], ref_r))
    assert np.all(norm(cross, axis=(1, 2)) > 0.)
    L0, base, output, _ = explicit_supervision(W, x, F, Y)
    saved, saved_grad = h.loss(W, Z, I)
    checks.update(L0_diff=relative(saved, L0), grad_L0_diff=grad_error(saved_grad, base))
    pure, grad, raw = penalty(W, Z, T, I)
    residuals = residual(output[0])
    direct = np.sum(residuals**2, axis=1)
    normalized = float(np.mean(direct/den))
    checks.update(raw_diff=max(relative(a, d) for a, d in zip(raw, direct)),
                  normalized_diff=relative(pure, normalized))

    # Adjoint in physical DOFs. Each of the four local gates is replayed at unit gain.
    du = (K.T @ ((2./len(I))*residuals/den[:, None]).T).T
    g = G['g']
    z = b.o.code(G, F)
    hidden, code, t = b.o.encode(W, z, g)
    dh = (du @ V) @ W[2].T
    layer = np.tanh(g @ W[3]).reshape(4, 16)
    gates = 1. + .5*layer
    local = b.features(x, F, gates=gates)[0]
    dgate = np.empty_like(gates)
    for j in range(4):
        unit = gates.copy()
        unit[j] = 1.
        jac = b.features(x, F, gates=unit)[0]
        dgate[j] = np.einsum('mi,mik->k', du, jac)*W[4]
    truth = [z.T @ (dh*(1.+t)), np.outer(g, np.sum(dh*code, axis=0)*(1.-t*t)),
             hidden.T @ (du @ V), np.outer(g, (.5*dgate*(1.-layer**2)).ravel()),
             np.einsum('mi,mik->k', du, local)]
    checks['grad_diff'] = grad_error(grad, truth)
    # Measure the actual term that would be lost by dropping the two cross blocks.
    ug = (hidden @ W[2]) @ V.T
    ul = local @ W[4]
    cross_value = 2.*np.sum((K @ ug.T).T*(K @ ul.T).T, axis=1)
    assert np.max(abs(cross_value)/den) > 1.e-12
    checks['displacement_diff'] = relative(ug+ul, output[0])
    combined_rows = []
    for lam in GRID:
        dg, info = combined(W, Z, T, I, lam)
        ref = [a + lam*c for a, c in zip(base, truth)]
        reference = (L0, direct.mean(), normalized, L0+lam*normalized,
                     magnitude(base), magnitude(truth), magnitude(ref))
        diff = max(relative(a, r) for a, r in zip(info, reference, strict=True))
        delta = grad_error(dg, ref)
        assert max(diff, delta) < 1.e-9, (tag, lam, diff, delta)
        if lam == 0.:
            assert info[3] == saved and all(np.array_equal(a, r) for a, r in zip(dg, saved_grad))
        combined_rows.append(dict(tag=tag, seed=seed, weight=lam, L0=info[0], raw_N2=info[1],
            scaled=info[2], total=info[3], grad_L0=info[4], grad_pen=info[5], grad_total=info[6],
            info_diff=diff, grad_diff=delta))
    checks['combined_diff'] = max(max(r['info_diff'], r['grad_diff']) for r in combined_rows)
    assert max(checks.values()) < 1.e-9, (tag, checks)

    # Central finite differences from bar-end reactions and nodal imbalance.
    derivatives = []
    for j, wid in enumerate(WIDS):
        n = norm(grad[j])
        assert n > 0.
        vector = grad[j]/n
        def evaluate(sign):
            wp = W.copy()
            wp[j] = W[j] + sign*1.e-6*vector
            _, free = h.predict(x, G, F, wp, L)
            return np.mean(np.sum(free*free, axis=1)/den)
        numeric = (evaluate(1)-evaluate(-1))/2.e-6
        analytic = np.sum(grad[j]*vector)
        error = relative(numeric, analytic)
        assert error < 1.e-5, (tag, wid, error)
        derivatives.append(dict(tag=tag, seed=seed, parameter=f'w{wid}', analytic=analytic,
                                numeric=numeric, relative=error, adjoint_rel=relative(grad[j], truth[j])))
    details = [dict(tag=tag, seed=seed, key=key, Fc_N=norm(F[j, x['fixed']]),
                    Ff_N=norm(ff[j]), den_N2=den[j], raw_N2=raw[j], explicit_N2=direct[j],
                    scaled=raw[j]/den[j], free_ratio=np.sqrt(direct[j]/den[j]),
                    cross_N2=cross_value[j], FE_free=physical_fe[j]) for j, key in enumerate(keys)]
    summary = dict(tag=tag, seed=seed, L0=L0, penalty=pure, grad_L0=magnitude(base),
                   grad_pen=magnitude(grad), **checks)
    return summary, details, derivatives, constraint_test(tag, seed, x, G, W, F), combined_rows


def run():
    assert js(P/'plan.json')['floor_N2'] == FLOOR_N2 == 1.e-24
    assert tuple(GRID) == (0., .001, .01, .1)
    tags = roster()[1]
    assert len(tags) == 25 and tags == b.tr[:25]
    first = {}
    for tag in tags:
        first.setdefault(tuple(tag.split('_')[1:3]), tag)
    assert len(first) == 9
    rows, cases, grads, probes, mixtures = [], [], [], [], []
    for j, tag in enumerate(first.values()):
        r, c, g, p, m = check(tag, seeds[j % 3])
        rows.append(r)
        cases.extend(c)
        grads.extend(g)
        probes.append(p)
        mixtures.extend(m)
    assert (len(rows), len(cases), len(grads), len(probes), len(mixtures)) == (9, 54, 45, 9, 36)
    files = ['balance.py', 'audit_balance.py', 'plan.json', 'cache_pilot.csv']
    for file, data in [('audit.csv', rows), ('explicit.csv', cases), ('gradients.csv', grads),
                       ('constrained.csv', probes), ('combined.csv', mixtures)]:
        table(P/file, data)
        files.append(file)
    gate = dict(passed=True, updates=0, graphs=len(rows), loads=len(cases), derivatives=len(grads),
                fd_max=max(r['relative'] for r in grads), floor_N2=FLOOR_N2,
                constrained=len(probes), combined=len(mixtures),
                exact_zero_weight=True, FE_free_max=max(r['FE_free'] for r in cases),
                checks={k:max(r[k] for r in rows) for k in rows[0] if k.endswith('_diff')},
                sha256={file:sha(P/file) for file in files})
    dump(P/'gate.json', gate)
    print({k:v for k, v in gate.items() if k != 'sha256'})


if __name__ == '__main__':
    run()
