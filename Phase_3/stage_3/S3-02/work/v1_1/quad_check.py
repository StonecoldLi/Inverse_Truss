"""S3-02 1.1 read-only checks. --cross-env relaxes only recomputed numeric cells."""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import math
import sys
from pathlib import Path

V = Path(__file__).resolve().parent
OLD = V.parent
PINS = {
    'quad_check.py': '9fcded2551a3953c7608c87a50d80889f25d0c90f33716de707d9266000e97f8',
    'quadrature.csv': '848e5e69e7d5ad5a0a80ebd8ed8cd683e12eae223a51dbd05af1f50e1f62d4da',
    'integrals.py': '5962922730c24e7569af63afc91a217c7b7d6e992e111b24c80d61372f406662',
}


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def legacy(name, alias):
    spec = importlib.util.spec_from_file_location(alias, OLD/name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def budget(field, values):
    """Scale roundoff by the underlying log value, including derived errors."""
    def log_tol(x):
        return 1e-13 + 16*math.ulp(float(x))

    if field.startswith('err_over_tol_'):
        ref = float(values['ref_'+field[-1]])
        return 2*log_tol(ref)/(1e-8 + 1e-11*abs(ref))
    if field in ('abs_A_ref', 'abs_B_ref', 'abs_C_ref', 'abs_C16_24', 'abs_C24_48'):
        return 2*log_tol(values['ref_'+field[4]])
    if field in ('analytic_centered', 'GL8_centered', 'tail_mass_rel_upper', 'drop1_radius_c'):
        return 2e-11*abs(float(values[field]))
    if field == 'C24_centered':
        return 1e-10*abs(float(values[field]))
    if field == 'reference_quad_est_rel':
        return 1e-12
    return log_tol(values[field])


def compare(raw, rows, portable):
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    same = raw == text.getvalue().encode('utf-8-sig')
    require(same or portable, 'not byte identical to 1.0 quadrature.csv')
    expected = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    require(len(expected) == len(rows) == 22, 'quadrature row count')
    fixed = {'case', 's', 'b', 'rho', 'tail_cut', 'status'}
    changed = 0
    max_log_gap = 0.
    worst = (0., '-')
    for before, after in zip(expected, rows):
        require(list(after) == list(before), 'header or column order')
        for key, ref in before.items():
            where = before['case']+'/'+key
            if key in fixed or ref in ('', 'inf'):
                require(ref == str(after[key]), where)
                continue
            val = float(after[key])
            gap = abs(val-float(ref))
            tol = budget(key, before)
            require(math.isfinite(val) and gap <= tol, f'{where} gap={gap} tol={tol}')
            if gap:
                changed += 1
                worst = max(worst, (gap/tol, where))
                if key.startswith('log_'):
                    max_log_gap = max(max_log_gap, gap)
    print(f'PASS 22 cases byte_match={same} changed_numeric_cells={changed} '
          f'max_log_delta={max_log_gap:.4g} max_gap_over_budget={worst[0]:.4g} {worst[1]}')


def underflow(q, old):
    """Probe the public coefficient interface, independently of any case generator."""
    np = q.np
    probes = [(s, b, .5) for s in (1e-200, 1e-160) for b in (10., -10., 0.)]
    s, b, rho = np.array(probes).T
    require(s[0]**2 == 0. and 0. < s[3]**2 < np.finfo(float).tiny, 'underflow probes')
    refs = [q.reference(*row) for row in probes]
    # Quadratic exponent here is below 1e-320. Check B analytically in c
    # and C by direct integration on d without a peak or Jacobian transform.
    lo, hi = .10/.95, .25/.875
    for (_, t, _), ref in zip(probes, refs):
        h = t*(hi-lo)
        linear_b = t*lo + math.log(math.expm1(h)/h) if t else 0.
        linear_c = math.log(q.quad(lambda d: math.exp(t*d/(1-.5*d)), .10, .25)[0]/.15)
        require(max(abs(ref['ref_B']-linear_b), abs(ref['ref_C']-linear_c)) <= 1e-11,
                'independent linear limit')
    before = [float(old.evidence(m, s[:1], b[:1], rho[:1])[0][0]) for m in 'BC']
    require(all(abs(v-refs[0]['ref_'+m]) > 1.7 for m, v in zip('BC', before)), 'old R1 probe')
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        results = {m:q.evidence(m, s, b, rho) for m in 'ABC'}
        logs, m1, m2 = q.evidence('C', s, b, rho, return_moments=False)
    require(m1 is None and m2 is None and np.array_equal(logs, results['C'][0]), 'C moments switch')
    errors = []
    for method, (values, mean, second) in results.items():
        errors.extend(abs(v-r['ref_'+method]) for v, r in zip(values, refs))
        if method == 'C':
            errors.extend(abs(v-r['ref_mean']) for v, r in zip(mean, refs))
            errors.extend(abs(v-r['ref_raw2']) for v, r in zip(second, refs))
    require(len(errors) == 30 and all(err <= 1e-11 for err in errors), 'R1 evidence or moments')
    print(f'PASS R1 6 probes max_abs={max(errors):.4g} old_BC={before} '
          f'new_BC={[float(results[m][0][0]) for m in "BC"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cross-env', action='store_true')
    args = parser.parse_args()
    for name, pin in PINS.items():
        require(hashlib.sha256((OLD/name).read_bytes()).hexdigest() == pin, name+' baseline changed')
    sys.path.insert(0, str(V))
    # The pinned harness sets thread limits before importing numerical libraries.
    # Its run() executes the original mathematical assertions. Never call main().
    q = legacy('quad_check.py', 'reference_1_0')
    require(Path(sys.modules['integrals'].__file__).resolve() == V/'integrals.py',
            'must load version 1.1 integrals')
    with contextlib.redirect_stdout(io.StringIO()):
        rows = q.run()
    print('numpy', q.np.__version__, 'pools',
          [(x['internal_api'], x['num_threads']) for x in q.tc.threadpool_info()])
    compare((OLD/'quadrature.csv').read_bytes(), rows, args.cross_env)
    underflow(q, legacy('integrals.py', 'integrals_1_0'))


if __name__ == '__main__':
    main()
