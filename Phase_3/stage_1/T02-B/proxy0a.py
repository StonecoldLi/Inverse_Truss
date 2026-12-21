"""Frozen 0a-P M-displacement library. CPU FP64, no observations or holdout."""
import ctypes
import datetime
import hashlib
import io
import json
import os
import platform
import sys
import time
import traceback
import types
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
sys.dont_write_bytecode = True
D = Path(__file__).resolve().parent
ROOT = D.parents[2]
SRC = ROOT / 'Phase_2/stage_2'
OUT = D / 'proxy0a'
ARM = SRC / '05/arms.py'
RUN = SRC / '03/runs/0aP_130_11'
PINS = {
    ARM: 'aff8aa4af5c552e9c89a75655ac7bde915ed3e977b213b7de737d39a53de5b9e',
    SRC / '03/plan.json': '5bb9748b5e8c7e2f14e153d0abbcaee61792f6d0d8e9178fa6fa0ef53b2a51b0',
    RUN / 'done.json': 'd091db0615b302e3e58ae1f46ee70b56194faa3036776ca0c047f875c550d6d4',
    RUN / 'weights.npz': 'dd6b4e5048be798a01037f56dcaf2bb9b0f8e2560c38923a7f1b8ac255cc78b4'
}


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def threads():
    np.eye(4) @ np.eye(4)
    info = torch.__config__.parallel_info()
    counts = {'intra': torch.get_num_threads(), 'interop': torch.get_num_interop_threads()}
    for name in ('omp_get_max_threads()', 'mkl_get_max_threads()'):
        counts[name] = int(next(s for s in info.splitlines() if name in s).split(':')[-1])
    for m in psutil.Process().memory_maps():
        if 'libscipy_openblas' in m.path.lower():
            counts[Path(m.path).name] = ctypes.CDLL(m.path).scipy_openblas_get_num_threads64_()
    require(len(counts) >= 5 and all(v == 1 for v in counts.values()), counts)
    return dict(readback=counts, torch=info)


def generate(graph, source, target):
    start = time.perf_counter()
    # Load only nominal features consumed by the original 05 arm.
    fields = ('xyz_m length_m area_m2 E_Pa fixed free connectivity '
              'node_ids member_ids member_role').split()
    with np.load(source, allow_pickle=False) as src:
        x = {key: src[key] for key in fields}
        loads = np.array(src['force'][:2], dtype=np.float64)
    m, n = len(x['member_ids']), len(x['node_ids'])
    expected = dict(C2=(336, 72), F1=(432, 120))
    free = x['free']
    require((m, int((free % 3 == 2).sum())) == expected[graph], 'graph')
    require(loads.shape == (2, n, 3) and np.isfinite(loads).all(), 'loads')
    require(len(set(x['member_ids'])) == m and len(set(x['node_ids'])) == n, 'duplicate ID')
    x['H__E'], x['H__A'] = x['E_Pa'], x['area_m2']
    k0 = x['E_Pa'] * x['area_m2'] / x['length_m']
    F = loads.reshape(2, -1)
    dF = np.zeros(3 * n)
    iz = np.flatnonzero(free % 3 == 2)
    nodes = free[iz] // 3
    d = np.arange(9, dtype=np.float64) / 10
    grad = np.zeros((m, n, 2))
    delta = np.zeros((len(d), m, n, 2))

    def forward(i, rate, tangent=False):
        k = k0.copy()
        k[i] *= 1 - rate
        dk = np.zeros(m)
        dk[i] = -k0[i]
        out = np.zeros((n, 2))
        for j in (0, 1):
            state = arms.build(x, k, F[j], '0a', 11)
            require(state.run == '0aP_130_11' and state.beststep == 10000
                    and state.weights_sha == PINS[RUN / 'weights.npz'], 'checkpoint')
            y = state.jvp(dk, dF) if tangent else state.y
            out[nodes, j] = y[0][iz] * 1000.
        return out

    first = time.perf_counter()
    base = forward(0, 0.)
    ready = time.perf_counter()
    forward_ms, tangent_ms = [], []
    for i in range(m):
        for j in range(1, len(d)):
            tick = time.perf_counter()
            delta[j, i] = forward(i, d[j]) - base
            forward_ms.append(1e3 * (time.perf_counter() - tick))
        tick = time.perf_counter()
        grad[i] = forward(i, .05, tangent=True)
        tangent_ms.append(1e3 * (time.perf_counter() - tick))
    done = time.perf_counter()
    require(np.isfinite(grad).all() and np.isfinite(delta).all(), 'non-finite')
    # Check both loads independently. Choose by nominal order only.
    checks = []
    for role in ('upper_chord', 'lower_chord', 'web'):
        i = int(np.flatnonzero(x['member_role'] == role)[0])
        for h in (1e-4, 5e-5):
            diff = (forward(i, .05 + h) - forward(i, .05 - h)) / (2*h)
            for j, load in enumerate(('C06', 'W+X')):
                err = np.linalg.norm(grad[i, :, j] - diff[:, j])
                norm = np.linalg.norm(grad[i, :, j])
                threshold = 1e-8 + 1e-6 * norm
                require(err <= threshold, f'{i} {load} {h} {err} {threshold}')
                checks.append(dict(role=role, member=str(x['member_ids'][i]), load=load, h=h,
                                   err_mm=err, grad_norm_mm=norm, limit_mm=threshold))
    verified = time.perf_counter()
    archive = io.BytesIO()
    np.savez_compressed(archive, d=d, delta=delta, grad=grad,
                        node_ids=x['node_ids'], member_ids=x['member_ids'])
    data = archive.getvalue()
    with target.open('xb') as fd:
        fd.write(data)
    require(digest(target.read_bytes()) == digest(data), 'archive')
    return dict(graph=graph, loads=['C06', 'W+X'], node_count=n, member_count=m,
                grid=d.tolist(), derivative_at=.05, unit='mm', sha256=digest(data),
                candidate_loads=len(forward_ms)*2, jvp_loads=len(tangent_ms)*2,
                healthy_loads=2, fd_loads=len(checks)*2, fd=checks,
                input_sec=first-start, first_healthy_inc_weights_sec=ready-first,
                candidates_inc_jvp_sec=done-ready, fd_sec=verified-done,
                pack_sec=time.perf_counter()-verified, copy_gpu_sec=0.,
                forward_pair_ms_p50_p95=np.percentile(forward_ms, [50, 95]).tolist(),
                build_jvp_pair_ms_p50_p95=np.percentile(tangent_ms, [50, 95]).tolist())


if __name__ == '__main__':
    start = time.perf_counter()
    require(len(sys.argv) == 2 and sys.argv[1] in ('C2', 'F1'), 'proxy0a.py C2|F1')
    graph = sys.argv[1]
    OUT.mkdir(exist_ok=True)
    source = D / 'registry' / (graph + '.npz')
    target = OUT / (graph + '.npz')
    log = OUT / (graph + '_' + datetime.datetime.now().strftime('%H%M%S_%f') + '.json')
    history = []
    inputs = set(PINS) | {source, D / 'proxy0a.py'}

    def audit(event, args):
        if event not in ('open', 'os.listdir', 'os.scandir') or not isinstance(args[0], (bytes, str, os.PathLike)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if not p.is_relative_to(ROOT):
            return
        writing = event == 'open' and bool(args[2] & (os.O_APPEND|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_WRONLY))
        ok = event == 'open' and (p in (target, log) or (p in inputs and not writing))
        history.append(dict(time=now(), path=p.relative_to(ROOT).as_posix(), write=writing, event=event, allowed=ok))
        if not ok:
            raise PermissionError(p)

    sys.addaudithook(audit)
    info = dict(start=now(), cmd=[sys.executable, '-I', '-B', *sys.argv], python=sys.version,
                graph=graph, processor=platform.processor(), access=history)
    try:
        import numpy as np
        import psutil
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        info.update(torch=torch.__version__, numpy=np.__version__, psutil=psutil.__version__, before=threads())
        hashes = {p: digest(p.read_bytes()) for p in sorted(inputs)}
        info['inputs'] = {p.relative_to(ROOT).as_posix(): h for p, h in hashes.items()}
        require(all(hashes[p] == h for p, h in PINS.items()), 'upstream pins')
        # Execute the unmodified, hash-checked original module without importing neighbours.
        arms = types.ModuleType('arms')
        arms.__file__ = str(ARM)
        exec(compile(ARM.read_bytes(), arms.__file__, 'exec'), arms.__dict__)
        info['prep_sec'] = time.perf_counter() - start
        info['result'] = generate(graph, source, target)
        require(all(hashes[p] == digest(p.read_bytes()) for p in hashes), 'input drift')
        info.update(after=threads(), peak_bytes=psutil.Process().memory_info().peak_wset, ok=True)
    except BaseException:
        info.update(ok=False, error=traceback.format_exc())
        raise
    finally:
        info.update(end=now(), wall_sec=time.perf_counter()-start)
        with log.open('x', encoding='utf-8') as fd:
            json.dump(info, fd, indent=2, allow_nan=False, ensure_ascii=False)
        print(graph, info['ok'], info['wall_sec'], log.name)
