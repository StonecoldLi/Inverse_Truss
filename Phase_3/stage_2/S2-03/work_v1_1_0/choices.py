"""Prior-only supplemental layouts for S2-03/1.1.0. No file or case access."""
import numpy as np


def build(x, G, N, sd, lays, design):
    """One order entry per selected physical component, including repeated Z.

    order is the original selection sequence. sigma follows ascending free slot
    and holds one frame's two load-specific standard deviations. The caller
    expands each z_rep3 slot into three separate readings for inference.
    """
    free = x["free"]
    n = len(free)
    assert free.shape == (n,) and np.all(np.diff(free) > 0)
    assert G.shape == (len(N), n) and N.shape == (len(x["rho"]), 2)
    assert sd.shape == (n, 2) and np.isfinite(sd).all() and sd.min() >= .01
    node, axis = free // 3, free % 3
    all_slots = np.arange(n, dtype=np.int64)
    z = all_slots[axis == 2]
    p = (len(z) + 9) // 10
    grid = np.full((len(x["node_ids"]), 3), -1, dtype=np.int64)
    grid[node, axis] = all_slots
    tri = grid[(grid >= 0).all(axis=1)].ravel()
    sites = node[lays[10, "site"]]
    xyz = grid[sites].ravel()
    assert len(sites) == p and len(np.unique(sites)) == p
    assert np.all(xyz >= 0) and np.array_equal(xyz, lays[10, "xyz"])
    # design._prior takes one row per axis, not one per free slot.
    main = np.stack([sd[axis == a][0] for a in range(3)])
    assert np.array_equal(main[axis], sd)
    profiles = (("main", main), ("equal", np.tile(main[2], (3, 1))),
                ("mid", np.sqrt(main * .01)), ("fixed", np.full_like(main, .01)))
    rows = []

    def add(arm, order, rate=10):
        order = np.asarray(order, dtype=np.int64).copy()
        k = (rate * len(z) + 99) // 100
        assert order.shape == (k,) and len(np.unique(order)) == k
        assert order.min() >= 0 and order.max() < n
        if arm.endswith("_tri"):
            assert (grid[node[order]] >= 0).all()
            if arm == "one_tri":
                assert len(np.unique(node[order])) == k
        if arm == "axis_reopt":
            assert np.array_equal(np.sort(node[order]), np.sort(sites))
        if arm == "axis_reseat":
            assert np.array_equal(np.sort(node[order]), np.sort(node[new_z]))
        if arm in ("z_reopt", "z_rep3"):
            assert (axis[order] == 2).all()
        if arm == "z_rep3":
            assert np.array_equal(grid[node[order]].ravel(), lays[rate, "xyz"])
        repeats = 3 if arm == "z_rep3" else 1
        gain = float(np.log1p(repeats * V[order].sum(axis=0)) @ w)
        assert np.isfinite(gain) and gain >= 0
        rows.append(dict(cfg=f"{noise}{rate}_{arm}", rate=rate, noise=noise,
                         arm=arm, order=order, sigma=sigma[axis[np.sort(order)]],
                         gain=gain))

    for noise, sigma in profiles:
        V, w = design._prior(x, G, N, sigma)
        if noise == "main":
            add("one_tri", design._greedy(V, w, tri, p, node))
            add("pool_tri", design._greedy(V, w, tri, p))
        else:
            # Keep the original main-noise site set even if z_reopt moves it.
            add("axis_reopt", design._greedy(V, w, np.sort(xyz), p, node))
            add("pool_reopt", design._greedy(V, w, all_slots, p))
            new_z = design._greedy(V, w, z, p)
            add("z_reopt", new_z)
            # The audit used a new Z design before choosing the direction.
            new_xyz = grid[node[new_z]].ravel()
            assert np.all(new_xyz >= 0)
            add("axis_reseat", design._greedy(V, w, np.sort(new_xyz), p, node))
        for rate in ((10, 1, 25, 100) if noise == "main" else (10,)):
            add("z_rep3", lays[rate, "site"], rate)
        del V
    assert len(rows) == len({r["cfg"] for r in rows}) == 21
    return sorted(rows, key=lambda r: (10, 1, 25, 100).index(r["rate"]))
