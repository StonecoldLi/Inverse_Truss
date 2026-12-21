"""02.4 verify exact design/plan joins and observe the key reaching each view entry."""
from fractions import Fraction
from itertools import product
from unittest.mock import patch

from setup02 import OUT, read, records, xhold

DESIGNS = {
    'X_snow_two_end_bands_X': ('S', 'both_x', ''),
    'X_wind_+X_four_corners': ('W', 'four_corners', 'W+X'),
}
KEYS = {'X_S_8', 'X_S_5', 'X_W_8', 'X_W_5'}
PORTS = ('inputs', 'targets')


def requests():
    """Join on physical load family and exact ratio, without constructing any X vector."""
    plan = {}
    for row in read(OUT/'load_plan.csv'):
        if row['group'] != 'X':
            continue
        assert row['part'] == 'test' and row['rule_only'] == '1'
        ratio = Fraction(row['ratio'])
        ident = (row['kind'], row['region'], row['wind'], ratio)
        assert ident not in plan and ratio in (Fraction(1, 8), Fraction(1, 5))
        assert row['key'] == f"X_{row['kind']}_{ratio.denominator}"
        plan[ident] = row['key']
    assert len(plan) == 4 and set(plan.values()) == KEYS
    held = read(OUT/'held_design.csv')
    assert held == xhold
    cases = {}
    for row in held:
        t = row['seat_id']
        assert row['parent'] == records[t]['parent'] and row['position'].startswith('ratio=')
        ratio = Fraction(row['position'].removeprefix('ratio='))
        key = plan[(*DESIGNS[row['load']], ratio)]
        assert (t, key) not in cases, (t, key, 'duplicate held request')
        cases[t, key] = (row['load'], row['position'])
    parents = {t for t, r in records.items() if r['X_parent'] == '1'}
    assert len(parents) == 9 and set(cases) == set(product(parents, KEYS))
    return cases


def probe(view):
    assert view.mode == 'train'
    rows = []
    for (t, key), (load, position) in requests().items():
        assert key not in view.keys(t)
        for port in PORTS:
            # A probe that reaches the data file, even if later rejected, must fail.
            with patch.object(view, '_file', side_effect=AssertionError('reached file')) as opened, \
                    patch.object(view, '_subset', wraps=view._subset) as observed:
                try:
                    getattr(view, port)(t, (key,))
                except PermissionError:
                    pass
                else:
                    raise AssertionError((t, key, port, 'permission granted'))
                observed.assert_called_once_with(t, port, (key,))
                opened.assert_not_called()
                tag, entry, (actual,) = observed.call_args.args
                rows.append(dict(test=f'{tag}/{actual}/{entry}', result='denied',
                                 seat_id=tag, key=actual, entry=entry, load=load, position=position,
                                 file_calls=str(opened.call_count)))
    return rows


def check_denials(rows):
    expected = requests()
    assert len(set(r['test'] for r in rows)) == len(rows)
    assert all(r['result'] == 'denied' for r in rows)
    held = [r for r in rows if r.get('seat_id')]
    assert len(rows) - len(held) == 29
    actual = [(r['seat_id'], r['key'], r['entry']) for r in held]
    assert len(actual) == len(set(actual)) == 72
    assert set(actual) == {(t, k, p) for t, k in expected for p in PORTS}
    for r in held:
        assert (r['load'], r['position']) == expected[r['seat_id'], r['key']]
        assert r['file_calls'] == '0'
        assert r['test'] == '/'.join((r['seat_id'], r['key'], r['entry']))

