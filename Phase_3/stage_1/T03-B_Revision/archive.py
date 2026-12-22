"""Completion, diagnostics, rendering QA and manifest. All invocations have external receipts."""
from driver import *
def main():
    if job=='index' and args==['diagnostics']:
        from decomposition import run_checks
        return run_checks()
    if job=='index' and args==['layout']:
        from layout import run_layout
        return run_layout()
    assert not args
    from handover import deliver
    return deliver(job=='verify')
