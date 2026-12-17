import cupy as cp
import pytest


def pytest_collection_modifyitems(items):
    """Skip tests marked with `gpu`, and tests parametrized with `use_gpu=True`, if no GPU is available."""
    if cp.cuda.is_available():
        return

    skip = pytest.mark.skip(reason="no GPU available")
    for item in items:
        use_gpu = hasattr(item, "callspec") and item.callspec.params.get("use_gpu", False)
        if use_gpu or item.get_closest_marker("gpu"):
            item.add_marker(skip)
