"""Opt-in pytest plugin (`-p keras_onnxruntime.pytest_kerashub_plugin`) for running KerasHub's test suite without modifying `keras-hub`."""

import os

import keras
import pytest


def _load_exclusions():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(repo_root, "excluded_kerashub_tests.txt")
    exact = set()
    prefixes = []
    if not os.path.exists(path):
        return exact, prefixes
    with open(path, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "::" in line:
                exact.add(line)
            else:
                prefixes.append(line)
    return exact, prefixes


def pytest_configure(config):
    del config
    if keras.config.backend() == "onnxruntime":
        keras.Model.fit = lambda *args, **kwargs: pytest.skip(
            "Model.fit() is not supported on the inference-only onnxruntime backend"
        )
        keras.Model.train_on_batch = lambda *args, **kwargs: pytest.skip(
            "Model.train_on_batch() is not supported on the inference-only onnxruntime backend"
        )


def pytest_collection_modifyitems(config, items):
    del config
    if keras.config.backend() != "onnxruntime":
        return
    exact, prefixes = _load_exclusions()
    if not exact and not prefixes:
        return
    skip_marker = pytest.mark.skip(
        reason="Not supported operation by onnxruntime backend"
    )
    for item in items:
        nid = item.nodeid
        if nid in exact or any(
            nid == p
            or nid.startswith(p.rstrip("/") + "/")
            or nid.startswith(p + "::")
            for p in prefixes
        ):
            item.add_marker(skip_marker)
