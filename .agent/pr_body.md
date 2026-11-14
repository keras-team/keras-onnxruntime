## Description

This PR introduces Continuous Integration (CI) to the repository via GitHub Actions, establishing the testing pipeline for the `keras-onnxruntime` backend.

**Changes:**
1. **GitHub Actions Workflow:** Created `.github/workflows/tests.yml` to automatically run tests on `push` and `pull_request`. It installs Keras, `onnxruntime`, and our local package, sets the `KERAS_ALLOW_UNOFFICIAL_BACKEND` environment variable, and runs `pytest`.
2. **Initial Test Suite:** Added `tests/test_core.py` and `tests/test_numpy.py` to verify that our Phase 1 (core, Variables) and Phase 2 (NumPy ops) implementations correctly interface with the Keras API in eager mode.
