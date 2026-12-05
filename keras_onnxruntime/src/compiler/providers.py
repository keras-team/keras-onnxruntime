"""Execution provider discovery, environment overrides, and device scoping."""

import collections.abc
import contextlib
import os
import threading

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - exercised via unit test
    ort = None

_ORT_INSTALL_HINT = (
    "`onnxruntime` is not installed. Install the CPU runtime with "
    '`pip install "keras-onnxruntime[cpu]"` or the NVIDIA CUDA runtime with '
    '`pip install "keras-onnxruntime[gpu]"`.'
)


def require_onnxruntime():
    """Returns the imported `onnxruntime` module or raises an actionable
    error.
    """
    if ort is None:
        raise ImportError(_ORT_INSTALL_HINT)
    return ort


# Auto-enabled only when a dedicated GPU wheel (`onnxruntime-gpu` or
# `onnxruntime-directml`) is installed. `CoreMLExecutionProvider` is bundled in
# the standard macOS CPU wheel and downcasts FP32 Conv weights to FP16, so it
# stays opt-in via `keras.device("gpu:0")`, `keras.device("coreml")`, or
# `KERAS_ORT_PROVIDERS=CoreMLExecutionProvider`.
DEFAULT_ACCELERATOR_PROVIDERS = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
)

_ENV_VAR = "KERAS_ORT_PROVIDERS"
_ALLOW_TF32_ENV = "KERAS_ORT_ALLOW_TF32"
_DEVICE_STATE = threading.local()
_PRELOAD_LOCK = threading.Lock()
_CUDA_DLLS_PRELOADED = False


def _device_stack():
    stack = getattr(_DEVICE_STATE, "stack", None)
    if stack is None:
        stack = []
        _DEVICE_STATE.stack = stack
    return stack


def current_device():
    """Returns `(device_type, device_index)` for the innermost
    `device_scope`.
    """
    stack = _device_stack()
    return stack[-1] if stack else None


def _invalid_device_error(raw):
    return ValueError(
        "Invalid value for argument `device_name`. "
        "Expected a string like 'gpu:0' or 'cpu'. "
        f"Received: device_name='{raw}'"
    )


def _parse_device_name(device_name):
    if not isinstance(device_name, str):
        raise _invalid_device_error(device_name)
    cleaned = device_name.strip()
    if not cleaned:
        raise _invalid_device_error(device_name)
    lowered = cleaned.lower()
    if lowered.startswith("/device:"):
        lowered = lowered[len("/device:") :]
    elif lowered.startswith("/"):
        lowered = lowered[1:]
    parts = lowered.split(":")
    if len(parts) > 2 or not parts[0]:
        raise _invalid_device_error(device_name)
    dev_type = parts[0]
    if dev_type == "directml":
        dev_type = "dml"
    if dev_type not in {"cpu", "gpu", "cuda", "coreml", "dml"}:
        raise _invalid_device_error(device_name)
    dev_idx = None
    if len(parts) == 2:
        if not (parts[1].isascii() and parts[1].isdigit()):
            raise _invalid_device_error(device_name)
        dev_idx = int(parts[1])
    if dev_type == "coreml" and dev_idx not in (None, 0):
        raise _invalid_device_error(device_name)
    return dev_type, dev_idx


@contextlib.contextmanager
def _enter_device_scope(parsed):
    stack = _device_stack()
    stack.append(parsed)
    dev_type, dev_idx = parsed
    canonical = f"{dev_type}:{dev_idx}" if dev_idx is not None else dev_type
    try:
        yield canonical
    finally:
        stack.pop()


def device_scope(device_name):
    """Thread-local context manager backing `keras.device(...)`."""
    parsed = _parse_device_name(device_name)
    return _enter_device_scope(parsed)


def _provider_name(entry):
    return entry[0] if isinstance(entry, tuple) else entry


def _with_device_id(provider_name, dev_idx):
    if dev_idx in (None, 0):
        return provider_name
    return (provider_name, {"device_id": str(dev_idx)})


def _append_cpu_fallback(entries, available_set):
    names = {_provider_name(e) for e in entries}
    if (
        "CPUExecutionProvider" in available_set
        and "CPUExecutionProvider" not in names
    ):
        return [*entries, "CPUExecutionProvider"]
    return list(entries)


def _normalize_explicit_providers(providers, available, available_set):
    if isinstance(providers, (str, bytes)) or not isinstance(
        providers, collections.abc.Sequence
    ):
        raise ValueError(
            "`providers` must be a sequence of provider names or "
            f"`(name, options)` tuples, got {providers!r}."
        )
    normalized = []
    seen = set()
    for entry in providers:
        if isinstance(entry, str):
            name, opts = entry, None
        elif (
            isinstance(entry, tuple)
            and len(entry) == 2
            and isinstance(entry[0], str)
            and isinstance(entry[1], dict)
        ):
            name = entry[0]
            opts = {str(k): str(v) for k, v in entry[1].items()}
        else:
            raise ValueError(
                "Invalid provider entry "
                f"{entry!r}; expected `'ProviderName'` or "
                "`('ProviderName', dict)`."
            )
        if name not in available_set:
            raise ValueError(
                f"Execution provider {name!r} is not available. "
                f"Available providers: {list(available)}"
            )
        if name not in seen:
            seen.add(name)
            normalized.append((name, opts) if opts else name)
    if not normalized:
        raise ValueError("`providers` must be non-empty when specified.")
    return _append_cpu_fallback(normalized, available_set)


def _resolve_from_device(dev_type, dev_idx, available, available_set):
    if dev_type == "cpu":
        if "CPUExecutionProvider" in available_set:
            return ["CPUExecutionProvider"]
        return list(available)
    if dev_type == "gpu":
        if "CUDAExecutionProvider" in available_set:
            return _append_cpu_fallback(
                [_with_device_id("CUDAExecutionProvider", dev_idx)],
                available_set,
            )
        if "DmlExecutionProvider" in available_set:
            return _append_cpu_fallback(
                [_with_device_id("DmlExecutionProvider", dev_idx)],
                available_set,
            )
        if "CoreMLExecutionProvider" in available_set and dev_idx in (None, 0):
            return _append_cpu_fallback(
                ["CoreMLExecutionProvider"], available_set
            )
        if "CPUExecutionProvider" in available_set:
            return ["CPUExecutionProvider"]
        return list(available)
    target_map = {
        "cuda": "CUDAExecutionProvider",
        "coreml": "CoreMLExecutionProvider",
        "dml": "DmlExecutionProvider",
    }
    target = target_map[dev_type]
    if target not in available_set:
        raise ValueError(
            f"Device '{dev_type}' requires {target!r}, which is not available. "
            f"Available providers: {list(available)}"
        )
    entry = target if dev_type == "coreml" else _with_device_id(target, dev_idx)
    return _append_cpu_fallback([entry], available_set)


def _resolve_from_env(raw_env, available, available_set):
    names = [part.strip() for part in raw_env.split(",") if part.strip()]
    if not names:
        raise ValueError(
            f"{_ENV_VAR}={raw_env!r} did not specify any execution provider "
            f"names. Available providers: {list(available)}"
        )
    deduped = []
    seen = set()
    for name in names:
        if name not in available_set:
            raise ValueError(
                f"Unknown or unavailable ONNX Runtime execution provider "
                f"{name!r} in {_ENV_VAR}={raw_env!r}. "
                f"Available providers: {list(available)}"
            )
        if name not in seen:
            seen.add(name)
            deduped.append(name)
    return _append_cpu_fallback(deduped, available_set)


def _maybe_preload_cuda_dlls(resolved):
    global _CUDA_DLLS_PRELOADED
    if _CUDA_DLLS_PRELOADED:
        return
    names = {_provider_name(e) for e in resolved}
    if not (names & {"CUDAExecutionProvider", "TensorrtExecutionProvider"}):
        return
    with _PRELOAD_LOCK:
        if _CUDA_DLLS_PRELOADED:
            return
        try:
            preload = (
                getattr(ort, "preload_dlls", None) if ort is not None else None
            )
            if callable(preload):
                try:
                    preload()
                except Exception:
                    pass
        finally:
            _CUDA_DLLS_PRELOADED = True


def resolve_providers(providers=None, available_providers=None):
    """Resolves the ordered ONNX Runtime execution provider list.

    Precedence:
    1. Explicit `providers` argument (if not `None`).
    2. Active `keras.device(...)` scope (`device_scope`).
    3. `KERAS_ORT_PROVIDERS` comma-separated environment variable.
    4. Auto-discovery (`CUDAExecutionProvider` -> `DmlExecutionProvider` ->
       `CPUExecutionProvider`).
    """
    available = (
        list(available_providers)
        if available_providers is not None
        else list(require_onnxruntime().get_available_providers())
    )
    available_set = set(available)

    if providers is not None:
        resolved = _normalize_explicit_providers(
            providers, available, available_set
        )
    else:
        active_dev = current_device()
        if active_dev is not None:
            resolved = _resolve_from_device(
                active_dev[0], active_dev[1], available, available_set
            )
        else:
            raw_env = os.environ.get(_ENV_VAR, "")
            if raw_env.strip():
                resolved = _resolve_from_env(raw_env, available, available_set)
            else:
                accel = next(
                    (
                        p
                        for p in DEFAULT_ACCELERATOR_PROVIDERS
                        if p in available_set
                    ),
                    None,
                )
                resolved = _append_cpu_fallback(
                    [accel] if accel is not None else [], available_set
                )
                if not resolved:
                    resolved = list(available)

    if available_providers is None:
        _maybe_preload_cuda_dlls(resolved)
    return resolved


def _cuda_tf32_flag():
    return "1" if os.environ.get(_ALLOW_TF32_ENV, "") == "1" else "0"


def effective_ort_providers(resolved_providers):
    """Applies default session-level provider options (IEEE FP32
    `use_tf32=0`).
    """
    tf32_val = _cuda_tf32_flag()
    effective = []
    for entry in resolved_providers:
        if entry == "CUDAExecutionProvider":
            effective.append(("CUDAExecutionProvider", {"use_tf32": tf32_val}))
        elif (
            isinstance(entry, tuple)
            and entry[0] == "CUDAExecutionProvider"
            and "use_tf32" not in entry[1]
        ):
            effective.append(
                ("CUDAExecutionProvider", {**entry[1], "use_tf32": tf32_val})
            )
        else:
            effective.append(entry)
    return effective


def provider_cache_key(resolved_providers):
    """Canonical hashable cache key for a resolved provider sequence."""
    key = []
    for entry in effective_ort_providers(resolved_providers):
        if isinstance(entry, tuple):
            name, opts = entry
            key.append(
                (name, tuple(sorted((str(k), str(v)) for k, v in opts.items())))
            )
        else:
            key.append((entry, ()))
    return tuple(key)


def get_execution_providers():
    """Returns the currently active ONNX Runtime execution provider list."""
    return resolve_providers()
