"""ONNX Runtime session loading with hardware-accelerator preference and CPU fallback."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_PREFERRED_PROVIDERS = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)


def load_onnx_session(
    model_path: str,
    *,
    purpose: str,
    intra_op_num_threads: int,
    inter_op_num_threads: int,
) -> tuple[Any, str]:
    """Open ``model_path`` using the fastest available provider; return the session and input name."""
    try:
        import onnxruntime
    except ImportError as exc:
        raise RuntimeError(
            f"onnxruntime is required for {purpose} ONNX inference; install horus-drone[perception]"
        ) from exc
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = intra_op_num_threads
    options.inter_op_num_threads = inter_op_num_threads
    available = set(onnxruntime.get_available_providers())
    candidates = [p for p in _PREFERRED_PROVIDERS if p in available]
    session = None
    for provider in candidates:
        try:
            session = onnxruntime.InferenceSession(
                model_path,
                sess_options=options,
                providers=[provider],
            )
            logger.info("%s ONNX session using %s", purpose, provider)
            break
        except Exception as exc:
            logger.warning(
                "%s ONNX provider %s failed (%s); trying the next provider",
                purpose,
                provider,
                exc,
            )
    if session is None:
        session = onnxruntime.InferenceSession(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    inputs = session.get_inputs()
    if not inputs:
        raise RuntimeError(f"{purpose} ONNX model has no inputs: {model_path}")
    return session, inputs[0].name
