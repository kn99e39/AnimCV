"""Reconstruction backends.  ``get_backend`` is the only lookup; nothing is imported until requested."""

from __future__ import annotations

from .base import BackendError, BackendUnavailable, NativeOutput, ReconstructionBackend  # noqa: F401


def get_backend(name, **config):
    if name == "wham":
        from .wham import WhamBackend
        return WhamBackend(**config)
    raise BackendUnavailable(f"unknown reconstruction backend {name!r} (available: wham)")
