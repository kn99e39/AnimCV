"""Reconstruction backend boundary.

A backend (1) checks that its frozen runtime and pinned payloads are present, (2) runs genuine inference on a source
video and preserves its NATIVE output unchanged (files + SHA-256 + provenance), (3) lists subject tracks, and
(4) converts one subject track into the common Human Motion State, keeping model-specific data in a separate payload.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


class BackendError(RuntimeError):
    """Inference or conversion failed (recorded; never replaced by cached or fabricated output)."""


class BackendUnavailable(BackendError):
    """A prerequisite (runtime, model payload, licence-restricted body model) is missing or does not match its pin."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class NativeOutput:
    backend: str
    directory: str
    files: dict = field(default_factory=dict)        # relative name -> sha256
    provenance: dict = field(default_factory=dict)   # source identity, payload pins, configuration, execution record
    tracks: list = field(default_factory=list)       # [{"track_id", "first", "last", "count"}]

    def write(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @staticmethod
    def read(path):
        return NativeOutput(**json.loads(Path(path).read_text()))

    def verify(self):
        for name, digest in self.files.items():
            if sha256_file(Path(self.directory) / name) != digest:
                raise BackendError(f"native output {name} changed since inference")
        return True


class ReconstructionBackend:
    name = "abstract"
    skeleton = None

    def check_available(self):
        raise NotImplementedError

    def infer(self, video, out_dir):
        raise NotImplementedError

    def to_state(self, native, subject, frames=None):
        raise NotImplementedError

    @staticmethod
    def select_subject(tracks, subject):
        """``subject``: an upstream track id (int) or ``"longest"`` (most frames; ties -> lowest id).  Declared in the
        provenance; no reference data is consulted."""
        if not tracks:
            raise BackendError("backend produced no subject track")
        if subject == "longest":
            return sorted(tracks, key=lambda t: (-t["count"], t["track_id"]))[0]["track_id"]
        ids = [t["track_id"] for t in tracks]
        if int(subject) not in ids:
            raise BackendError(f"subject track {subject} not in {ids}")
        return int(subject)
