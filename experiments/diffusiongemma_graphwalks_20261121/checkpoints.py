"""Import only source- and checksum-verified complete leaves into a fresh run."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .prepare import digest, json_bytes, save


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal_json(path, value):
    """Publish a complete marker once, so a killed writer leaves no partial seal."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink()


class Checkpoints:
    def __init__(self, root, previous, identity):
        self.root = root.resolve()
        self.previous = [p.resolve() for p in previous]
        self.identity = digest(json_bytes(identity))
        save(self.root / "restart_binding.json", {
            "identity_sha256": self.identity, "previous_attempts": [p.name for p in self.previous],
            "identity": identity,
        })
        for path in self.previous:
            if path.parent != self.root.parent or path == self.root:
                raise ValueError("Restart source must be a previous attempt of the same campaign")
            binding = json.loads((path / "restart_binding.json").read_text())
            if binding["identity_sha256"] != self.identity or digest(json_bytes(binding["identity"])) != self.identity:
                raise ValueError("Source, runtime, reservation or control acceptance differs across attempts")

    def reuse(self, directory, settings):
        key = directory.resolve().relative_to(self.root)
        for source in self.previous:
            leaf = source / key
            marker = leaf / "stage_complete.json"
            if not marker.is_file():
                continue
            record = json.loads(marker.read_text())
            if (record["identity_sha256"] != self.identity or record["settings_sha256"] != digest(json_bytes(settings))
                    or record["stage"] != str(key)):
                raise ValueError(f"Archived stage settings changed in {key}")
            for name, expected in record["files"].items():
                if file_hash(leaf / name) != expected:
                    raise ValueError(f"Archived stage checksum changed in {key}/{name}")
            directory.parent.mkdir(parents=True, exist_ok=True)
            directory.symlink_to(leaf.resolve(), target_is_directory=True)
            return True
        return False

    def seal(self, directory, settings):
        files = {str(path.relative_to(directory)): file_hash(path)
                 for path in sorted(directory.rglob("*.json")) if path.is_file()}
        if not files:
            raise ValueError("Empty stage")
        seal_json(directory / "stage_complete.json", {
            "stage": str(directory.resolve().relative_to(self.root)),
            "settings_sha256": digest(json_bytes(settings)), "identity_sha256": self.identity, "files": files,
        })
