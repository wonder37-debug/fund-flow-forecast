"""Content fingerprint for a Stage 6.4 training run."""
import hashlib
import json

from experiments.chronos2 import sha256_file


def cache_signature(manifest, paths, root):
    manifest["sha256"] = {p.resolve().relative_to(root).as_posix(): sha256_file(p) for p in paths}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
