"""Portable paths, configuration, policy features and integrity checks."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

ASSETS=Path(__file__).resolve().parent/'assets'
CONFIG=ASSETS/'foundation.json'

def hash_file(path):
    with Path(path).open("rb") as f:
        return sha256_iter(f)


def sha256_iter(f):
    checksum = sha256()
    for chunk in iter(lambda: f.read(1024*1024), b""):
        checksum.update(chunk)
    return checksum.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def observation(xy, velocity, goal, angles, angular_rate, command, previous_rate, edge):
    margins = np.stack((edge[0]-xy[..., 0], edge[0]+xy[..., 0],
                        edge[1]-xy[..., 1], edge[1]+xy[..., 1]), axis=-1)
    return np.concatenate((xy, velocity, goal, angles, angular_rate,
                           command, previous_rate, margins), axis=-1).astype(np.float32)


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def verify_assets():
    manifest=read_json(ASSETS/'manifest.json')
    for name,expected in manifest['files'].items():
        if hash_file(ASSETS/name)!=expected:
            raise ValueError(f'Bundled asset hash differs: {name}')
    return manifest
