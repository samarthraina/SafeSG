#!/usr/bin/env python3
"""Prepare or verify the pinned local ROBIN assets; never runs a model.

Downloads are explicit (`download --execute`). Verification is offline. The
resulting lock records every inference asset and the actual Python environment.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ngnsc.artifacts import atomic_write_json


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check_file(path, expected):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError(f'Missing regular asset: {path}')
    size = path.stat().st_size
    if expected.get('bytes') is not None and size != expected['bytes']:
        raise ValueError(f'Wrong asset size: {path.name}')
    if expected.get('sha256') and digest(path) != expected['sha256']:
        raise ValueError(f'Wrong SHA-256: {path.name}')
    if expected.get('git_blob_sha1'):
        h = hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as f:
            for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
                h.update(b)
        if h.hexdigest() != expected['git_blob_sha1']:
            raise ValueError(f'Wrong Git blob hash: {path.name}')
    return {'bytes': size, 'sha256': digest(path)}


def source_identity(path, expected):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != expected:
        raise ValueError(f'Wrong source revision: {path}')
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError(f'Modified source checkout: {path}')
    # Include all tracked source bytes so modification after setup is detected.
    h = hashlib.sha256()
    for name in sorted(git('ls-files').splitlines()):
        p = Path(path) / name
        if p.is_file():
            h.update(name.encode() + b'\0' + digest(p).encode() + b'\n')
    return {'commit': expected, 'tracked_tree_sha256': h.hexdigest()}


def environment_identity():
    packages = {}
    for d in importlib.metadata.distributions():
        name = d.metadata.get('Name')
        if name:
            packages[name.lower().replace('_', '-')] = d.version
    return {'python': platform.python_version(), 'packages': dict(sorted(packages.items()))}


def inventory(pins, model_root, repo, sam_repo):
    base = Path(model_root) / 'robin'
    files = {rel: check_file(base / rel, spec) for rel, spec in pins['files'].items()}
    return {'schema': 'safesg-robin-asset-lock-v1',
            'pins_sha256': hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest(),
            'model_revision': pins['model_revision'], 'files': files,
            'source': source_identity(repo, pins['source_commit']),
            'sam_source': source_identity(sam_repo, pins['sam_source_commit']),
            'environment': environment_identity()}


def lock_or_verify(pins, model_root, repo, sam_repo, *, verify=False):
    current = inventory(pins, model_root, repo, sam_repo)
    lock = Path(model_root) / 'robin' / 'ASSET_LOCK.json'
    if lock.exists():
        if json.loads(lock.read_text()) != current:
            raise ValueError('ROBIN assets, source or environment differ from ASSET_LOCK.json; preserve the old setup and use a new asset directory')
    elif verify:
        raise ValueError('ASSET_LOCK.json missing; finish setup before preflight')
    else:
        atomic_write_json(lock, current)
    return {'ok': True, 'asset_lock': str(lock), 'sha256': digest(lock), 'files': len(current['files'])}


def download(pins, model_root):
    # Exact files only: training state and training_args pickles are not needed.
    from huggingface_hub import hf_hub_download
    base = Path(model_root) / 'robin'
    for rel, spec in pins['files'].items():
        target = base / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            check_file(target, spec)
            continue
        if 'hf_filename' in spec:
            got = Path(hf_hub_download(repo_id=pins['model_id'], revision=pins['model_revision'],
                                      filename=spec['hf_filename'], local_dir=str(target.parent)))
            if got.resolve() != target.resolve():
                raise ValueError('Unexpected Hub download location')
        else:
            tmp = target.with_suffix(target.suffix + '.part')
            with urllib.request.urlopen(spec['url'], timeout=120) as response, tmp.open('wb') as out:
                while True:
                    block = response.read(4 * 1024 * 1024)
                    if not block:
                        break
                    out.write(block)
            check_file(tmp, spec)
            tmp.replace(target)
        check_file(target, spec)
        print(f'Verified {rel}', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['download', 'lock', 'verify'])
    ap.add_argument('--pins', type=Path, default=ROOT / 'configs/study/robin_asset_pins_v1.json')
    ap.add_argument('--model-root', type=Path, default=os.environ.get('SAFESG_MODEL_ROOT'))
    ap.add_argument('--repo', type=Path, default=os.environ.get('SAFESG_ROBIN_REPO', ROOT / 'third_party/SyntheticVG'))
    ap.add_argument('--sam-repo', type=Path, default=ROOT / 'third_party/segment-anything')
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args(argv)
    try:
        if args.model_root is None:
            raise ValueError('Set SAFESG_MODEL_ROOT or --model-root')
        pins = json.loads(args.pins.read_text())
        if args.mode == 'download':
            if not args.execute:
                raise ValueError('Downloads require --execute')
            download(pins, args.model_root)
            return 0
        print(json.dumps(lock_or_verify(pins, args.model_root, args.repo, args.sam_repo,
                                       verify=args.mode == 'verify'), indent=2))
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        print(f'REFUSED: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
