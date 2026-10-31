"""Read-only dataset audit, local hash cache and disjoint fusion manifests."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import random
import re
import sqlite3
from uuid import uuid4

from PIL import Image
from tqdm import tqdm

from config import CANONICAL_LABELS, canonicalize_label

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_VERSION = 1


def local_output(path):
    path = Path(path).resolve()
    if path == PROJECT_ROOT or PROJECT_ROOT not in path.parents:
        raise ValueError(f'Output must be a subdirectory of {PROJECT_ROOT}: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value):
    path = Path(path)
    local_output(path.parent)
    # Keep the temporary filename short so atomic writes also work from deep
    # Windows checkout paths that approach the legacy MAX_PATH limit.
    temp = path.parent / f'.{uuid4().hex}.tmp'
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    temp.replace(path)


def source_key(path):
    # MMAFEDB/ExpW can contain multiple face crops from the same source photo.
    # Remove dataset row ID + expression ID but keep the entire source filename.
    return re.sub(r'^\d+Exp\d', '', Path(path).stem, flags=re.IGNORECASE).casefold()


def scan_split(path, metadata=True):
    path = Path(path).resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    rows = []
    for folder in sorted(path.iterdir()):
        if not folder.is_dir():
            continue
        try:
            label = CANONICAL_LABELS.index(canonicalize_label(folder.name))
        except ValueError:
            continue
        for directory, _, filenames in os.walk(folder):
            for name in sorted(filenames):
                if Path(name).suffix.casefold() not in IMAGE_EXTS:
                    continue
                p = Path(directory) / name
                row = {'path': str(p), 'label': label, 'source': source_key(p)}
                if metadata:
                    stat = p.stat()
                    row.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
                rows.append(row)
    return rows


def counts(rows):
    c = Counter(r['label'] for r in rows)
    return {name: c[i] for i, name in enumerate(CANONICAL_LABELS)}


def inventory(cfg):
    root = Path(cfg['dataset_root'])
    if not root.is_dir():
        raise FileNotFoundError(f'Dataset directory does not exist: {root}')
    report = {}
    selected = root / cfg['dataset']
    targets = {str(selected.resolve()): (cfg.get('dataset_name', cfg['dataset']), selected)}
    for name in cfg['exclude_datasets']:
        ds = root / name
        targets.setdefault(str(ds.resolve()), (ds.name, ds))
    for display, ds in targets.values():
        if ds.is_dir():
            for split in sorted(ds.iterdir()):
                if split.is_dir():
                    print(f'Counting {display}/{split.name} ...', flush=True)
                    rows = scan_split(split, metadata=False)
                    if rows:
                        report[f'{display}/{split.name}'] = {
                            'n': len(rows), 'classes': counts(rows)}
    return report


def image_hash(row):
    try:
        data = Path(row['path']).read_bytes()
        raw = hashlib.sha256(data).hexdigest()
        with Image.open(row['path']) as im:
            rgb = im.convert('RGB')
            pixels = hashlib.sha256(
                str(rgb.size).encode('ascii') + rgb.tobytes()).hexdigest()
        return dict(row, sha256=raw, pixel_sha256=pixels, error='')
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        return dict(row, sha256='', pixel_sha256='', error=str(exc))


def hash_rows(rows, cache_path, workers, description):
    """Only the local SQLite cache is written. Source images are opened read-only."""
    db = sqlite3.connect(cache_path)
    db.execute('CREATE TABLE IF NOT EXISTS hashes '
               '(path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, '
               'raw TEXT, pixels TEXT, error TEXT)')
    cached = {r[0]: r[1:] for r in db.execute('SELECT * FROM hashes')}
    result, pending = [], []
    for row in rows:
        old = cached.get(row['path'])
        if old and old[:2] == (row['size'], row['mtime_ns']):
            result.append(dict(row, sha256=old[2], pixel_sha256=old[3], error=old[4]))
        else:
            pending.append(row)
    print(f'{description}: {len(rows)} images, {len(result)} cached, {len(pending)} to hash', flush=True)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(tqdm(pool.map(image_hash, pending), total=len(pending),
                                         desc=description)):
                result.append(row)
                db.execute('INSERT OR REPLACE INTO hashes VALUES (?, ?, ?, ?, ?, ?)',
                           (row['path'], row['size'], row['mtime_ns'], row['sha256'],
                            row['pixel_sha256'], row['error']))
                if i % 1000 == 0:
                    db.commit()
        db.commit()
    finally:
        db.close()
    return sorted(result, key=lambda r: r['path'])


def filter_records(splits, reference):
    """Exclude known base data, conflicts and repeats; test > val > train priority."""
    blocked = set()
    ref_errors = []
    for row in reference:
        blocked.add(('source', row['source']))
        if row.get('error'):
            ref_errors.append(row['path'])
        for field in ('sha256', 'pixel_sha256'):
            if row.get(field):
                blocked.add((field, row[field]))
    # Conflicting labels for the same bytes/pixels/source are all excluded.
    labels = defaultdict(set)
    for rows in splits.values():
        for row in rows:
            for field in ('source', 'sha256', 'pixel_sha256'):
                if row.get(field):
                    labels[(field, row[field])].add(row['label'])
    conflicts = {key for key, value in labels.items() if len(value) > 1}
    seen, clean, dropped = set(), {}, []
    for split in ('test', 'val', 'train'):
        clean[split] = []
        for row in splits[split]:
            keys = {(field, row[field]) for field in ('source', 'sha256', 'pixel_sha256')
                    if row.get(field)}
            reason = ('unreadable' if row.get('error') else
                      'base_dataset_overlap' if keys & blocked else
                      'label_conflict' if keys & conflicts else
                      'duplicate_or_shared_source' if keys & seen else '')
            if reason:
                dropped.append({'split': split, 'path': row['path'], 'reason': reason})
            else:
                seen.update(keys)
                clean[split].append(row)
    return clean, dropped, ref_errors


def prepare(cfg, out, smoke=False, per_class=8, hash_cache_path=None):
    out = local_output(out)
    ds = Path(cfg['dataset_root']) / cfg['dataset']
    print(f'Scanning fusion splits: {ds}', flush=True)
    splits = {split: scan_split(ds / split, metadata=not smoke) for split in ('train', 'val', 'test')}
    before = {k: {'n': len(v), 'classes': counts(v)} for k, v in splits.items()}
    if smoke:
        rng = random.Random(cfg['seed'])
        splits = {split: sorted(
            [r for label in range(7)
             for r in rng.sample([r for r in rows if r['label'] == label],
                                 min(per_class, sum(r['label'] == label for r in rows)))],
            key=lambda r: r['path']) for split, rows in splits.items()}
        for rows in splits.values():
            for row in rows:
                stat = Path(row['path']).stat()
                row.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    reference = []
    for name in cfg['exclude_datasets']:
        root = Path(cfg['dataset_root']) / name
        print(f'Scanning base-data exclusion names: {root}', flush=True)
        if not root.is_dir():
            raise FileNotFoundError(f'Base-data exclusion directory is missing: {root}')
        for split in sorted(root.iterdir()):
            if split.is_dir():
                reference.extend(scan_split(split, metadata=not smoke))
    # Formal runs require all reference images to be readable for content auditing.
    hash_cache_path = Path(hash_cache_path) if hash_cache_path else out / 'hashes.sqlite'
    local_output(hash_cache_path.parent)
    if not smoke:
        reference = hash_rows(reference, hash_cache_path, cfg['hash_workers'], 'base data audit')
    splits = {k: hash_rows(v, hash_cache_path, cfg['hash_workers'], k)
              for k, v in splits.items()}
    clean, dropped, ref_errors = filter_records(splits, reference)
    report = {'data_version': DATA_VERSION, 'dataset': str(ds), 'seed': cfg['seed'],
              'mode': 'smoke_source_names_only' if smoke else 'full_names_bytes_decoded_pixels',
              'before': before, 'after': {k: {'n': len(v), 'classes': counts(v)}
                                          for k, v in clean.items()},
              'reference_images': len(reference), 'unreadable_reference': ref_errors,
              'hash_cache_path': str(hash_cache_path.resolve()),
              'dropped_reasons': dict(Counter(r['reason'] for r in dropped)),
              'limitations': ['Different crops/re-encoding and unknown identities can escape these checks.',
                             'No claim that dataset provenance alone proves absence of base-training overlap.']}
    write_json(out / 'data_audit.json', report)
    write_json(out / 'excluded.json', dropped)
    if ref_errors:
        raise ValueError(f'{len(ref_errors)} unreadable reference images; see data_audit.json.')
    for split, rows in clean.items():
        if min(counts(rows).values()) < 2:
            raise ValueError(f'Insufficient class coverage after audit: {split}: {counts(rows)}')
        write_json(out / f'{split}.manifest.json', rows)
    print(json.dumps(report['after'], ensure_ascii=False, indent=2), flush=True)
    return clean
