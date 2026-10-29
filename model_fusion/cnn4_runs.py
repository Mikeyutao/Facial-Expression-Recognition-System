"""Timestamped experiments, immutable config snapshots and per-invocation logs."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import faulthandler
import os
import re
import shutil
import sqlite3
import sys
import traceback
from uuid import uuid4

from cnn4_data import local_output, write_json

LOCAL_TZ = timezone(timedelta(hours=8))


def now():
    return datetime.now(LOCAL_TZ)


def safe_name(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('_.') or 'dataset'


def process_running(pid):
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)  # query only
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: conservatively assume alive
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def dataset_name(cfg):
    return safe_name(cfg.get('dataset_name', cfg['dataset']))


def latest_path(base, cfg, smoke):
    return Path(base) / f"latest_{dataset_name(cfg)}{'_smoke' if smoke else ''}.json"


def latest_run(base, cfg, smoke):
    pointer = latest_path(base, cfg, smoke)
    if not pointer.is_file():
        raise FileNotFoundError('No run for this dataset/mode. Run --stage prepare or all first, '
                                'or pass --run-dir explicitly.')
    out = Path(json.loads(pointer.read_text(encoding='utf-8'))['run_dir']).resolve()
    if not out.is_dir():
        raise FileNotFoundError(f'Saved run directory is missing: {out}')
    return out


def new_run(base, cfg, smoke=False, stage='all'):
    base = local_output(base)
    suffix = '_smoke' if smoke else ''
    if stage in ('check', 'predict'):
        suffix += '_' + stage
    name = f"{now():%Y%m%d_%H%M%S_%f}_{dataset_name(cfg)}{suffix}"
    attempt = 0
    while True:
        out = base / (name if attempt == 0 else f'{name}_{uuid4().hex[:8]}')
        try:
            out.mkdir(exist_ok=False)
            return out
        except FileExistsError:
            attempt += 1
            continue


def clone_inputs(source, target):
    """Reuse audited features, but never copy an old trained head or test result."""
    source, target = Path(source), local_output(target)
    for name in ('data_audit.json', 'excluded.json', 'train.manifest.json',
                 'val.manifest.json', 'test.manifest.json'):
        p = source / name
        if p.is_file():
            shutil.copy2(p, target / name)
    pred = source / 'predictions'
    if pred.is_dir():
        dest = local_output(target / 'predictions')
        for p in pred.glob('*.npz'):
            if '.tmp.' not in p.name:
                shutil.copy2(p, dest / p.name)


def choose_run(cfg, stage, smoke=False, run_dir=None, explicit_meta=False):
    base = local_output(cfg['output_dir'])
    inherited = None
    if run_dir is not None:
        out = Path(run_dir).resolve()
        if not out.is_dir():
            raise FileNotFoundError(f'Run directory does not exist: {out}')
        local_output(out)
    elif stage in ('all', 'prepare', 'check') or (stage == 'predict' and explicit_meta):
        out = new_run(base, cfg, smoke, stage)
    else:
        out = latest_run(base, cfg, smoke)
    if stage in ('all', 'prepare', 'train') and (out / 'best_fusion.pth').is_file():
        inherited = out
        out = new_run(base, cfg, smoke, stage)
        if stage == 'train':
            clone_inputs(inherited, out)
    # Failed training must not overwrite its partial candidate histories either.
    elif stage in ('train', 'all') and (out / 'training_config.json').exists():
        inherited = out
        out = new_run(base, cfg, smoke, stage)
        if stage == 'train':
            clone_inputs(inherited, out)
    if stage not in ('check', 'predict', 'export'):
        write_json(latest_path(base, cfg, smoke), {
            'run_dir': str(out), 'dataset': cfg['dataset'], 'smoke': smoke,
            'updated_at': now().isoformat()})
    return out, inherited


def shared_cache(cfg):
    """Import legacy hashes through a read-only SQLite attachment, once per source."""
    cache = local_output(cfg['cache_dir'])
    path = cache / 'hashes.sqlite'
    db = sqlite3.connect(path.as_uri() + '?mode=rwc', uri=True, timeout=120)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS hashes '
                   '(path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, '
                   'raw TEXT, pixels TEXT, error TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS imports (source TEXT PRIMARY KEY, fingerprint TEXT)')
        db.commit()
        for old in (Path(cfg['output_dir']) / 'hashes.sqlite',
                    Path(cfg['output_dir']) / 'smoke' / 'hashes.sqlite'):
            if not old.is_file() or old.resolve() == path.resolve():
                continue
            stat = old.stat()
            fingerprint = f'{stat.st_size}:{stat.st_mtime_ns}'
            prior = db.execute('SELECT fingerprint FROM imports WHERE source=?', (str(old),)).fetchone()
            if prior and prior[0] == fingerprint:
                continue
            print(f'Reusing legacy hash cache (read-only): {old}', flush=True)
            db.execute('ATTACH DATABASE ? AS old_cache', (old.resolve().as_uri() + '?mode=ro',))
            try:
                db.execute('INSERT OR IGNORE INTO hashes (path,size,mtime,raw,pixels,error) '
                           'SELECT path,size,mtime,raw,pixels,error FROM old_cache.hashes')
                db.execute('INSERT OR REPLACE INTO imports VALUES (?,?)', (str(old), fingerprint))
                db.commit()
            finally:
                db.execute('DETACH DATABASE old_cache')
    finally:
        db.close()
    return path


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        # tqdm uses carriage returns; turn each refresh into a readable log line.
        self.log.write(text.replace('\r', '\n'))
        return len(text)

    def flush(self):
        self.console.flush()
        self.log.flush()

    def isatty(self):
        return self.console.isatty()

    @property
    def encoding(self):
        return getattr(self.console, 'encoding', 'utf-8')

    def fileno(self):
        return self.console.fileno()


@contextmanager
def run_session(out, cfg, args, device, config_path, inherited=None):
    out = local_output(out)
    logs = local_output(out / 'logs')
    stamp = f'{now():%Y%m%d_%H%M%S_%f}_{args.stage}'
    log_path = logs / f'{stamp}.log'
    info_path = out / 'run_info.json'
    info = json.loads(info_path.read_text(encoding='utf-8')) if info_path.exists() else {
        'run_id': out.name, 'dataset': cfg['dataset'], 'smoke': args.smoke,
        'created_at': now().isoformat(), 'invocations': []}
    for previous in info['invocations']:
        if previous['status'] == 'running':
            if process_running(previous['pid']):
                raise RuntimeError(f"Run is still in use by process {previous['pid']}: {out}")
            previous['status'] = 'aborted'
            previous['detected_at'] = now().isoformat()
            previous['error'] = 'Previous process ended before recording completion.'
    invocation = {'stage': args.stage, 'started_at': now().isoformat(), 'device': device,
                  'pid': os.getpid(), 'log': str(log_path.relative_to(out)),
                  'config': str(config_path),
                  'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  'status': 'running'}
    info['invocations'].append(invocation)
    info['status'] = 'running'
    if inherited:
        info['inputs_from_run'] = str(inherited)
    if not (out / 'config.snapshot.json').exists():
        shutil.copy2(config_path, out / 'config.snapshot.json')
        write_json(out / 'config.resolved.json', cfg)
    write_json(logs / f'{stamp}.config.json', cfg)
    write_json(info_path, info)
    with log_path.open('w', encoding='utf-8', buffering=1) as log:
        fault_was_enabled = faulthandler.is_enabled()
        faulthandler.enable(file=log, all_threads=True)
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f'Run: {out.name}', flush=True)
            print(f'Device: {device}; output: {out}', flush=True)
            print(f'Dataset: {Path(cfg["dataset_root"]) / cfg["dataset"]}', flush=True)
            print(f'Log: {log_path}', flush=True)
            try:
                yield
            except BaseException as exc:
                invocation['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
                invocation['error'] = f'{type(exc).__name__}: {exc}'
                info['status'] = invocation['status']
                traceback.print_exc()
                raise
            else:
                invocation['status'] = 'completed'
                info['status'] = {'all': 'completed', 'evaluate': 'completed',
                                  'train': 'trained', 'prepare': 'prepared',
                                  'extract': 'extracted', 'check': 'checked',
                                  'export': 'exported',
                                  'predict': 'predicted'}[args.stage]
                print(f'Finished {args.stage}: {out}', flush=True)
            finally:
                invocation['finished_at'] = now().isoformat()
                info['updated_at'] = invocation['finished_at']
                write_json(info_path, info)
                faulthandler.disable()
                if fault_was_enabled:
                    faulthandler.enable(file=sys.__stderr__, all_threads=True)
