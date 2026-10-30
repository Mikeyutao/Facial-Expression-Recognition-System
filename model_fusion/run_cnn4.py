"""One entry point: check -> audit -> cached CNN inference -> fusion -> held-out test."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import torch
from tqdm import tqdm

from config import CANONICAL_LABELS, FINAL_CANDIDATE
from cnn4_data import inventory, local_output, prepare, write_json
from cnn4_runtime import (FORMAT, PREPROCESS_VERSION, CNN4Predictor, TorchCNN,
                          load_bundle, make_mlp, meta_probabilities, preprocess_rgb,
                          resolve_specs, sha256_file)
from cnn4_runs import choose_run, run_session, shared_cache, safe_name

HERE = Path(__file__).resolve().parent


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_config(path):
    cfg = read_json(path)
    for key in ('dataset_root', 'weights_root'):
        cfg[key] = str((Path(path).resolve().parent / cfg[key]).resolve())
    cfg['output_dir'] = str((HERE / cfg['output_dir']).resolve())
    cfg['cache_dir'] = str((HERE / cfg.get('cache_dir', str(Path(cfg['output_dir']) / '_cache'))).resolve())
    return cfg


def choose_device(requested):
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available; use --device cpu or repair the PyTorch environment.')
    return requested


def metric(y, p):
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                                 recall_score, classification_report)
    pred = p.argmax(1)
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, labels=list(range(7)), average='macro', zero_division=0)),
            'macro_recall': float(recall_score(y, pred, labels=list(range(7)), average='macro', zero_division=0)),
            'nll': float(log_loss(y, p, labels=list(range(7)))),
            'confusion': confusion_matrix(y, pred, labels=list(range(7))).tolist(),
            'per_class': classification_report(y, pred, labels=list(range(7)),
                                                target_names=CANONICAL_LABELS,
                                                output_dict=True, zero_division=0)}


def show_metric(name, value):
    print(f"{name:32s} acc={value['accuracy']:.4f} macro-F1={value['macro_f1']:.4f} "
          f"macro-recall={value['macro_recall']:.4f}", flush=True)


def check(cfg, out, device, specs):
    import timm
    import sklearn
    inv = inventory(cfg)
    report = {'python': platform.python_version(), 'torch': str(torch.__version__),
              'timm': timm.__version__, 'sklearn': sklearn.__version__,
              'device': device,
              'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
              'models': specs, 'datasets': inv}
    write_json(out / 'inventory.json', report)
    for spec in specs:
        print(f"{spec['id']:12s} {spec['backbone']:24s} {spec['path']}", flush=True)
    for name, row in inv.items():
        print(f"{name:40s} {row['n']:8d}", flush=True)
    # A real batched forward catches architecture/state_dict/label-width mismatches.
    x = torch.zeros(2, 3, 224, 224)
    for spec in specs:
        model = TorchCNN(spec, device)
        z = model.predict_tensor(x)
        if not np.isfinite(z).all() or z.shape != (2, 7):
            raise ValueError(f"Invalid batched model output: {spec['id']}")
        print(f"Validated {spec['id']}: batch=2, logits={z.shape}", flush=True)
        model.close()
    return report


def cache_valid(path, key, n):
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as old:
            return (str(old['signature']) == key and old['logits'].shape == (n, 7)
                    and np.isfinite(old['logits']).all())
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return False


def copy_cache(source, target):
    local_output(target.parent)
    temp = target.with_suffix(f'.{uuid4().hex}.tmp.npz')
    shutil.copy2(source, temp)
    temp.replace(target)


class ManifestDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return preprocess_rgb(self.rows[index]['path'])


def cache_signature(specs, rows):
    return signature({'models': specs, 'rows': rows, 'preprocess': PREPROCESS_VERSION})


def extract(cfg, out, specs, device, splits, workers=0):
    cache_dir = local_output(out / 'predictions')
    shared = local_output(Path(cfg.get('cache_dir', cfg['output_dir'])) / 'predictions')
    manifests = {s: read_json(out / f'{s}.manifest.json') for s in splits}
    for rows in manifests.values():
        for row in rows:
            stat = Path(row['path']).stat()
            if (stat.st_size, stat.st_mtime_ns) != (row['size'], row['mtime_ns']):
                raise ValueError(f"Image changed since data audit; rerun prepare: {row['path']}")
    # One base model at a time; the 6GB laptop GPU does not need all four resident.
    for spec in specs:
        model = None
        try:
            for split, rows in manifests.items():
                path = cache_dir / f'{split}.{spec["id"]}.npz'
                key = cache_signature([spec], rows)
                shared_path = shared / f'{spec["id"]}_{key}.npz'
                if cache_valid(path, key, len(rows)):
                    print(f'Run cache hit: {path.name}', flush=True)
                    if not cache_valid(shared_path, key, len(rows)):
                        copy_cache(path, shared_path)
                    continue
                candidates = [shared_path,
                              Path(cfg['output_dir']) / 'predictions' / path.name,
                              Path(cfg['output_dir']) / 'smoke' / 'predictions' / path.name]
                hit = next((p for p in candidates if cache_valid(p, key, len(rows))), None)
                if hit:
                    copy_cache(hit, path)
                    if hit != shared_path:
                        copy_cache(hit, shared_path)
                    print(f'Shared cache hit: {path.name}', flush=True)
                    continue
                if model is None:
                    model = TorchCNN(spec, device)
                loader = torch.utils.data.DataLoader(
                    ManifestDataset(rows), batch_size=cfg['batch_size'], shuffle=False,
                    num_workers=workers, pin_memory=device == 'cuda')
                logits = np.empty((len(rows), 7), np.float32)
                start = 0
                for x in tqdm(loader, desc=f'{split}/{spec["id"]}'):
                    z = model.predict_tensor(x)
                    if not np.isfinite(z).all():
                        raise ValueError('Non-finite base logits.')
                    logits[start:start + len(z)] = z
                    start += len(z)
                temp = path.with_suffix('.tmp.npz')
                np.savez_compressed(temp, signature=key, logits=logits)
                temp.replace(path)
                copy_cache(path, shared_path)
        finally:
            if model is not None:
                model.close()
    for split, rows in manifests.items():
        ids = [s['id'] for s in specs]
        blocks = []
        for spec in specs:
            with np.load(cache_dir / f'{split}.{spec["id"]}.npz', allow_pickle=False) as d:
                z = d['logits']
                z = z - z.max(1, keepdims=True)
                p = np.exp(z)
                blocks.append(p / p.sum(1, keepdims=True))
        temp = cache_dir / f'{split}.tmp.npz'
        np.savez_compressed(temp, X=np.concatenate(blocks, 1),
                            y=np.array([r['label'] for r in rows], np.int64),
                            ids=np.array(ids), paths=np.array([r['path'] for r in rows]),
                            signature=cache_signature(specs, rows))
        temp.replace(cache_dir / f'{split}.npz')


def load_features(out, split, specs):
    rows = read_json(out / f'{split}.manifest.json')
    with np.load(out / 'predictions' / f'{split}.npz', allow_pickle=False) as d:
        if str(d['signature']) != cache_signature(specs, rows):
            raise ValueError('Stale cache/model/manifest; rerun extract.')
        X, y = d['X'], d['y']
        if (X.shape != (len(y), 28) or not np.isfinite(X).all() or
                np.any(X < 0) or not np.allclose(X.reshape(-1, 4, 7).sum(2), 1, atol=1e-5)):
            raise ValueError('Invalid probability features.')
        if not np.array_equal(np.unique(y), np.arange(7)):
            raise ValueError(f'Every split must contain all seven classes: {split}')
        return X, y, str(d['signature'])


def fit_mlp(X, y, Xv, yv, seed, device, balanced):
    from sklearn.utils.class_weight import compute_sample_weight
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_mlp().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt, yt = torch.from_numpy(X).to(device), torch.from_numpy(y).to(device)
    Xvt = torch.from_numpy(Xv).to(device)
    w = compute_sample_weight('balanced' if balanced else None, y).astype(np.float32)
    wt = torch.from_numpy(w).to(device)
    best, best_state, stale = -1., None, 0
    history = []
    for epoch in range(100):
        net.train()
        indices = rng.permutation(len(y))
        total_loss = torch.zeros((), device=device)
        for start in range(0, len(y), 256):
            b = torch.as_tensor(indices[start:start + 256], device=device)
            loss = (torch.nn.functional.cross_entropy(net(Xt[b]), yt[b], reduction='none') * wt[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.detach() * len(b)
        net.eval()
        with torch.inference_mode():
            p = torch.softmax(net(Xvt), 1).cpu().numpy()
        value = metric(yv, p)
        score = value['macro_f1']
        step = {'epoch': epoch + 1, 'train_loss': float(total_loss.cpu()) / len(y),
                'val_accuracy': value['accuracy'], 'val_macro_f1': score}
        history.append(step)
        print(f"MLP balanced={balanced} epoch={epoch+1:03d} "
              f"train_loss={step['train_loss']:.5f} val_acc={value['accuracy']:.4f} "
              f"val_macro_f1={score:.4f}", flush=True)
        if score > best + 1e-5:
            best, stale = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= 12:
                break
    return {'method': 'stack_mlp', 'state_dict': best_state,
            'training_history': history,
            'hyperparameters': {'hidden': 32, 'balanced': balanced, 'epochs_run': epoch + 1}}


def select_final_candidate(trials):
    """Baselines are comparisons; production always uses the balanced MLP."""
    return next(i for i, trial in enumerate(trials) if trial['name'] == FINAL_CANDIDATE)


def train(cfg, out, specs, device):
    import sklearn
    from scipy.optimize import minimize
    from sklearn.linear_model import LogisticRegression
    from sklearn.utils.class_weight import compute_sample_weight
    X, y, train_sig = load_features(out, 'train', specs)
    Xv, yv, val_sig = load_features(out, 'val', specs)
    if cfg.get('final_model', FINAL_CANDIDATE) != FINAL_CANDIDATE:
        raise ValueError(f'The supported final model is {FINAL_CANDIDATE}')
    write_json(out / 'training_config.json', dict(cfg, device=device, final_model=FINAL_CANDIDATE))
    candidate_dir = local_output(out / 'candidates')
    common = {'format': FORMAT, 'labels': CANONICAL_LABELS, 'ids': [s['id'] for s in specs],
              'models': specs, 'preprocess_version': PREPROCESS_VERSION, 'feature': 'probs',
              'train_signature': train_sig, 'val_signature': val_sig, 'seed': cfg['seed'],
              'versions': {'torch': str(torch.__version__), 'sklearn': sklearn.__version__},
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'run_id': out.name, 'dataset': cfg['dataset']}
    trials, bundles = [], []

    def add(name, payload):
        payload = dict(payload)
        history = payload.pop('training_history', None)
        history_file = None
        if history is not None:
            history_file = f'histories/{safe_name(name)}.json'
            write_json(out / history_file, history)
        bundle = dict(common, **payload)
        value = metric(yv, meta_probabilities(bundle, Xv))
        candidate_file = candidate_dir / f'{safe_name(name)}.pth'
        torch.save(bundle, candidate_file)
        trials.append({'name': name, 'method': bundle['method'], 'validation': value,
                       'hyperparameters': payload.get('hyperparameters', {}),
                       'model_file': str(candidate_file.relative_to(out)),
                       'history_file': history_file})
        bundles.append(bundle)
        show_metric(name, value)

    baselines = {}
    for i, spec in enumerate(specs):
        baselines[spec['id']] = metric(yv, Xv[:, i * 7:(i + 1) * 7])
        show_metric('base/' + spec['id'], baselines[spec['id']])
    add('soft_vote', {'method': 'soft_vote', 'weights': torch.ones(4) / 4})
    for balanced in (False, True):
        sample_weights = compute_sample_weight('balanced' if balanced else None, y)
        grid = X.reshape(-1, 4, 7)

        def nll(w):
            p = np.einsum('m,nmc->nc', w, grid)
            return float(np.average(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)),
                                    weights=sample_weights))

        fit = minimize(nll, np.ones(4) / 4, method='SLSQP', bounds=[(0, 1)] * 4,
                       constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1},
                       options={'maxiter': 500, 'ftol': 1e-10})
        if not fit.success:
            raise RuntimeError(f'Weighted average optimization failed: {fit.message}')
        weights = np.maximum(fit.x, 0)
        weights /= weights.sum()
        add(f'weighted_avg/balanced={balanced}',
            {'method': 'weighted_avg', 'weights': torch.tensor(weights, dtype=torch.float32),
             'hyperparameters': {'balanced': balanced}})
        for C in cfg['lr_C']:
            clf = LogisticRegression(C=C, class_weight='balanced' if balanced else None,
                                     solver='lbfgs', max_iter=3000, random_state=cfg['seed'])
            clf.fit(X, y)
            payload = {'method': 'stack_lr',
                       'coef': torch.tensor(clf.coef_, dtype=torch.float32),
                       'intercept': torch.tensor(clf.intercept_, dtype=torch.float32),
                       'hyperparameters': {'C': C, 'class_weight': 'balanced' if balanced else None}}
            bundle = dict(common, **payload)
            if not np.allclose(meta_probabilities(bundle, Xv[:32]), clf.predict_proba(Xv[:32]), atol=1e-6):
                raise ValueError('sklearn -> .pth export parity failed.')
            add(f'stack_lr/C={C}/balanced={balanced}', payload)
        add(f'stack_mlp/balanced={balanced}', fit_mlp(X, y, Xv, yv, cfg['seed'], device, balanced))
    ranking = sorted(range(len(trials)), key=lambda i: (
        trials[i]['validation']['macro_f1'], trials[i]['validation']['accuracy']), reverse=True)
    best = select_final_candidate(trials)
    lr_best = next(i for i in ranking if trials[i]['method'] == 'stack_lr')
    torch.save(bundles[lr_best], out / 'stack_lr.pth')
    torch.save(bundles[best], out / 'best_fusion.pth')
    report = {'selection_metric': 'fixed balanced MLP; MLP epoch selected by validation macro_f1',
              'selected': trials[best]['name'], 'base_validation': baselines,
              'comparison_best': trials[ranking[0]]['name'],
              'trials': trials, 'test_used_for_selection': False,
              'train_signature': train_sig, 'val_signature': val_sig}
    write_json(out / 'validation_report.json', report)
    print(f"Final model: {report['selected']} (best epoch on validation macro-F1)", flush=True)
    print(f"Best comparison on validation: {report['comparison_best']}", flush=True)
    return report


def environment_report(device):
    from importlib.metadata import PackageNotFoundError, version
    packages = {}
    for name in ('torch', 'torchvision', 'timm', 'numpy', 'Pillow', 'opencv-python',
                 'scikit-learn', 'scipy', 'matplotlib', 'tqdm'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': packages, 'device': device, 'torch_cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None}


def validate_run_dataset(cfg, out):
    audit = out / 'data_audit.json'
    if audit.exists():
        expected = (Path(cfg['dataset_root']) / cfg['dataset']).resolve()
        actual = Path(read_json(audit)['dataset']).resolve()
        if expected != actual:
            raise ValueError(f'Run contains {actual}, but config requests {expected}. '
                             'Use the correct --run-dir/config or start --stage all.')


def evaluate(out, specs):
    bundle = load_bundle(out / 'best_fusion.pth')
    for split in ('train', 'val'):
        rows = read_json(out / f'{split}.manifest.json')
        if bundle[f'{split}_signature'] != cache_signature(specs, rows):
            raise ValueError('Fusion model and audited training/validation data do not match.')
    X, y, test_sig = load_features(out, 'test', specs)
    key = signature({'bundle': sha256_file(out / 'best_fusion.pth'), 'test': test_sig})
    report_path = out / 'test_report.json'
    if report_path.is_file() and read_json(report_path).get('evaluation_signature') == key:
        print(f'Test already evaluated for this frozen model: {report_path}', flush=True)
        return read_json(report_path)
    result = metric(y, meta_probabilities(bundle, X))
    base = {s['id']: metric(y, X[:, i * 7:(i + 1) * 7]) for i, s in enumerate(specs)}
    for name, value in base.items():
        show_metric('test/base/' + name, value)
    show_metric('test/selected/' + bundle['method'], result)
    report = {'evaluation_signature': key, 'method': bundle['method'], 'n': len(y),
              'selected_fusion': result, 'base_models': base,
              'macro_f1_gain_over_best_base': result['macro_f1'] - max(v['macro_f1'] for v in base.values()),
              'note': 'Final held-out evaluation. Do not use these labels to retune the model.'}
    write_json(report_path, report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(np.array(result['confusion']), display_labels=CANONICAL_LABELS).plot(
        ax=ax, xticks_rotation=45, cmap='Blues', colorbar=False)
    fig.tight_layout()
    fig.savefig(out / 'test_confusion.png', dpi=150)
    plt.close(fig)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=None,
                        help='Defaults to cnn4_config.json; an explicit --run-dir uses its saved config')
    parser.add_argument('--stage', choices=['check', 'prepare', 'extract', 'train', 'evaluate', 'export', 'all', 'predict'], default='all')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--smoke', action='store_true', help='Separate tiny pipeline test; not a formal experiment')
    parser.add_argument('--per-class', type=int, default=None, help='Smoke samples per class per split (default 8)')
    parser.add_argument('--run-dir', type=Path, help='Existing experiment for staged continuation/evaluation')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int, default=0, help='DataLoader workers; 0 is Windows-safe')
    parser.add_argument('--splits', nargs='+', choices=['train', 'val', 'test'], default=['train', 'val', 'test'])
    parser.add_argument('--skip-export', action='store_true', help='Do not automatically export ONNX after a full run')
    parser.add_argument('--meta', type=Path, help='Fusion .pth for --stage predict')
    parser.add_argument('--image', type=Path, help='Cropped face image for --stage predict')
    args = parser.parse_args()
    config_path = args.config
    if config_path is None and args.run_dir is not None:
        saved = args.run_dir / 'config.resolved.json'
        if saved.is_file():
            config_path = saved
    config_path = (config_path or HERE / 'cnn4_config.json').resolve(strict=True)
    cfg = load_config(config_path)
    if args.run_dir is not None and not args.smoke:
        info = args.run_dir / 'run_info.json'
        if info.exists():
            args.smoke = bool(read_json(info).get('smoke', False))
    args.per_class = args.per_class if args.per_class is not None else cfg.get('_per_class', 8)
    cfg['_per_class'] = args.per_class
    if args.batch_size:
        cfg['batch_size'] = args.batch_size
    if cfg['batch_size'] < 1 or args.per_class < 2 or args.workers < 0:
        parser.error('batch-size >= 1, per-class >= 2 and workers >= 0 are required')
    torch.set_num_threads(cfg['torch_threads'])
    torch.manual_seed(cfg['seed'])
    device = choose_device(args.device)
    out, inherited = choose_run(cfg, args.stage, args.smoke, args.run_dir,
                                explicit_meta=args.meta is not None)
    with run_session(out, cfg, args, device, config_path, inherited):
        write_json(out / 'environment.json', environment_report(device))
        if args.stage == 'predict':
            if args.image is None:
                raise ValueError('--image is required for predict')
            predictor = CNN4Predictor(args.meta or out / 'best_fusion.pth', device)
            p = predictor.predict(args.image)
            print(dict(zip(CANONICAL_LABELS, map(float, p))))
            print('Prediction:', CANONICAL_LABELS[int(p.argmax())])
            return
        if args.stage == 'export':
            from cnn4_export import export_run
            export_run(out, device=device)
            return
        if args.stage not in ('prepare', 'all', 'check'):
            validate_run_dataset(cfg, out)
        specs = resolve_specs(cfg)
        write_json(out / 'models.json', specs)
        if args.stage == 'check':
            check(cfg, out, device, specs)
        if args.stage in ('prepare', 'all'):
            cache_path = shared_cache(cfg)
            prepare(cfg, out, args.smoke, args.per_class, hash_cache_path=cache_path)
        if args.stage == 'extract':
            extract(cfg, out, specs, device, args.splits, args.workers)
        if args.stage == 'all':
            extract(cfg, out, specs, device, ['train', 'val'], args.workers)
        if args.stage in ('train', 'all'):
            train(cfg, out, specs, device)
        if args.stage == 'all':
            extract(cfg, out, specs, device, ['test'], args.workers)
        if args.stage in ('evaluate', 'all'):
            evaluate(out, specs)
        if args.stage == 'all' and not args.smoke and not args.skip_export:
            from cnn4_export import export_run
            export_run(out, device=device)


if __name__ == '__main__':
    main()
