"""Regression checks for leakage filtering, cache provenance and fusion export."""
import unittest
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from cnn4_data import filter_records, source_key, write_json, inventory
from cnn4_runtime import meta_probabilities, sha256_file
from cnn4_runs import choose_run, new_run, run_session, shared_cache
from run_cnn4 import cache_signature, extract, load_config, load_features, validate_run_dataset, select_final_candidate
from cnn4_export import (CNN4BalancedMLP, check_session_contract, cpu_session,
                          require_balanced_mlp, stable_softmax, write_onnx)
from cnn4_runtime import make_mlp


def row(path, label=0, raw=None, pixels=None):
    return {'path': path, 'label': label, 'source': source_key(path),
            'sha256': raw or path, 'pixel_sha256': pixels or path, 'error': ''}


class DataAuditTests(unittest.TestCase):
    def test_base_data_bytes_or_reencoded_pixels_are_excluded(self):
        ref = [row('base.jpg', raw='a', pixels='b')]
        splits = {'train': [row('renamed.jpg', raw='a'), row('reencoded.png', pixels='b')],
                  'val': [], 'test': []}
        clean, dropped, _ = filter_records(splits, ref)
        self.assertEqual(clean['train'], [])
        self.assertEqual([r['reason'] for r in dropped], ['base_dataset_overlap'] * 2)

    def test_duplicate_is_kept_only_in_test(self):
        splits = {s: [row(s + '.jpg', raw='same')] for s in ('train', 'val', 'test')}
        clean, _, _ = filter_records(splits, [])
        self.assertEqual([len(clean[s]) for s in ('train', 'val', 'test')], [0, 0, 1])

    def test_conflicting_labels_remove_all_copies(self):
        splits = {'train': [row('one.jpg', 0, raw='same')], 'val': [],
                  'test': [row('two.jpg', 1, raw='same')]}
        clean, dropped, _ = filter_records(splits, [])
        self.assertFalse(clean['train'] or clean['test'])
        self.assertEqual({r['reason'] for r in dropped}, {'label_conflict'})

    def test_source_photo_crops_cannot_cross_splits(self):
        splits = {'train': [row('100Exp0angry_actor_15.jpg')], 'val': [],
                  'test': [row('555Exp0angry_actor_15.jpg')]}
        clean, _, _ = filter_records(splits, [])
        self.assertEqual(len(clean['test']), 1)
        self.assertEqual(len(clean['train']), 0)

    def test_cache_signature_changes_with_model_order_or_weight(self):
        a, b = {'id': 'a', 'sha256': '1'}, {'id': 'b', 'sha256': '2'}
        key = cache_signature([a, b], [])
        self.assertNotEqual(key, cache_signature([b, a], []))
        self.assertNotEqual(key, cache_signature([dict(a, sha256='3'), b], []))


class FusionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = rng.dirichlet(np.ones(7), size=(350, 4)).reshape(-1, 28).astype(np.float32)
        self.y = np.tile(np.arange(7), 50)

    def test_logistic_regression_pth_is_numerically_equivalent(self):
        clf = LogisticRegression(max_iter=2000).fit(self.X, self.y)
        bundle = {'method': 'stack_lr', 'coef': torch.tensor(clf.coef_, dtype=torch.float32),
                  'intercept': torch.tensor(clf.intercept_, dtype=torch.float32)}
        np.testing.assert_allclose(meta_probabilities(bundle, self.X), clf.predict_proba(self.X), atol=1e-6)

    def test_weighted_average_preserves_model_order(self):
        bundle = {'method': 'weighted_avg', 'weights': torch.tensor([0., 0., 1., 0.])}
        np.testing.assert_allclose(meta_probabilities(bundle, self.X), self.X[:, 14:21], atol=1e-7)

    def test_final_selection_is_balanced_mlp_even_if_a_baseline_scores_higher(self):
        trials = [{'name': 'soft_vote', 'validation': {'macro_f1': 1.0}},
                  {'name': 'stack_mlp/balanced=True', 'validation': {'macro_f1': 0.5}}]
        self.assertEqual(select_final_candidate(trials), 1)

    def test_export_rejects_nonbalanced_or_nonmlp_heads(self):
        for method, balanced in [('stack_lr', True), ('stack_mlp', False)]:
            with self.assertRaisesRegex(ValueError, 'balanced MLP'):
                require_balanced_mlp({'method': method, 'hyperparameters': {'balanced': balanced},
                                      'models': [{}, {}, {}, {}]})


class RunManagementTests(unittest.TestCase):
    def setUp(self):
        parent = Path(__file__).resolve().parent / 'runs' / '_tests'
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent)
        self.root = Path(self.temp.name)
        self.cfg = {'dataset_root': str(self.root / 'data'), 'dataset': 'FER2013/images_by_split',
                    'dataset_name': 'FER2013', 'output_dir': str(self.root / 'experiments'),
                    'cache_dir': str(self.root / 'experiments' / '_cache'),
                    'exclude_datasets': [], 'batch_size': 2}
        self.config_path = self.root / 'config.json'
        write_json(self.config_path, self.cfg)

    def tearDown(self):
        self.temp.cleanup()

    def test_input_roots_are_relative_to_config_file(self):
        config_dir = self.root / 'configuration'
        config_dir.mkdir()
        path = config_dir / 'cnn4.json'
        write_json(path, dict(self.cfg, dataset_root='../data', weights_root='../weights'))
        cfg = load_config(path)
        self.assertEqual(Path(cfg['dataset_root']), (config_dir / '../data').resolve())
        self.assertEqual(Path(cfg['weights_root']), (config_dir / '../weights').resolve())
        self.assertEqual(cfg['output_dir'], self.cfg['output_dir'])

    def test_resolved_input_roots_survive_snapshot_relocation(self):
        cfg = dict(self.cfg, weights_root=str(self.root / 'weights'))
        write_json(self.config_path, cfg)
        resolved = load_config(self.config_path)
        snapshot = self.root / 'experiment' / 'config.resolved.json'
        write_json(snapshot, resolved)
        continued = load_config(snapshot)
        self.assertEqual(continued['dataset_root'], cfg['dataset_root'])
        self.assertEqual(continued['weights_root'], cfg['weights_root'])

    def test_timestamp_collision_does_not_overwrite(self):
        with patch('cnn4_runs.now', return_value=datetime(2026, 10, 27, tzinfo=timezone.utc)):
            a = new_run(self.cfg['output_dir'], self.cfg)
            b = new_run(self.cfg['output_dir'], self.cfg)
        self.assertNotEqual(a, b)
        self.assertIn('20261027_', a.name)
        self.assertTrue(a.name.endswith('_FER2013'))

    def test_all_always_gets_a_new_directory_and_stages_find_latest(self):
        a, _ = choose_run(self.cfg, 'all')
        b, _ = choose_run(self.cfg, 'all')
        continued, _ = choose_run(self.cfg, 'extract')
        self.assertNotEqual(a, b)
        self.assertEqual(continued, b)
        smoke, _ = choose_run(self.cfg, 'all', smoke=True)
        self.assertNotEqual(smoke, b)
        self.assertEqual(choose_run(self.cfg, 'evaluate')[0], b)

    def test_retraining_clones_inputs_without_old_models_or_results(self):
        a, _ = choose_run(self.cfg, 'all')
        (a / 'best_fusion.pth').write_bytes(b'original checkpoint')
        write_json(a / 'train.manifest.json', [])
        write_json(a / 'test_report.json', {'old': True})
        b, inherited = choose_run(self.cfg, 'train', run_dir=a)
        self.assertNotEqual(a, b)
        self.assertEqual(inherited, a)
        self.assertTrue((b / 'train.manifest.json').exists())
        self.assertFalse((b / 'best_fusion.pth').exists())
        self.assertFalse((b / 'test_report.json').exists())
        self.assertEqual((a / 'best_fusion.pth').read_bytes(), b'original checkpoint')

    def test_logs_capture_stdout_stderr_and_failure(self):
        out, _ = choose_run(self.cfg, 'all')
        with self.assertRaisesRegex(RuntimeError, 'test failure'):
            with run_session(out, self.cfg, SimpleNamespace(stage='all', smoke=False),
                             'cpu', self.config_path):
                print('stdout message')
                print('stderr message', file=sys.stderr)
                raise RuntimeError('test failure')
        info = json.loads((out / 'run_info.json').read_text(encoding='utf-8'))
        self.assertEqual(info['status'], 'failed')
        log = (out / info['invocations'][0]['log']).read_text(encoding='utf-8')
        self.assertIn('stdout message', log)
        self.assertIn('stderr message', log)
        self.assertIn('RuntimeError: test failure', log)
        self.assertEqual(json.loads((out / 'config.snapshot.json').read_text(encoding='utf-8')), self.cfg)

    def test_legacy_hash_import_is_read_only_and_reused(self):
        base = Path(self.cfg['output_dir'])
        base.mkdir(parents=True)
        old = base / 'hashes.sqlite'
        db = sqlite3.connect(old)
        try:
            db.execute('CREATE TABLE hashes (path TEXT PRIMARY KEY, size INTEGER, '
                       'mtime INTEGER, raw TEXT, pixels TEXT, error TEXT)')
            db.execute('INSERT INTO hashes VALUES (?,?,?,?,?,?)', ('old.png', 1, 2, 'raw', 'pixels', ''))
            db.commit()
        finally:
            db.close()
        before = sha256_file(old)
        new = shared_cache(self.cfg)
        shared_cache(self.cfg)
        db = sqlite3.connect(new)
        try:
            self.assertEqual(db.execute('SELECT count(*) FROM hashes').fetchone()[0], 1)
        finally:
            db.close()
        self.assertEqual(sha256_file(old), before)

    def test_abruptly_ended_run_is_recorded_before_continuation(self):
        out, _ = choose_run(self.cfg, 'all')
        write_json(out / 'run_info.json', {
            'invocations': [{'status': 'running', 'pid': 123456789}], 'status': 'running'})
        with patch('cnn4_runs.process_running', return_value=False):
            with run_session(out, self.cfg, SimpleNamespace(stage='prepare', smoke=False),
                             'cpu', self.config_path):
                pass
        info = json.loads((out / 'run_info.json').read_text(encoding='utf-8'))
        self.assertEqual(info['invocations'][0]['status'], 'aborted')
        self.assertEqual(info['status'], 'prepared')

    def test_nested_dataset_inventory_and_cross_dataset_guard(self):
        split = Path(self.cfg['dataset_root']) / self.cfg['dataset'] / 'train' / 'happy'
        split.mkdir(parents=True)
        (split / 'happy_000001.png').write_bytes(b'fixture')
        self.assertEqual(inventory(self.cfg)['FER2013/train']['n'], 1)
        out, _ = choose_run(self.cfg, 'all')
        write_json(out / 'data_audit.json', {'dataset': str(self.root / 'other_dataset')})
        with self.assertRaisesRegex(ValueError, 'config requests'):
            validate_run_dataset(self.cfg, out)

    def test_new_run_reuses_shared_logits_without_loading_models(self):
        data = self.root / 'image_files'
        data.mkdir()
        rows = []
        for i in range(7):
            p = data / f'{i}.png'
            p.write_bytes(b'fixture')
            stat = p.stat()
            rows.append({'path': str(p), 'label': i, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
        specs = [{'id': f'm{i}'} for i in range(4)]
        shared = Path(self.cfg['cache_dir']) / 'predictions'
        shared.mkdir(parents=True)
        for spec in specs:
            key = cache_signature([spec], rows)
            np.savez_compressed(shared / f'{spec["id"]}_{key}.npz', signature=key,
                                logits=np.zeros((7, 7), dtype=np.float32))
        for _ in range(2):
            out, _ = choose_run(self.cfg, 'all')
            write_json(out / 'train.manifest.json', rows)
            with patch('run_cnn4.TorchCNN', side_effect=AssertionError('Model should not load')):
                extract(self.cfg, out, specs, 'cpu', ['train'])
            X, y, _ = load_features(out, 'train', specs)
            self.assertEqual(X.shape, (7, 28))
            np.testing.assert_array_equal(y, np.arange(7))

    def test_export_does_not_change_the_latest_training_pointer(self):
        a, _ = choose_run(self.cfg, 'all')
        b, _ = choose_run(self.cfg, 'all')
        self.assertEqual(choose_run(self.cfg, 'export', run_dir=a)[0], a)
        self.assertEqual(choose_run(self.cfg, 'extract')[0], b)

    def test_full_image_onnx_exports_dynamic_batch_and_raw_logits(self):
        import onnx
        torch.manual_seed(42)
        backbones = [torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(1),
                                         torch.nn.Linear(3, 7)) for _ in range(4)]
        model = CNN4BalancedMLP(backbones, make_mlp())
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        x = torch.randn(2, 3, 224, 224)
        with torch.inference_mode():
            features = torch.cat([torch.softmax(net(x), 1) for net in backbones], 1)
            expected = model.head(features).numpy()
            np.testing.assert_allclose(model(x).numpy(), expected)
        output = self.root / 'toy.onnx'
        write_onnx(model, output)
        session = cpu_session(output)
        check_session_contract(session)
        for n in (1, 2):
            actual = session.run(['output'], {'input': x[:n].numpy()})[0]
            np.testing.assert_allclose(actual, expected[:n], atol=1e-6)
            self.assertFalse(np.allclose(actual.sum(1), 1))
            np.testing.assert_allclose(stable_softmax(actual).sum(1), 1, atol=1e-6)
        graph = onnx.load(output)
        self.assertFalse(any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer))
        properties = {p.key: p.value for p in graph.metadata_props}
        self.assertEqual(json.loads(properties['io_contract'])['output']['semantics'], 'raw_logits')


if __name__ == '__main__':
    unittest.main()
