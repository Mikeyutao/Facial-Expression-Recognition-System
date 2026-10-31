"""Export all four frozen CNNs + balanced MLP as one demo-compatible ONNX.

Input: float32 [N,3,224,224], RGB, already ImageNet-normalized by the demo.
Output: float32 [N,7] RAW logits; the demo applies the final softmax.
"""
import gc
import importlib.util
import inspect
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch import nn

from config import CANONICAL_LABELS, FINAL_CANDIDATE, IMAGENET_MEAN, IMAGENET_STD
from cnn4_data import PROJECT_ROOT, local_output, write_json
from cnn4_runs import new_run, now
from cnn4_runtime import (PREPROCESS_VERSION, TorchCNN, load_bundle, make_mlp,
                          meta_probabilities, preprocess_rgb, sha256_file)

OPSET_VERSION = 17


def require_balanced_mlp(bundle):
    if bundle['method'] != 'stack_mlp' or bundle.get('hyperparameters', {}).get('balanced') is not True:
        raise ValueError('Only a trained balanced MLP is a production export candidate. '
                         'Run the current training workflow; no head is converted/retrained here.')
    if len(bundle['models']) != 4:
        raise ValueError('Export requires exactly four frozen CNNs.')


class CNN4BalancedMLP(nn.Module):
    """Image-to-logits graph, NOT a 28-feature-only fusion head."""
    def __init__(self, backbones, head):
        super().__init__()
        if len(backbones) != 4:
            raise ValueError('Exactly four CNNs are required.')
        self.backbones = nn.ModuleList(backbones)
        self.head = head
        self.requires_grad_(False)
        self.eval()

    def forward(self, image):
        features = torch.cat([torch.softmax(net(image), dim=1) for net in self.backbones], dim=1)
        return self.head(features)  # No final softmax: the demo performs it once.


def build_export_model(bundle):
    require_balanced_mlp(bundle)
    backbones = []
    for spec in bundle['models']:
        if sha256_file(spec['path']) != spec['sha256']:
            raise ValueError(f'Base checkpoint changed: {spec["path"]}')
        print(f'Loading frozen CNN for export: {spec["id"]}', flush=True)
        wrapper = TorchCNN(spec, 'cpu')
        backbones.append(wrapper.net)
    head = make_mlp()
    head.load_state_dict(bundle['state_dict'], strict=True)
    return CNN4BalancedMLP(backbones, head)


def contract():
    return {
        'input': {'name': 'input', 'dtype': 'float32', 'shape': ['batch_size', 3, 224, 224],
                  'layout': 'NCHW', 'color': 'RGB', 'pixel_scale': 'divide uint8 by 255',
                  'mean': list(IMAGENET_MEAN), 'std': list(IMAGENET_STD),
                  'resize': 'OpenCV INTER_LINEAR; external to graph'},
        'output': {'name': 'output', 'dtype': 'float32', 'shape': ['batch_size', 7],
                   'semantics': 'raw_logits', 'labels': CANONICAL_LABELS,
                   'consumer': 'Apply softmax exactly once, outside the graph'},
        'contains': ['four CNN weights', 'per-CNN softmax', '28-feature concatenation', 'balanced MLP'],
        'does_not_contain': ['face detection', 'face alignment', 'input normalization', 'final softmax'],
        'demo': {'model_type': 'CNN', 'cnn_image_size': 224,
                 'emotion_labels': ','.join(CANONICAL_LABELS), 'integration_performed': False},
    }


def write_onnx(model, path, metadata=None):
    """Mirror the reference exporter, including the whole ensemble and dynamic batch."""
    import onnx
    path = Path(path)
    local_output(path.parent)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite ONNX: {path}')
    print(f'Exporting full CNN4 + balanced MLP graph; opset={OPSET_VERSION}', flush=True)
    export_args = {
        'export_params': True,
        'opset_version': OPSET_VERSION,
        'do_constant_folding': True,
        'input_names': ['input'],
        'output_names': ['output'],
        'dynamic_axes': {'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
        'training': torch.onnx.TrainingMode.EVAL,
        'verbose': False,
    }
    # PyTorch 2.6+ defaults to the dynamo exporter, which may externalize
    # parameters for large ensembles. The validated deployment artifact is a
    # single self-contained ONNX file, so retain the legacy exporter when the
    # installed PyTorch version exposes this option.
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
        export_args['dynamo'] = False
    torch.onnx.export(
        model.eval().cpu(), torch.zeros(1, 3, 224, 224), str(path), **export_args,
    )
    graph = onnx.load(str(path), load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer):
        raise ValueError('Expected self-contained ONNX, but external weight files were generated.')
    onnx.helper.set_model_props(graph, dict(metadata or {},
        io_contract=json.dumps(contract(), ensure_ascii=False),
        preprocess_version=PREPROCESS_VERSION, final_model=FINAL_CANDIDATE))
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))
    del graph
    gc.collect()


def cpu_session(path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def check_session_contract(session):
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].name != 'input' or inputs[0].type != 'tensor(float)':
        raise ValueError('ONNX must have one float32 input named input.')
    if inputs[0].shape[1:] != [3, 224, 224] or isinstance(inputs[0].shape[0], int):
        raise ValueError(f'Expected dynamic [N,3,224,224], got {inputs[0].shape}')
    if (len(outputs) != 1 or outputs[0].name != 'output' or outputs[0].type != 'tensor(float)'
            or outputs[0].shape[1:] != [7] or isinstance(outputs[0].shape[0], int)):
        raise ValueError('ONNX must have one dynamic [N,7] float32 logits output.')


def stable_softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def compare_case(model, session, x, name):
    start = time.perf_counter()
    actual = session.run(['output'], {'input': x})[0]
    seconds = time.perf_counter() - start
    with torch.inference_mode():
        expected = model(torch.from_numpy(x)).numpy()
    if actual.shape != (len(x), 7) or not np.isfinite(actual).all():
        raise ValueError(f'Invalid ONNX output for {name}: {actual.shape}')
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4,
                               err_msg=f'PyTorch/ONNX logits mismatch: {name}')
    ep, ap = stable_softmax(expected), stable_softmax(actual)
    np.testing.assert_allclose(ap, ep, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(ap.argmax(1), ep.argmax(1))
    result = {'case': name, 'batch': len(x), 'max_logit_abs_error': float(np.abs(actual - expected).max()),
              'max_probability_abs_error': float(np.abs(ap - ep).max()),
              'argmax_agreement': True, 'onnx_seconds': seconds}
    print(f'Parity OK: {name}; max logits error={result["max_logit_abs_error"]:.8f}', flush=True)
    return result


def validation_faces(run):
    rows = json.loads((run / 'val.manifest.json').read_text(encoding='utf-8'))
    # One real validation face per class, without predictions or test labels.
    chosen = [next(r for r in rows if r['label'] == i) for i in range(7)]
    x = torch.stack([preprocess_rgb(r['path']) for r in chosen]).numpy()
    return chosen, x


def verify_demo_backend(model, session, face_path):
    """Call the real backend CNN function without importing/launching the UI."""
    from types import SimpleNamespace
    backend = PROJECT_ROOT / 'demo' / 'combined' / 'backend' / 'expression_recognition.py'
    module_spec = importlib.util.spec_from_file_location('cnn4_demo_contract_check', backend)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    with Image.open(face_path) as image:
        rgb = np.asarray(image.convert('RGB'))
    face_bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    args = SimpleNamespace(cnn_image_size=224, emotion_labels=','.join(CANONICAL_LABELS))
    result = module.predict_expression(face_bgr, {'session': session, 'input_name': 'input'}, 'CNN', args)
    with torch.inference_mode():
        expected = torch.softmax(model(preprocess_rgb(rgb).unsqueeze(0)), 1).numpy()[0]
    actual = np.array([result['all_scores'][label] for label in CANONICAL_LABELS])
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    if result['top_class'] != CANONICAL_LABELS[int(expected.argmax())]:
        raise ValueError('Demo label order is incompatible.')
    print(f'Actual demo backend contract OK: {result["top_class"]}', flush=True)
    return {'backend': str(backend), 'backend_sha256': sha256_file(backend),
            'called': 'predict_expression(..., model_type=CNN)',
            'max_probability_abs_error': float(np.abs(actual - expected).max()),
            'top_class': result['top_class'], 'probability_sum': float(actual.sum()),
            'frontend_modified': False}


def verify_cuda(path, reference, x):
    """Record real CUDA activation, never describe silent CPU fallback as GPU."""
    import onnxruntime as ort
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        return {'status': 'unavailable', 'reason': 'ORT CUDAExecutionProvider is not installed.'}
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        session = ort.InferenceSession(str(path), sess_options=options,
                                       providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        if 'CUDAExecutionProvider' not in session.get_providers():
            return {'status': 'unavailable', 'providers': session.get_providers(),
                    'reason': 'ORT could not activate CUDA; check CUDA/cuDNN DLL compatibility.'}
        result = compare_case(reference, session, x, 'cuda_real_faces_batch2')
        return {'status': 'passed', 'providers': session.get_providers(), 'parity': result}
    except Exception as exc:
        return {'status': 'failed', 'reason': f'{type(exc).__name__}: {exc}'}


def export_run(run_dir, device='cpu'):
    import onnx
    import onnxruntime as ort
    run = Path(run_dir).resolve(strict=True)
    info_path = run / 'run_info.json'
    if info_path.exists() and json.loads(info_path.read_text(encoding='utf-8')).get('smoke'):
        raise ValueError('Smoke heads are not production models; export a full training run.')
    source = run / 'best_fusion.pth'
    bundle = load_bundle(source)
    require_balanced_mlp(bundle)
    output = new_run(run / 'exports', {'dataset': 'balanced_mlp'})
    partial, final = output / 'best_model.pending.onnx', output / 'best_model.onnx'
    report_path = output / 'export_report.json'
    report = {'status': 'running', 'started_at': now().isoformat(), 'run_id': run.name,
              'source_bundle': str(source), 'source_sha256': sha256_file(source),
              'final_model': FINAL_CANDIDATE, 'dataset': bundle.get('dataset'),
              'opset': OPSET_VERSION, 'contract': contract(),
              'versions': {'torch': str(torch.__version__), 'onnx': onnx.__version__,
                           'onnxruntime': ort.__version__}}
    write_json(report_path, report)
    try:
        model = build_export_model(bundle)
        write_onnx(model, partial, {'source_run': run.name, 'source_sha256': report['source_sha256']})
        session = cpu_session(partial)
        check_session_contract(session)
        rng = np.random.default_rng(42)
        cases = [compare_case(model, session, rng.normal(size=(n, 3, 224, 224)).astype(np.float32),
                              f'cpu_random_batch{n}') for n in (1, 2)]
        rows, x = validation_faces(run)
        cases.append(compare_case(model, session, x[:1], 'cpu_real_face_batch1'))
        cases.append(compare_case(model, session, x[:2], 'cpu_real_faces_batch2'))
        cases.append(compare_case(model, session, x, 'cpu_real_faces_batch7'))
        with torch.inference_mode():
            features = torch.cat([torch.softmax(net(torch.from_numpy(x)), 1)
                                  for net in model.backbones], 1).numpy()
        np.testing.assert_allclose(stable_softmax(session.run(['output'], {'input': x})[0]),
                                   meta_probabilities(bundle, features), atol=1e-4, rtol=1e-4)
        report['cpu_verification'] = {'status': 'passed', 'providers': session.get_providers(), 'cases': cases}
        report['demo_verification'] = verify_demo_backend(model, session, rows[0]['path'])
        del session
        gc.collect()
        report['cuda_verification'] = verify_cuda(partial, model, x[:2]) if device == 'cuda' else {
            'status': 'not_requested'}
        if report['cuda_verification']['status'] == 'failed':
            raise RuntimeError(f'CUDA ONNX parity failed: {report["cuda_verification"]["reason"]}')
        partial.replace(final)
        report.update(status='passed', finished_at=now().isoformat(), onnx_file=str(final),
                      onnx_sha256=sha256_file(final), size_bytes=final.stat().st_size,
                      self_contained=True)
        write_json(report_path, report)
        write_json(output / 'model_contract.json', contract())
        write_json(run / 'latest_export.json', {'onnx_file': str(final), 'report': str(report_path),
                   'source_sha256': report['source_sha256'], 'exported_at': report['finished_at']})
        print(f'Verified ONNX: {final}', flush=True)
        print(f'Export report: {report_path}', flush=True)
        print(f'ONNX CUDA verification: {report["cuda_verification"]["status"]}', flush=True)
        if report['cuda_verification']['status'] == 'unavailable':
            print('WARNING: CPU/demo verification passed, but ONNX CUDA is unavailable. '
                  'PyTorch CUDA availability does not guarantee ORT CUDA/cuDNN compatibility.', flush=True)
        return report
    except BaseException as exc:
        report.update(status='failed', finished_at=now().isoformat(), error=f'{type(exc).__name__}: {exc}')
        write_json(report_path, report)
        raise
