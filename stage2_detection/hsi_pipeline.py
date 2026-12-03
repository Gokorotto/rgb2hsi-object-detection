"""Fail-closed, versioned RGB -> 31-band synthesis. No training or fallback."""
import hashlib
import json
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from spectral_model import Restormer

SCHEMA = 'rgbtohsi.strict.v1'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json_new(path, value):
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def voc_splits(root):
    root = Path(root)
    splits = {}
    for split in ('train', 'val'):
        p = root / 'ImageSets/Main' / (split + '.txt')
        ids = [line.strip() for line in p.read_text().splitlines() if line.strip()]
        if not ids or len(ids) != len(set(ids)) or any(Path(i).name != i or '/' in i or '\\' in i for i in ids):
            raise ValueError(f'Empty/duplicate/invalid IDs: {p}')
        splits[split] = ids
    if set(splits['train']) & set(splits['val']):
        raise ValueError('Train/val overlap')
    return splits


def load_model(checkpoint, device='cpu'):
    raw = torch.load(checkpoint, map_location='cpu', weights_only=True)
    sd = raw
    if isinstance(raw, dict):
        for key in ('model_state_dict', 'state_dict', 'model'):
            if key in raw:
                sd = raw[key]
                break
    if not isinstance(sd, dict) or not sd or not all(isinstance(v, torch.Tensor) for v in sd.values()):
        raise ValueError('Expected a tensor state_dict, not an executable model object')
    if all(k.startswith('module.') for k in sd):
        sd = {k[7:]: v for k, v in sd.items()}
    dim, in_ch = sd['embed.weight'].shape[:2]
    out_ch = sd['out_conv.weight'].shape[0]
    indices = sorted({int(k.split('.')[1]) for k in sd if k.startswith('blocks.')})
    if in_ch != 3 or out_ch != 31 or indices != list(range(len(indices))) or not indices:
        raise ValueError('Only the contiguous-block project 3 -> 31 Restormer is supported')
    heads = sd['blocks.0.attn.temperature'].shape[0]
    hidden2 = sd['blocks.0.ffn.project_in.weight'].shape[0]
    if dim % heads or hidden2 % 2:
        raise ValueError('Invalid head/FFN dimensions')
    # Integer hidden width comes from the checkpoint, not a guessed multiplier.
    config = dict(in_ch=in_ch, out_ch=out_ch, dim=dim, num_blocks=len(indices),
                  num_heads=heads, expansion_factor=(hidden2 // 2 + 0.25) / dim)
    model = Restormer(**config)
    model.load_state_dict(sd, strict=True)
    if not all(torch.isfinite(v).all().item() for v in sd.values() if v.is_floating_point()):
        raise ValueError('Checkpoint contains NaN/Inf')
    model = model.to(device).eval()
    metadata = dict(schema=SCHEMA, checkpoint_sha256=sha256(checkpoint), architecture=config,
                    model_source_sha256=sha256(Path(__file__).with_name('spectral_model.py')),
                    pipeline_source_sha256=sha256(__file__),
                    preprocessing='PIL RGB uint8 / 255; CHW; original resolution',
                    inference='eval; float32; autocast disabled; no tiling; no clamp',
                    storage='float16 CHW 31; range [0,1]', torch=str(torch.__version__),
                    numpy=np.__version__, python=platform.python_version(), device=str(device))
    return model, metadata


def validate_tensor(tensor, hw=None):
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or tensor.shape[0] != 31:
        raise ValueError('Expected [31,H,W] tensor')
    if tensor.dtype not in (torch.float16, torch.float32, torch.uint8):
        raise ValueError(f'Unexpected dtype: {tensor.dtype}')
    if hw is not None and tuple(tensor.shape[1:]) != tuple(hw):
        raise ValueError(f'Spatial mismatch: {tuple(tensor.shape)} versus {hw}')
    if tensor.dtype != torch.uint8:
        if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
            raise ValueError('Nonfinite/out-of-range HSI')
    return tensor


def predict(model, rgb_path, device):
    with Image.open(rgb_path) as image:
        arr = np.array(image.convert('RGB'), dtype=np.uint8, copy=True)
    x = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(device_type=torch.device(device).type, enabled=False):
        y = model(x).squeeze(0).float().cpu()
    validate_tensor(y, arr.shape[:2])
    return y


def convert(rgb_paths, output_dir, checkpoint, device='cpu', resume=False):
    paths = [Path(p).resolve() for p in rgb_paths]
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError('No images or duplicate output IDs')
    model, metadata = load_model(checkpoint, device)
    # Hash every source image before writing anything. Resume must be exact.
    inputs = {p.stem: sha256(p) for p in paths}
    metadata['inputs'] = inputs
    out = Path(output_dir)
    # Full-resolution 31-band tensors can exceed Colab's local disk capacity.
    required_bytes = 0
    for p in paths:
        if not (out / (p.stem + '.pt')).exists():
            with Image.open(p) as image:
                required_bytes += image.width * image.height * 31 * 2 + 8192
    ancestor = out.parent.resolve()
    while not ancestor.exists():
        ancestor = ancestor.parent
    free = shutil.disk_usage(ancestor).free
    if required_bytes * 1.05 > free:
        raise OSError(f'Insufficient free disk: estimated {required_bytes / 2**30:.2f} GiB + 5% required; {free / 2**30:.2f} GiB free')
    print(f'New tensor storage estimate: {required_bytes / 2**30:.2f} GiB; free: {free / 2**30:.2f} GiB')
    if out.exists():
        if not resume:
            raise FileExistsError(f'Use a NEW versioned directory: {out}')
        if json.loads((out / 'manifest.json').read_text()) != metadata:
            raise ValueError('Resume manifest differs (weights/code/input/runtime)')
    else:
        if resume:
            raise FileNotFoundError('Resume directory does not exist')
        out.mkdir(parents=True)
        save_json_new(out / 'manifest.json', metadata)
    for number, p in enumerate(paths, 1):
        target, record = out / (p.stem + '.pt'), out / (p.stem + '.json')
        if target.exists() or record.exists():
            info = json.loads(record.read_text())
            if info['input_sha256'] != inputs[p.stem] or sha256(target) != info['tensor_sha256']:
                raise ValueError(f'Unverified existing output: {p.stem}')
            with Image.open(p) as im:
                validate_tensor(torch.load(target, map_location='cpu', weights_only=True), (im.height, im.width))
        else:
            result = predict(model, p, device).half()
            # Exclusive creation: never overwrite an old tensor, including on resume.
            with target.open('xb') as f:
                torch.save(result, f)
            save_json_new(record, dict(input_sha256=inputs[p.stem], tensor_sha256=sha256(target),
                                      shape=list(result.shape), dtype=str(result.dtype)))
        if number % 100 == 0 or number == len(paths):
            print(f'Checked/converted {number}/{len(paths)}', flush=True)
    extra = {p.stem for p in out.glob('*.pt')} - set(inputs)
    if extra:
        raise ValueError(f'Unexpected outputs: {sorted(extra)[:10]}')
    completion = dict(schema=SCHEMA, count=len(paths), manifest_sha256=sha256(out / 'manifest.json'))
    if (out / 'complete.json').exists():
        if json.loads((out / 'complete.json').read_text()) != completion:
            raise ValueError('Completion manifest differs')
    else:
        save_json_new(out / 'complete.json', completion)
    print('Conversion complete. This validates technical production, not spectral accuracy.')


def require_complete(hsi_dir, ids, rgb_dir=None):
    root = Path(hsi_dir)
    manifest = json.loads((root / 'manifest.json').read_text())
    complete = json.loads((root / 'complete.json').read_text())
    if manifest.get('schema') != SCHEMA or complete.get('schema') != SCHEMA:
        raise ValueError('Unrecognized HSI provenance schema')
    if complete['manifest_sha256'] != sha256(root / 'manifest.json'):
        raise ValueError('Manifest hash mismatch')
    if set(manifest['inputs']) != set(ids) or complete['count'] != len(ids):
        raise ValueError('HSI manifest does not match requested splits')
    if {p.stem for p in root.glob('*.pt')} != set(ids):
        raise ValueError('Missing/extra HSI files')
    for i in ids:
        record = json.loads((root / (i + '.json')).read_text())
        if record['input_sha256'] != manifest['inputs'][i] or record['tensor_sha256'] != sha256(root / (i + '.pt')):
            raise ValueError(f'HSI checksum mismatch: {i}')
        if rgb_dir is not None and sha256(Path(rgb_dir) / (i + '.jpg')) != record['input_sha256']:
            raise ValueError(f'RGB source mismatch: {i}')
    return manifest
