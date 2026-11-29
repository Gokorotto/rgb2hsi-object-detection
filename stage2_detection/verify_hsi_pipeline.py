"""Read-only audit. Exit nonzero on failure; sample agreement is not full-set proof."""
import argparse
import json
import math
from pathlib import Path
import torch
from PIL import Image
from hsi_pipeline import load_model, predict, validate_tensor, voc_splits, require_complete


def audit(voc_root, hsi_dir, checkpoint, device='cpu', samples_per_split=3,
          scan_all=False, atol=0.001, mae_tolerance=0.0002, require_manifest=False, pilot=False):
    if samples_per_split < 1 or not math.isfinite(atol) or not math.isfinite(mae_tolerance) or min(atol, mae_tolerance) < 0:
        raise ValueError('Positive sample count and finite nonnegative tolerances are required')
    splits = voc_splits(voc_root)
    if pilot:
        splits = {s: values[:3] for s, values in splits.items()}
    ids = sum(splits.values(), [])
    root = Path(hsi_dir)
    expected = set(ids)
    actual = {p.stem for p in root.glob('*.pt')}
    report = {'expected': len(ids), 'missing': sorted(expected - actual),
              'extra': sorted(actual - expected), 'samples': [], 'scope': 'sample reproduction, not full-set provenance'}
    print(f"ID coverage: {len(expected & actual)}/{len(expected)}; missing={len(report['missing'])}; extra={len(report['extra'])}")
    model, metadata = load_model(checkpoint, device)
    report['checkpoint'] = metadata
    print(f"strict=True loaded; SHA256={metadata['checkpoint_sha256']}")
    selected = sum([values[:samples_per_split] for values in splits.values()], [])
    if not selected:
        raise ValueError('Zero samples: audit cannot pass')
    sanity_ids = ids if scan_all else selected
    sanity_failures = []
    for i in sanity_ids:
        try:
            with Image.open(Path(voc_root) / 'JPEGImages' / (i + '.jpg')) as im:
                t = torch.load(root / (i + '.pt'), map_location='cpu', weights_only=True)
                validate_tensor(t, (im.height, im.width))
                if (t.float().reshape(31, -1).abs().max(dim=1).values == 0).any():
                    raise ValueError('All-zero band')
        except Exception as error:
            sanity_failures.append({'id': i, 'error': str(error)})
    report['sanity_checked'] = len(sanity_ids)
    report['sanity_failures'] = sanity_failures
    for i in selected:
        try:
            saved = torch.load(root / (i + '.pt'), map_location='cpu', weights_only=True)
            fresh = predict(model, Path(voc_root) / 'JPEGImages' / (i + '.jpg'), device)
            validate_tensor(saved, fresh.shape[1:])
            delta = fresh - saved.float()
            maximum, mae, mse = delta.abs().max().item(), delta.abs().mean().item(), delta.square().mean().item()
            row = dict(id=i, max_abs=maximum, mae=mae, psnr_db=None if mse == 0 else -10 * math.log10(mse),
                       passed=maximum <= atol and mae <= mae_tolerance,
                       saved_mean=saved.float().mean().item(), saved_std=saved.float().std().item())
        except Exception as error:
            row = dict(id=i, passed=False, error=str(error))
        report['samples'].append(row)
        print(json.dumps(row, ensure_ascii=False))
    report['manifest'] = 'not checked; historical generation identity unknown'
    if require_manifest:
        manifest = require_complete(hsi_dir, ids, Path(voc_root) / 'JPEGImages')
        if manifest['checkpoint_sha256'] != metadata['checkpoint_sha256'] or manifest['model_source_sha256'] != metadata['model_source_sha256']:
            raise ValueError('Audit checkpoint/architecture source differs from generation manifest')
        report['manifest'] = 'checksums verified for all requested IDs'
    report['passed'] = (not report['missing'] and not report['extra'] and not sanity_failures
                        and len(report['samples']) == len(selected) and all(r['passed'] for r in report['samples']))
    report['tolerances'] = {'max_abs': atol, 'mae': mae_tolerance}
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--voc-root', required=True)
    p.add_argument('--hsi-dir', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--samples-per-split', type=int, default=3)
    p.add_argument('--scan-all', action='store_true')
    p.add_argument('--require-manifest', action='store_true')
    p.add_argument('--pilot', action='store_true', help='Audit only first 3 train + 3 val IDs; coverage refers to this subset')
    p.add_argument('--atol', type=float, default=0.001)
    p.add_argument('--mae-tolerance', type=float, default=0.0002)
    a = p.parse_args()
    report = audit(**vars(a))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
