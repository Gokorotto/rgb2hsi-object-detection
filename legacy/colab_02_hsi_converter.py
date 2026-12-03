"""VOC conversion. Explicit paths; a new directory is required by default."""
import argparse
from pathlib import Path
from hsi_pipeline import convert, voc_splits, load_model


def load_spectral_model(model_path, model_type='restormer', device='cuda'):
    if model_type != 'restormer':
        raise ValueError('Only checkpoint-verified Restormer is supported; no architecture fallback')
    return load_model(model_path, device)[0]


def batch_convert_rgb_to_hsi(rgb_dir, output_hsi_dir, model_path, model_type='restormer', device='cuda'):
    if model_type != 'restormer':
        raise ValueError('Unsupported architecture')
    paths = sorted(p for p in Path(rgb_dir).iterdir() if p.suffix.lower() in ('.jpg', '.png', '.jpeg'))
    return convert(paths, output_hsi_dir, model_path, device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--voc-root', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--pilot', action='store_true', help='Only first 3 train + first 3 val IDs')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    splits = voc_splits(a.voc_root)
    ids = sum([values[:3] if a.pilot else values for values in splits.values()], [])
    convert([Path(a.voc_root) / 'JPEGImages' / (i + '.jpg') for i in ids],
            a.output_dir, a.checkpoint, a.device, a.resume)


if __name__ == '__main__':
    main()
