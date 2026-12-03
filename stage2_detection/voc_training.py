"""Explicit VOC pilot, pinned to the tested Ultralytics API. No training on import."""
import argparse
from contextlib import contextmanager
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO, RTDETR
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.tasks import DetectionModel, RTDETRDetectionModel
from hsi_pipeline import require_complete, voc_splits, validate_tensor, sha256, save_json_new
from verify_hsi_pipeline import audit

VERSION = '8.4.174'
CLASSES = ('aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse '
           'motorbike person pottedplant sheep sofa train tvmonitor').split()


def preserve_endpoint(trainer):
    """Keep exact epoch-15/final checkpoints and their own validation scores."""
    epoch = trainer.epoch + 1
    if epoch not in {15, trainer.args.epochs}:
        return
    source = Path(trainer.last)
    target = source.parent / f'endpoint_epoch_{epoch:03d}.pt'
    scores = {k: float(trainer.metrics[k]) for k in ('metrics/mAP50(B)', 'metrics/mAP50-95(B)')}
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in scores.values()):
        raise ValueError('Invalid endpoint validation scores')
    if target.exists():
        if sha256(target) != sha256(source):
            raise FileExistsError(f'Conflicting endpoint checkpoint: {target}')
    else:
        with source.open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst)
    record = dict(epoch=epoch, scores=scores, checkpoint=str(target), checkpoint_sha256=sha256(target),
                  scope='Fixed epoch on the planned full-length schedule; not best-checkpoint metrics')
    record_path = source.parent.parent / f'endpoint_epoch_{epoch:03d}.json'
    if record_path.exists():
        if json.loads(record_path.read_text()) != record:
            raise FileExistsError(record_path)
    else:
        save_json_new(record_path, record)


def check_version():
    if ultralytics.__version__ != VERSION:
        raise RuntimeError(f'Tested Ultralytics == {VERSION} required; found {ultralytics.__version__}')


def configure_runtime(workers, cpu_threads):
    if workers < 0 or cpu_threads < 0:
        raise ValueError('workers/cpu_threads must be nonnegative')
    # The scoped loader must be inherited by workers. Spawn/forkserver do not
    # inherit patched methods; fail explicitly instead of silently reading RGB.
    if workers and multiprocessing.get_start_method() != 'fork':
        raise RuntimeError('Parallel scoped loading requires Linux fork; use --workers 0 on spawn/forkserver')
    if cpu_threads:
        torch.set_num_threads(cpu_threads)


def prepare_yolo_format_data(voc_root, output_dir):
    """Fresh dataset, all VOC difficult objects included consistently in train/val.

    Metrics are Ultralytics COCO-style AP on VOC, not official VOC difficult-ignore AP.
    """
    root, out = Path(voc_root), Path(output_dir)
    splits = voc_splits(root)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    for split, ids in splits.items():
        images, labels = out / 'images' / split, out / 'labels' / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for i in ids:
            jpg = root / 'JPEGImages' / (i + '.jpg')
            annotation = ET.parse(root / 'Annotations' / (i + '.xml')).getroot()
            width = float(annotation.findtext('size/width'))
            height = float(annotation.findtext('size/height'))
            if width <= 0 or height <= 0:
                raise ValueError(f'Invalid image size: {i}')
            lines = []
            for obj in annotation.findall('object'):
                name = obj.findtext('name').lower().strip()
                if name not in CLASSES:
                    raise ValueError(f'Unknown class: {name}')
                box = obj.find('bndbox')
                # VOC 1-based inclusive -> zero-based continuous edges.
                x1, y1 = float(box.findtext('xmin')) - 1, float(box.findtext('ymin')) - 1
                x2, y2 = float(box.findtext('xmax')), float(box.findtext('ymax'))
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(f'Invalid VOC box: {i}')
                lines.append(f'{CLASSES.index(name)} {(x1+x2)/2/width:.9f} {(y1+y2)/2/height:.9f} {(x2-x1)/width:.9f} {(y2-y1)/height:.9f}')
            # Colab symlinks avoid duplicating 11,540 images; Windows tests may copy.
            try:
                (images / jpg.name).symlink_to(jpg.resolve())
            except OSError:
                shutil.copyfile(jpg, images / jpg.name)
            (labels / (i + '.txt')).write_text('\n'.join(lines), encoding='utf-8')
    import yaml
    common = dict(path=str(out.resolve()), train='images/train', val='images/val', names=dict(enumerate(CLASSES)))
    for channels in (3, 31):
        with (out / f'voc_{channels}ch.yaml').open('x') as f:
            yaml.safe_dump(dict(common, channels=channels), f)
    return str(out / 'voc_3ch.yaml'), str(out / 'voc_31ch.yaml')


def expanded_weights(weights, key, target):
    if weights is None:
        raise ValueError('Pretrained RGB weights are required')
    state = weights.state_dict() if hasattr(weights, 'state_dict') else weights
    old = state[key].float()
    if old.ndim != 4 or old.shape[1] != 3:
        raise ValueError('Expected a pretrained 3-channel first convolution')
    expanded = old.repeat(1, 11, 1, 1)[:, :31] * (3.0 / 31.0)
    if expanded.shape != target.shape:
        raise ValueError('First convolution shape mismatch')
    with torch.no_grad():
        target.copy_(expanded)


class YOLO31ChTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DetectionModel(cfg, ch=31, nc=self.data['nc'], verbose=verbose))
        model.load(weights)
        expanded_weights(weights, 'model.0.conv.weight', model.model[0].conv.weight)
        return model


class RTDETR31ChTrainer(RTDETRTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            RTDETRDetectionModel(cfg, ch=31, nc=self.data['nc'], verbose=verbose))
        model.load(weights)
        expanded_weights(weights, 'model.0.stem1.conv.weight', model.model[0].stem1.conv.weight)
        return model


@contextmanager
def input_pipeline(representation, hsi_dir=None):
    """Scoped patch used in the parent or inherited Linux fork workers.

    Native Ultralytics 8.4.174 handles >3-channel padding and preserves their order.
    Repeated-RGB is tiled in RGB order to match pretrained filter expansion.
    """
    check_version()
    if representation not in ('rgb', 'hsi', 'rep31'):
        raise ValueError(representation)
    import ultralytics.data.augment as augment
    original_load, original_alb = YOLODataset.load_image, augment.Albumentations

    class NoAlbumentations:
        def __init__(self, *args, **kwargs):
            self.transform = None
        def __call__(self, labels):
            return labels

    def load_image(dataset, i, rect_mode=True):
        if representation == 'rgb':
            return original_load(dataset, i, rect_mode=rect_mode)
        path = Path(dataset.im_files[i])
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        h, w = bgr.shape[:2]
        if representation == 'rep31':
            im = np.tile(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32), (1, 1, 11))[:, :, :31]
        else:
            tensor = torch.load(Path(hsi_dir) / (path.stem + '.pt'), map_location='cpu', weights_only=True)
            validate_tensor(tensor, (h, w))
            # uint8 cubes are already in [0, 255]; float cubes are in [0, 1]
            if tensor.dtype == torch.uint8:
                im = tensor.permute(1, 2, 0).numpy().astype(np.float32)
            else:
                im = tensor.float().permute(1, 2, 0).numpy() * 255.0
        if rect_mode:
            ratio = dataset.imgsz / max(h, w)
            size = min(math.ceil(w * ratio), dataset.imgsz), min(math.ceil(h * ratio), dataset.imgsz)
        else:
            size = (dataset.imgsz, dataset.imgsz)
        if (w, h) != size:
            im = cv2.resize(im, size, interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(im), (h, w), im.shape[:2]

    try:
        augment.Albumentations = NoAlbumentations
        YOLODataset.load_image = load_image
        yield
    finally:
        YOLODataset.load_image = original_load
        augment.Albumentations = original_alb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--voc-root', required=True)
    p.add_argument('--hsi-dir', required=True)
    p.add_argument('--spectral-checkpoint', required=True)
    p.add_argument('--pretrained', required=True, help='Existing local yolo11s.pt or rtdetr-l.pt')
    p.add_argument('--detector', choices=('rtdetr', 'yolo'), default='rtdetr')
    p.add_argument('--output-dir', required=True, help='NEW experiment directory')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--imgsz', type=int, default=512)
    p.add_argument('--device', default='0')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--cpu-threads', type=int, default=0, help='0 preserves framework default; use 4 for two jobs on 12 CPUs')
    p.add_argument('--representations', nargs='+', choices=('rgb', 'rep31', 'hsi'), default=['rgb', 'rep31', 'hsi'])
    p.add_argument('--execute', action='store_true', help='Without this flag: read-only preflight only')
    a = p.parse_args()
    check_version()
    configure_runtime(a.workers, a.cpu_threads)
    if len(a.representations) != len(set(a.representations)):
        raise ValueError('Duplicate representations')
    if ',' in a.device:
        raise ValueError('This scoped-loader pilot supports a single device only; DDP is not supported')
    if a.epochs < 1 or a.batch < 1 or a.imgsz < 32:
        raise ValueError('Invalid training dimensions')
    if Path(a.output_dir).exists():
        raise FileExistsError('Existing experiment directories are never reused')
    if not Path(a.pretrained).is_file():
        raise FileNotFoundError(a.pretrained)
    model_cls = YOLO if a.detector == 'yolo' else RTDETR
    pretrained = model_cls(a.pretrained)
    key = 'model.0.conv.weight' if a.detector == 'yolo' else 'model.0.stem1.conv.weight'
    state = pretrained.model.state_dict()
    if key not in state or state[key].shape[1] != 3:
        raise ValueError('Pretrained checkpoint does not match the selected RGB detector')
    del pretrained, state
    splits = voc_splits(a.voc_root)
    ids = sum(splits.values(), [])
    manifest = require_complete(a.hsi_dir, ids, Path(a.voc_root) / 'JPEGImages')
    # Full artifact/source hash verification was performed immediately above.
    report = audit(a.voc_root, a.hsi_dir, a.spectral_checkpoint,
                   device='cuda' if torch.cuda.is_available() else 'cpu')
    if not report['passed']:
        raise ValueError('HSI reproduction preflight failed')
    if manifest['checkpoint_sha256'] != report['checkpoint']['checkpoint_sha256'] or manifest['model_source_sha256'] != report['checkpoint']['model_source_sha256']:
        raise ValueError('Generation manifest and reproduction model differ')
    plan = dict(vars(a), ultralytics=VERSION, torch=str(torch.__version__),
                pretrained_sha256=sha256(a.pretrained), hsi_checkpoint_sha256=manifest['checkpoint_sha256'],
                hsi_manifest_sha256=sha256(Path(a.hsi_dir) / 'manifest.json'),
                split_sha256={s: sha256(Path(a.voc_root) / 'ImageSets/Main' / (s+'.txt')) for s in splits},
                annotation_sha256={i: sha256(Path(a.voc_root) / 'Annotations' / (i+'.xml')) for i in ids},
                training_source_sha256=sha256(__file__),
                evaluation='Ultralytics AP on VOC; difficult objects included; shared val for checkpoint selection',
                warning='New fresh runs; historical checkpoints are not resumed. No independent test claim.')
    print(json.dumps({k:v for k,v in plan.items() if k != 'annotation_sha256'}, indent=2))
    if not a.execute:
        print('PREFLIGHT PASSED. No training started. Add --execute only when ready.')
        return
    out = Path(a.output_dir)
    out.mkdir(parents=True)
    local_base = '/content' if Path('/content').is_dir() else None
    dataset_dir = Path(tempfile.mkdtemp(prefix='voc_training_data_', dir=local_base)) / 'dataset'
    plan['prepared_dataset_dir'] = str(dataset_dir)
    save_json_new(out / 'plan.json', plan)
    yaml3, yaml31 = prepare_yolo_format_data(a.voc_root, dataset_dir)
    for representation in a.representations:
        # Same seed, batch, epochs, optimizer, augmentation and precision in every arm.
        model = model_cls(a.pretrained)
        model.add_callback('on_model_save', preserve_endpoint)
        kwargs = dict(data=yaml3 if representation == 'rgb' else yaml31,
                      epochs=a.epochs, batch=a.batch, nbs=a.batch, imgsz=a.imgsz,
                      seed=a.seed, device=a.device, project=str(out), name=representation,
                      exist_ok=False, optimizer='AdamW', lr0=0.0001, lrf=0.01,
                      momentum=0.9, weight_decay=0.0005, warmup_epochs=3.0,
                      hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=0.0, mixup=0.0,
                      copy_paste=0.0, degrees=0.0, translate=0.0, scale=0.0,
                      shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5,
                      workers=a.workers, amp=False, cache=False, plots=False, patience=0,
                      deterministic=True, save=True)
        if representation != 'rgb':
            kwargs['trainer'] = YOLO31ChTrainer if a.detector == 'yolo' else RTDETR31ChTrainer
        with input_pipeline(representation, a.hsi_dir):
            metrics = model.train(**kwargs)
        values = metrics.results_dict
        scores = {k: float(values[k]) for k in ('metrics/mAP50(B)', 'metrics/mAP50-95(B)')}
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in scores.values()):
            raise ValueError('Missing/nonfinite validation scores')
        best = Path(model.trainer.best)
        if not best.is_file():
            raise FileNotFoundError('Best checkpoint missing')
        for epoch in {15, a.epochs}:
            if epoch <= a.epochs and not (best.parent / f'endpoint_epoch_{epoch:03d}.pt').is_file():
                raise FileNotFoundError(f'Fixed-epoch checkpoint missing: {epoch}')
        save_json_new(out / f'{representation}_result.json', dict(scores, best=str(best), best_sha256=sha256(best)))
    save_json_new(out / 'complete.json', {'representations': a.representations})


if __name__ == '__main__':
    main()
