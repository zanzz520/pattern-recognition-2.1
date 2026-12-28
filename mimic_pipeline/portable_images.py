"""Prepare checksum-bound JPEG previews for offline Step 2 reports."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from PIL import Image

from .common import ROOT, manifest_path, output, sha256, write_json


def preview_urls(config, split, dest):
    if split not in ('val', 'test'):
        raise ValueError('Only validation and test images may be packaged')
    with manifest_path(config).open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == split]
    ids = {r['study_id'] for r in rows}
    if len(ids) != len(rows) or len(ids) != config['data']['split_counts'][split]:
        raise ValueError('Unexpected or duplicate preview studies')
    root = ROOT / config['data']['image_root']
    path = dest / 'images.json'
    if not path.exists() and not (root / 'images').is_dir():
        return {}
    with output(config, 'checks/data_audit/image_integrity.csv').open(encoding='utf-8-sig') as f:
        sources = {r['image_path']: r['sha256'] for r in csv.DictReader(f)}
    meta = dict(split=split, index_sha256=sha256(manifest_path(config)), max_edge=1024, quality=85)
    existing = {}
    if path.exists():
        data = json.loads(path.read_text(encoding='utf-8'))
        if data['settings'] != meta or set(data['images']) != ids:
            raise ValueError(f'Preview index mismatch: {path}')
        existing = data['images']
    (dest/'images').mkdir(exist_ok=True, parents=True)

    def prepare(row):
        study = row['study_id']
        filename = f'images/{int(study)}.jpg'
        target = dest / filename
        rel = row['image_path']
        source_hash = sources[rel]
        if existing:
            item = existing[study]
            if (item['source_sha256'] != source_hash or item['file'] != filename
                    or sha256(target) != item['sha256']):
                raise ValueError(f'Preview checksum mismatch: {target}')
            return study, item
        source = root / rel
        source.resolve().relative_to((root/'images').resolve())
        if sha256(source) != source_hash:
            raise ValueError(f'Original checksum mismatch: {source}')
        with Image.open(source) as im:
            im.thumbnail((meta['max_edge'],)*2, Image.Resampling.LANCZOS)
            temporary = target.with_suffix('.jpg.tmp')
            im.save(temporary, format='JPEG', quality=meta['quality'])
            temporary.replace(target)
        return study, dict(file=filename, source_sha256=source_hash, sha256=sha256(target))

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = dict(pool.map(prepare, rows))
    if not existing:
        write_json(path, dict(settings=meta, images=records))
    return {int(key): item['file'] for key, item in records.items()}
