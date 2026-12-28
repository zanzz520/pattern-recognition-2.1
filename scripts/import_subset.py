"""Validate the supplied, already prepared subset without changing its split."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from PIL import Image
from mimic_pipeline.common import LABELS, load_config, output, parser, resolve, sha256, write_json


def main():
    args = parser(__doc__).parse_args()
    c = load_config(args.config)
    source = resolve(c['manifest'])
    assert sha256(source) == c['expected_manifest_sha256'], 'Manifest fingerprint mismatch'
    assert sha256(resolve(c['data']['selection_file'])) == c['expected_selection_sha256']
    frame = pd.read_csv(source)
    assert frame.patient_id.nunique() == frame.study_id.nunique() == len(frame) == 5000
    assert frame.report.str.strip().str.len().gt(0).all()
    destination = output(c, 'indices')
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'mimic_5000.csv').write_bytes(source.read_bytes())
    for name in ['mimic_5000_full.csv', 'patient_selection.csv', 'frequency_groups.json',
                 'label_names.json', 'selection_provenance.json', 'train_class_statistics.csv']:
        (destination / name).write_bytes((source.parent / name).read_bytes())
    assert json.loads((destination / 'label_names.json').read_text()) == LABELS
    labels = np.array([json.loads(x) for x in frame.labels])
    mask = np.array([json.loads(x) for x in frame['mask']])
    assert labels.shape == mask.shape == (5000, 5)
    assert np.isin(labels, [0, 1]).all() and np.isin(mask, [0, 1]).all()
    for split, n in c['data']['split_counts'].items():
        part = frame.loc[frame.split.eq(split)]
        assert len(part) == n
        part.to_csv(destination / f'{split}.csv', index=False)
    root = resolve(c['data']['image_root'])
    records = []
    for i, row in enumerate(frame.itertuples()):
        path = (root / row.image_path).resolve()
        path.relative_to(root / 'images')
        with Image.open(path) as image:
            image.verify()
        records.append({'study_id': int(row.study_id), 'image_path': row.image_path,
                        'bytes': path.stat().st_size, 'sha256': sha256(path), 'verified': True})
        if (i + 1) % 1000 == 0:
            print('Verified images', i + 1, flush=True)
    checks = output(c, 'checks'); checks.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(checks / 'supplied_images.csv', index=False)
    write_json(checks / 'supplied_subset.json', {
        'status': 'passed', 'images': len(records), 'patient_disjoint': True,
        'manifest_sha256': sha256(source), 'selection_sha256': c['expected_selection_sha256'],
        'split_counts': c['data']['split_counts'], 'labels': LABELS,
        'scope': 'Supplied prepared subset and JPEG integrity; original raw-report/metadata extraction not repeated.'})
    print('PASS: supplied subset validated', flush=True)


if __name__ == '__main__':
    main()
