"""Label-blind membership records for the benchmark audit."""


import hashlib


from diverge.records import project_path


from diverge.datasets.roles import _image_signature


def input_records(datasets, cfg, base):
    from diverge.execution import progress
    cache = {}; records = []
    for split, dataset in datasets.items():
        for raw in progress(dataset.rows, base, desc='Label-blind membership '+split, unit='sample'):
            path = project_path(raw['image_path'])
            if path not in cache: cache[path] = _image_signature(path)
            image, phash = cache[path]; text = ' '.join(raw['text'].casefold().split())
            row = {'id': str(raw['id']), 'split': split, 'image_sha256': image, 'phash': phash,
                'text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(), 'normalized_text': text,
                'image_path': str(raw['image_path'])}
            for field in cfg['roles']['source_id_fields']: row['source:'+field] = raw.get(field)
            records.append(row)
    return records
