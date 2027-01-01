import json
import collections

q = json.load(open('/root/autodl-tmp/AIC_QWENVL/data/external/rgbdt_training_dataset/rgbdt_training_dataset/queries/queries.json'))
seqs = sorted(set(k.split('_')[0] for k in q))
print('n_records', len(q), 'n_seq', len(seqs), 'seq[:5]', seqs[:5], 'seq[-3:]', seqs[-3:])
imgs = {}
for k, v in q.items():
    imgs.setdefault(v['visible'], []).append(k)
sizes = collections.Counter(len(v) for v in imgs.values())
print('n_images', len(imgs), 'size_dist', dict(sizes))
quotes = [k for k, v in q.items() if '"' in v['query']]
print('queries_with_dquote', len(quotes), quotes[:5])
bad = [k for k, v in q.items() if '\\' in v['query'] or '\t' in v['query'] or '\n' in v['query']]
print('queries_with_escape_chars', len(bad))
areas = [(v['bbox'][2]-v['bbox'][0])*(v['bbox'][3]-v['bbox'][1]) for v in q.values()]
import statistics
buckets = [sum(a < 0.01 for a in areas), sum(0.01 <= a < 0.05 for a in areas), sum(a >= 0.05 for a in areas)]
print('area_buckets(small<1%,mid<5%,large):', buckets)
