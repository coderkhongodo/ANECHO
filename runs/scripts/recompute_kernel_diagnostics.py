"""Read saved CPU storage, align rows by ID, and reconstruct the test-score terms."""
from collections import OrderedDict
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import csv
import json
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class StateReader(pickle.Unpickler):
    def __init__(self, archive):
        super().__init__(BytesIO(archive.read('model/data.pkl')))
        self.archive = archive

    def find_class(self, module, name):
        allowed = {
            ('torch', 'FloatStorage'): 'float32',
            ('torch._utils', '_rebuild_tensor_v2'): self.rebuild,
            ('collections', 'OrderedDict'): OrderedDict,
        }
        return allowed[module, name]

    def persistent_load(self, pid):
        tag, dtype, key, _device, count = pid
        assert tag == 'storage' and dtype == 'float32' and key.isdigit()
        data = self.archive.read(f'model/data/{key}')
        assert len(data) == count * 4
        return data

    @staticmethod
    def rebuild(buffer, offset, size, stride, needs_grad, hooks):
        return np.ndarray(size, dtype='<f4', buffer=buffer, offset=offset * 4,
                          strides=tuple(s * 4 for s in stride)).copy()

def write_tsv(name, keys, items):
    with (out / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(items)

def family(view):
    if '*' in view:
        return 'Text–image products'
    for prefix, group in {
        'raw':'Raw BERT', 'neutral':'Normalized BERT', 'stage':'Image', 'form':'Writing style',
        'lex':'Character TF–IDF',
    }.items():
        if view.startswith(prefix):
            return group
    raise ValueError(view)

parser = ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, required=True)
out = parser.parse_args().out
out.mkdir(parents=True, exist_ok=True)
cp = Path('COOLANT++')
an = Path('ANECHO')
bl = Path('BASELINES')
weights_per_run = []
family_per_run = []
for name, dataset, runs, cp_runs, other_runs in [
    ('Weibo-17','weibo','official_abl','official_echo','official'),
    ('Weibo-21','weibo21','w21_abl','w21','w21'),
]:
    print(name, flush=True)
    data = Path('data') / dataset
    rows = [json.loads(line) for line in (data/'manifest_echo.jsonl').read_text().splitlines()]
    index = {str(r['id']): j for j,r in enumerate(rows)}
    group = {str(r['id']): r.get('event') for r in rows if r['split']=='train'}
    ids_pool = set(group)
    ids_test = {str(r['id']) for r in rows if r['split']=='test'}
    free = set((cp/'data/weibo21/test_echofree_ids.txt').read_text().split()) if dataset=='weibo21' else set()
    pool_splits = []
    found_cache = []
    for path in (an/'cache').glob('*.npz'):
        with np.load(path) as f:
            if len(f['has_image']) == len(rows):
                found_cache.append(path)
    assert len(found_cache)==1
    cache = np.load(found_cache[0])
    has_image = cache['has_image'].astype(bool)
    assert np.array_equal(has_image, [r['image'] is not None for r in rows])
    for seed in (0,1,2):
        run = an/'outputs'/runs/'full'/f'seed{seed}'
        repro = an/'outputs_repro'/dataset/f'seed{seed}'
        with ZipFile(repro/'model.pt') as archive:
            assert archive.read('model/byteorder') == b'little'
            state = StateReader(archive).load()
        with np.load(run/'test_predictions.npz') as p, np.load(repro/'test_predictions.npz') as check:
            ids = p['ids'].astype(str)
            labels = p['label'].astype(int)
            saved = p['logit']
            val_ids = p['val_ids'].astype(str)
            assert np.array_equal(ids, check['ids'].astype(str))
            assert np.array_equal(saved, check['logit'])
        fit_ids = list(map(str,state['train_ids']))
        val_set = set(val_ids)
        assert set(ids)==ids_test and set(fit_ids) | val_set == ids_pool
        assert not set(fit_ids) & val_set
        assert not {group[i] for i in fit_ids} & {group[i] for i in val_ids}
        pool_splits.append(val_set)
        if seed==0:
            comparators = [bl/'outputs'/dataset/model/f'seed{s}'/'test_predictions.npz'
                           for model in ('eann','spotfake','mvae','mcan','cafe','fndclip') for s in (1,2,3)]
            comparators += [cp/'outputs'/cp_runs/f'seed{s}'/'test_predictions.npz' for s in (1,2,3)]
            comparators += [Path('ECHO/outputs')/other_runs/f'plain_seed{s}'/'test_predictions.npz' for s in (1,2,3)]
            for filepath in comparators:
                with np.load(filepath) as p:
                    assert val_set == set(p['val_ids'].astype(str))
        fit = np.array([index[i] for i in fit_ids])
        query = np.array([index[i] for i in ids])
        assert np.array_equal(labels, [rows[i]['label'] for i in query])
        w, g, p = (np.exp(state[k]) for k in ('log_w','log_g','log_p'))
        a,b = state['cal']
        alpha = state['alpha']
        families = {}
        terms = {}
        raw3 = None
        meta = json.loads((run/'metrics.json').read_text())
        for j,v in enumerate(state['views']):
            assert np.isclose(w[j], meta['weights'][v], atol=1e-5)
            if v.startswith('lex'):
                lo, hi = map(int,v[3:5])
                vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(lo,hi), min_df=2, sublinear_tf=True)
                train = vectorizer.fit_transform([rows[j]['text'] for j in fit])
                test = vectorizer.transform([rows[j]['text'] for j in query])
                cosine = (test @ train.T).toarray().astype(np.float32)
            else:
                x = cache[v].astype(np.float64)
                ref = fit[has_image[fit]] if v.startswith('stage') else fit
                x = np.clip((x - x[ref].mean(0)) / (x[ref].std(0)+1e-6), -8, 8)
                if v.startswith('stage'):
                    x *= has_image[:,None]
                x /= np.linalg.norm(x, axis=1, keepdims=True)+1e-9
                cosine = (x[query] @ x[fit].T).astype(np.float32)
            k = np.exp(-g[j]*(1-cosine), out=cosine)
            terms[v] = (float(w[j]), float(g[j]), np.exp(a)*w[j]*(k@alpha))
            if v=='raw3':
                raw3=k
            if v.startswith('stage'):
                match = next((j for j,pair in enumerate(state['pairs']) if tuple(pair)==('raw3',v)), None)
                assert match is not None
                pair = 'raw3*'+v
                assert np.isclose(p[match],meta['weights'][pair],atol=1e-5)
                terms[pair] = (float(p[match]), None, np.exp(a)*p[match]*((raw3*k)@alpha))
            del cosine,k
        expected = sum(t[-1] for t in terms.values()) + b + np.exp(a)*state['const']*alpha.sum()
        error = np.max(np.abs(expected - saved))
        print(f' seed={seed} fit={len(fit)} val={len(val_ids)} test={len(ids)} max logit error={error:.6f}',flush=True)
        assert np.all(np.isfinite(expected))
        assert np.allclose(expected, saved, atol=0.025,rtol=1e-3)
        mismatches = int(np.count_nonzero((expected > 0)!=(saved > 0)))
        print(f'  threshold mismatches={mismatches}', flush=True)
        assert mismatches <= 2
        for v,(coefficient,gamma,scores) in terms.items():
            fam = family(v)
            if fam not in families:
                families[fam] = [0.,np.zeros(len(query),dtype=np.float64)]
            families[fam][0] += coefficient
            families[fam][1] += scores
            weights_per_run.append({
                'dataset':name, 'holdout':seed, 'view':v, 'family':fam, 'coefficient':coefficient, 'inverse_width':gamma,
                'ridge':float(np.exp(state['log_lam']) + .001), 'mean_abs_centered_logit':float(np.abs(scores-scores.mean()).mean())
            })
        coef_sum = sum(item[0] for item in families.values())
        signal = {f:float(np.mean(np.abs(values-values.mean()))) for f,(_,values) in families.items()}
        signal_sum = sum(signal.values())
        for f,(coef,values) in families.items():
            family_per_run.append({
                'dataset':name, 'holdout':seed, 'family':f, 'weight_pct':100*coef/coef_sum,
                'centered_logit_pct':100*signal[f]/signal_sum,
                'zero_term_acc_delta_pp':100*((saved>0)==labels).mean() - 100*((saved-values>0)==labels).mean(),
                'max_reconstruction_error':float(error), 'threshold_mismatches':mismatches,
            })
    split_rows = []
    for order,r in enumerate(rows,1):
        id = str(r['id'])
        row = {'cohort_order':order,'post_id':id,'class':int(r['label']),'partition':'pool' if id in ids_pool else 'test',
               'validation_group':group.get(id) or '',
               'archived_no_echo':int(id in free) if dataset=='weibo21' and id in ids_test else ''}
        for seed,val in enumerate(pool_splits):
            row[f'holdout_{seed}'] = 'test' if id in ids_test else 'validation' if id in val else 'fit'
        split_rows.append(row)
    write_tsv(name.lower()+'-splits.tsv',list(split_rows[0]),split_rows)
write_tsv('kernel-views.tsv', list(weights_per_run[0]), weights_per_run)
write_tsv('kernel-families.tsv', list(family_per_run[0]), family_per_run)
for d in ('Weibo-17','Weibo-21'):
    for f in sorted({row['family'] for row in family_per_run}):
        a = [row for row in family_per_run if row['dataset']==d and row['family']==f]
        print(d,f,[(k,round(np.mean([v[k] for v in a]),3),round(np.std([v[k] for v in a],ddof=1),3))
                    for k in ('weight_pct','centered_logit_pct','zero_term_acc_delta_pp')])
