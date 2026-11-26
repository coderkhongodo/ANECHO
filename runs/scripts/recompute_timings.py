from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import re
import statistics

parser = ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, required=True)
out = parser.parse_args().out
out.mkdir(parents=True, exist_ok=True)
results = []

def metrics(path):
    return json.loads(path.read_text())

def add(dataset, model, seed, seconds, epochs, scope):
    results.append(dict(dataset=dataset, method=model, seed=seed, seconds=round(seconds,4),
                        epochs=epochs, scope=scope))

def epoch_seconds(p, expected=None):
    times = re.findall(r'^epoch\s+\d+.*\|\s+(\d+(?:\.\d+)?)s\s*$',p.read_text(),re.M)
    if expected is not None:
        assert len(times)==expected
    assert 1 <= len(times) <= 50, (p,len(times))
    return sum(map(float,times)),len(times)

def train_batch_seconds(p):
    durations=[]
    most_recent=None
    for line in p.read_text().splitlines():
        m=re.match(r'100%\|.*?\| (\d+)/(\d+) \[(\d+):(\d\d)(?::(\d\d))?<00:00',line)
        if m:
            done,total,leading,trailing,optional=m.groups()
            assert done==total
            most_recent=(60*int(leading)+int(trailing)) if not optional else (3600*int(leading)+60*int(trailing)+int(optional))
        if line.startswith('epoch '):
            assert most_recent is not None, (p,durations)
            durations.append(most_recent)
            most_recent=None
    assert 1 <= len(durations) <= 50, (p,durations)
    return sum(durations),len(durations)

for ds, base, ane, pp, linear, cc in (
    ('Weibo-17','weibo','official_abl','official_echo','official','weibo_echo_seed'),
    ('Weibo-21','weibo21','w21_abl','w21','w21','w21_seed'),
):
    for seed in (0,1,2):
        p = Path('ANECHO/outputs')/ane/'full'/f'seed{seed}'/'metrics.json'
        add(ds,'ANECHO',seed,metrics(p)['seconds'],'','fit pipeline to test scoring (cached features)')
    for seed in (1,2,3):
        for code,model in (('eann','EANN'),('spotfake','SpotFake'),('mvae','MVAE'),('mcan','MCAN'),
                           ('cafe','CAFE'),('fndclip','FND-CLIP')):
            p=Path('BASELINES/outputs')/base/code/f'seed{seed}'/'metrics.json'
            m=metrics(p)
            add(ds,model,seed,m['seconds'],m['epochs_run'],'pipeline to validation and test scoring (cache state varies)')

        root=Path('COOLANT++/outputs')/pp
        m=metrics(root/f'seed{seed}'/'metrics.json')
        seconds,n = epoch_seconds(root/f'seed{seed}.log',len(m['history']) if 'history' in m else None)
        add(ds,'COOLANT++',seed,seconds,n,'timed train and validation epochs')
        root=Path('ECHO/outputs')/linear
        m=metrics(root/f'plain_seed{seed}'/'metrics.json')
        seconds,n = epoch_seconds(root/f'plain_seed{seed}.log',len(m['history']) if 'history' in m else None)
        add(ds,'Linear reference',seed,seconds,n,'timed train and validation epochs')

        seconds,n = train_batch_seconds(Path('outputs/coolant')/f'{cc}{seed}.log')
        add(ds,'COOLANT',seed,seconds,n,'train batches only (rounded progress times)')

with (out/'run-timings.tsv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(results)
for name in dict.fromkeys(r['method'] for r in results):
    fields=[]
    for ds in ('Weibo-17','Weibo-21'):
        rows=[r for r in results if r['dataset']==ds and r['method']==name]
        s=[r['seconds'] for r in rows]
        fields.append(f'{statistics.median(s):.1f} [{min(s):.1f}, {max(s):.1f}] {[(r["seed"],r["epochs"]) for r in rows]}')
    print(name,*fields)
for ds,n,t,v in (('Weibo-17',6777,1996,754),('Weibo-21',4329,1158,481)):
    print(ds,'cosine storage GiB',13*4*n*(n+t+v)/2**30)
