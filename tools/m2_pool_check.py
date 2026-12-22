"""Exploratory support for resampling other parents' past rewards in M2."""
from collections import deque
from pathlib import Path
import pandas as pd

root = Path('runs/m2/review4')
launches = pd.read_csv(root/'launches.csv.gz')
rows = []
for (start,seed),block in launches[launches.parent>=0].groupby(['start','seed']):
    history = deque(maxlen=200)
    for r in block.itertuples():
        key = (min(int(r.energy),2), 0 if r.visits==0 else 1 if r.visits<3 else 2)
        pool = [p for k,p in history if k==key]
        other = sum(p!=r.parent for p in pool)
        rows.append(dict(start=start,seed=seed,early=r.spent<=20000,available=len(pool),
                         other=other,empty=other==0,sparse=other<5))
        history.append((key,r.parent))
df = pd.DataFrame(rows)
df.groupby(['start','seed','early']).mean().to_csv(root/'pool_check.csv')
for part in [df,df[df.early]]:
    print(len(part),part.available.median(),part.empty.mean(),part.sparse.mean())
