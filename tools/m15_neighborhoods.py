"""Cross-half test of parent-specific coverage after excluding all panel classes."""
from m15_analyze import ROOT
import numpy as np
import pandas as pd


def compare(n):
    a = pd.read_csv(ROOT/f'c{n}_attempts.csv')
    a = a[a.arm=='oracle']
    panel = set(a.parent_merged)
    parents = sorted(a.parent.unique())
    # All C4 classes are panel members. Exclude only each source there.
    a = a[(a.merged>=0)&(a.merged!=a.parent_merged)]
    if n==8:
        a = a[~a.merged.isin(panel)]
    def membership(rows):
        return np.array([list(rows[rows.parent==p].merged.unique()) for p in parents],dtype=object)
    first,second = membership(a[a.seed<9310]),membership(a[a.seed>=9310])
    def jaccard(x,y):
        return len(set(x)&set(y))/max(1,len(set(x)|set(y)))
    similarity = np.array([[jaccard(x,y) for y in second] for x in first])
    pd.DataFrame(similarity,index=parents,columns=parents).to_csv(ROOT/f'c{n}_split_similarity.csv')
    same = np.diag(similarity).mean()
    other = similarity[~np.eye(len(parents),dtype=bool)].mean()
    rng = np.random.default_rng(9457)
    null = [similarity[np.arange(len(parents)),rng.permutation(len(parents))].mean() for _ in range(9999)]
    print(n, 'same',same,'different',other,'permutation p',(1+sum(null>=same))/10000)


if __name__=='__main__':
    compare(4)
    compare(8)
