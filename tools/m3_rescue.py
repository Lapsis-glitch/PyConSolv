"""Post hoc DFT probe of all six vacuum GFN2 classes missed after MMFF."""
from m3_methods import ROOT, S, run, ProcessPoolExecutor
import csv,json

def rescue(row):
    k,i=row['k'],int(row['i'])
    raw=json.loads((ROOT/'vac'/k/f'raw-{i:03}.json').read_text())
    assert raw['freq']>0
    S[k]['rows'][i]['gfn']=raw['x']
    for a in ('gfn','raw'):
        run((k,i,a,'dft'))

if __name__=='__main__':
    with (ROOT/'confirmation.csv').open() as f:
        targets=[r for r in csv.DictReader(f) if r['method']=='vac' and r['only']=='raw']
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(rescue,targets))
