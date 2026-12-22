"""Follow both signs of the excluded ORCA BD mode with independent reoptimization."""
from m3_methods import ROOT,S,run,ProcessPoolExecutor,cluster
import re,gzip,numpy as np,json
p=ROOT/'dft/BD/mm-048.json'

def displace(sign):
    log=gzip.decompress(p.with_suffix('.log.gz').read_bytes()).decode()
    z=re.split(r'^\s*6\s+7\s+8\s+9\s+10\s+11\s*$',log.split('NORMAL MODES')[-1],flags=re.M)[1].strip().splitlines()
    x=np.array(json.loads(p.read_text())['x'])
    vec=np.array([float(l.split()[1]) for l in z[:x.size]]).reshape(x.shape)
    tag='plus' if sign==1 else 'minus'
    S['BD']['rows'][48][tag]=(x+sign*.2*vec/np.linalg.norm(vec,axis=1).max()).tolist()
    run(('BD',48,tag,'dft'))

if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(displace,[1,-1]))
    rows=[json.loads(f.read_text()) for f in p.parent.glob('*.json') if not f.stem.startswith(('gfn','raw'))]
    rows=[r for r in rows if r.get('freq',-1)>0]
    cluster('BD',rows)
    for r in rows:
        if r['arm']!='mm':
            print(r['arm'],r['freq'],r['E']-min(x['E'] for x in rows),[v['i'] for v in rows if v['arm']=='mm' and v['cid']==r['cid']])
