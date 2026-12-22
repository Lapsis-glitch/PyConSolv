"""Exploratory post-lock checks on completed M2 data, without changing the policy."""
from m2_run import (ROOT, STARTS, MASTER, LIMIT, MAX_TRIALS, CHECK, verify, Archive,
                    VacuumDiol, relax, np, json, ProcessPoolExecutor)
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import t
import pandas as pd

OUT = ROOT / 'review4'


def replay(path):
    start,seed,_ = path.stem.split('-')
    seed = int(seed)
    x = json.loads((ROOT/'starts.json').read_text())[start]['x']
    s = VacuumDiol(8)
    initial = relax(s,np.array(x))
    archive = Archive(s,initial)
    with np.load(path) as a:
        b = {k:a[k] for k in ('cost','parent','gid','energy','novel','start_cost','parent_energy','gradients','reason')}
    times = list(json.loads((ROOT/'scores'/(path.stem+'.json')).read_text())['discoveries'].values())
    hits = set(times)
    rng = np.random.default_rng([MASTER,STARTS.index(start),seed])
    visits = np.zeros(MAX_TRIALS+1,dtype=int)
    last = np.zeros_like(visits)
    born = np.zeros_like(visits)
    rows = []
    cost = float(b['start_cost'])
    for i,spent in enumerate(b['cost']):
        u,v = rng.random(2)
        rng.normal(size=9)
        p = archive.choose(u,v)
        assert p==b['parent'][i]
        action = 'restart' if p<0 else ('uniform' if u<.4 else 'weighted')
        ids = np.flatnonzero(archive.e[:len(archive.x)]<=archive.best+3)
        prior = archive.best
        step = b['gradients'][i] + CHECK*(1+int(not b['reason'][i]))
        assert abs(spent-cost-step)<1e-7
        row = dict(start=start,seed=seed,step=i,action=action,parent=p,eligible=len(ids),
                   before=cost,spent=spent,work=step,hit=int(spent in hits),best=prior)
        if p>=0:
            assert archive.e[p]==b['parent_energy'][i]
            row.update(visits=visits[p],age=i-born[p],energy=archive.e[p]-prior,
                       credit=archive.reward[p],usage=archive.spent[p],last=last[p])
        if action=='weighted' and len(ids)>1:
            energy = -(archive.e[ids]-prior)/.75
            credit = np.log(archive.reward[ids]+2.5)
            usage = -np.log(archive.spent[ids]+2500.)
            prod = credit+usage
            z = energy+prod
            def prob(logw):
                w = np.exp(logw)
                return w/w.sum()
            pi = prob(z)
            def cov(w):
                return np.mean((w-w.mean())*(z-z.mean()))
            row.update(var_e=energy.var(),var_y=prod.var(),var_z=z.var(),
                       part_e=cov(energy),part_r=cov(credit),part_u=cov(usage),
                       tv_energy=.5*abs(pi-prob(energy)).sum(),
                       tv_no_credit=.5*abs(pi-prob(energy+usage)).sum(),
                       unvisited_mass=pi[visits[ids]==0].sum())
        j = int(b['gid'][i])
        new = j==len(archive.x)
        if new:
            archive.x.append(None)
            born[j]=i+1
        if j>=0:
            archive.e[j]=min(archive.e[j],b['energy'][i])
            archive.best=min(prior,archive.e[j])
        reward = new and b['energy'][i]<=archive.best+3
        assert reward==b['novel'][i]
        row.update(reward=int(reward))
        if spent<=LIMIT:
            rows.append(row)
        archive.update(p,reward,step)
        if p>=0:
            visits[p]+=1
            last[p]=int(reward)
        cost=spent
    assert sum(r['hit'] for r in rows)==len(times)
    return pd.DataFrame(rows)


def interval(v):
    a = np.asarray(v)
    m = a.mean()
    d = t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
    return m,m-d,m+d


def prediction(df):
    # Estimate out-of-sample predictive value among parents with prior local launches.
    data = df[(df.parent>=0)&(df.visits>0)].copy()
    y = data.reward.to_numpy(float)
    e = data.energy.to_numpy()/3
    work = np.log1p(data.usage.to_numpy()/500)
    visits = np.log1p(data.visits.to_numpy())
    age = np.log1p(data.age.to_numpy())/8
    phase = data.before.to_numpy()/LIMIT
    strata = pd.get_dummies(data.start,dtype=float).to_numpy()
    uniform = (data.action=='uniform').to_numpy(float)
    simple = np.column_stack([strata,e,e**2,e**3,visits,visits**2,visits*e])
    history = np.column_stack([simple,uniform,work,work**2,age,age**2,phase,phase**2,
                               np.sqrt(phase),e*phase,e*work,visits*phase,age*phase,
                               np.log(data.eligible),data.best])
    credit = np.log1p(data.credit.to_numpy()/2.5)
    models = dict(simple=simple,simple_credit=np.column_stack([simple,credit]),
                  adjusted=history,adjusted_credit=np.column_stack([history,credit]),
                  adjusted_rich=np.column_stack([history,credit,credit**2,credit*phase,
                                                 credit*e,credit*work,data['last']]))
    results=[]
    for name,X in models.items():
        losses=np.zeros(len(y))
        probs=np.zeros(len(y))
        for fold in range(5):
            out=(data.seed.to_numpy()%5)==fold
            a,b=X[~out],y[~out]
            def objective(w):
                z=a@w
                return np.logaddexp(0,z).sum()-b@z+.5*(w@w), a.T@(expit(z)-b)+w
            fit=minimize(objective,np.zeros(a.shape[1]),method='L-BFGS-B',jac=True,
                         options=dict(maxiter=1200,ftol=1e-11))
            assert fit.success
            z=X[out]@fit.x
            losses[out]=np.logaddexp(0,z)-y[out]*z
            probs[out]=expit(z)
            results.append(dict(model=name,fold=fold,loss=losses[out].mean(),
                                coefficient=fit.x[-1] if name.endswith('_credit') else np.nan))
        data[name]=losses
        print(name,'loss',losses.mean(),'Brier',np.mean((probs-y)**2))
    pd.DataFrame(results).to_csv(OUT/'prediction.csv',index=False)
    for baseline,alternative in [('simple','simple_credit'),('adjusted','adjusted_credit'),('adjusted','adjusted_rich')]:
        d=(data[baseline]-data[alternative]).groupby(data.seed).mean()
        print('held-out log loss reduction',alternative,interval(d))
    print('repeat launches',len(y),'success',y.mean())


def report(d):
    stats = pd.read_csv(ROOT/'trials.csv')
    print('max attempts',stats.attempts.max(),'limit',MAX_TRIALS)
    gates=[]
    for start,block in stats.groupby('start'):
        for k in ['b20000','near']:
            w=block.pivot(index='seed',columns='arm',values=k)
            m,l,h=interval(w.archive-.9*w.fixed)
            gates.append(dict(start=start,metric=k,delta=m,lo=l,hi=h))
    print(pd.DataFrame(gates).round(3))
    pd.DataFrame(gates).to_csv(OUT/'guardrails.csv',index=False)
    local=d[d.parent>=0]
    v=local.groupby(['start','seed','parent']).size()
    print('launches',len(d),'local',len(local),'unvisited',local.visits.eq(0).mean())
    print(v.describe(percentiles=[.5,.75,.9,.95,.99]),'single share',v.eq(1).mean())
    v.rename('visits').to_csv(OUT/'visits.csv')
    print('eligible',d.eligible.describe(),'single',d.eligible.eq(1).mean(),
          'below 5',d.eligible.lt(5).mean(),'single after 20k',d[d.before>=20000].eligible.eq(1).sum())
    z=d.dropna(subset=['var_z'])
    print('log-var contributions',z[['part_e','part_r','part_u']].sum()/z.var_z.sum())
    print('mean log variance and TV',z[['var_e','var_y','var_z','tv_energy','tv_no_credit']].mean())
    d['period']=pd.cut(d.spent,[0,20000,100000,500000,LIMIT])
    d['first']=d.visits.eq(0)
    def aggregate(keys):
        g=d.groupby(keys,observed=True).agg(attempts=('hit','size'),hits=('hit','sum'),
                  work=('work','sum'),reward=('reward','mean'),first=('first','mean'),eligible=('eligible','median'))
        g['per10k']=1e4*g.hits/g.work
        return g
    print(aggregate(['period','action']).round(3).to_string())
    agg=aggregate(['start','period','action'])
    print(agg.loc['trans'].round(3).to_string())
    agg.to_csv(OUT/'action_yield.csv')
    d.to_csv(OUT/'launches.csv.gz',index=False)
    prediction(d)


if __name__=='__main__':
    verify()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(12) as pool:
        d=pd.concat(pool.map(replay,sorted((ROOT/'trials').glob('*-archive.npz'))),ignore_index=True)
    report(d)
