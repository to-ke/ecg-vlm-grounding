"""Paired nonparametric cluster bootstrap over additive statistics or weighted ranks."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Settings:
    seed: int = 42
    reps: int = 5000

    def __post_init__(self):
        if self.reps < 2 or self.seed < 0:
            raise ValueError('Require at least two replicates and a nonnegative seed')

def ratio(a,b,default=np.nan):
    a,b = np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,default,dtype=float),where=b != 0)

def summarize(clusters,prepare,settings):
    """prepare(inverse, n_clusters) builds an estimator of batched cluster weights."""
    ids,inv = np.unique(clusters,return_inverse=True)
    n = len(ids)
    if n == 0:
        return []
    estimate = prepare(inv,n)
    point = estimate(np.ones((1,n)))
    draws = {k: [] for k in point}
    # each draw resamples whole clusters with replacement
    rng = np.random.default_rng(settings.seed)
    if n > 1:
        for start in range(0,settings.reps,64):
            count = min(64,settings.reps-start)
            weights = rng.multinomial(n,np.full(n,1/n),size=count).astype(float)
            for k,v in estimate(weights).items():
                draws[k].append(v)
    result = []
    for k,v in point.items():
        values = np.concatenate(draws[k]) if draws[k] else np.array([])
        values = values[np.isfinite(values)]
        defined = bool(np.isfinite(v[0]))
        lo,hi = (np.quantile(values,[.025,.975]).tolist() if defined and len(values) >= 2 else (None,None))
        result.append(dict(metric=k,estimate=float(v[0]) if defined else None,
                           ci_low=lo,ci_high=hi,n_units=len(inv),n_clusters=n,
                           replicates=settings.reps,defined_replicates=len(values)))
    return result

def sums(array,inverse,n):
    grouped = np.zeros((n,array.shape[1]),dtype=float)
    np.add.at(grouped,inverse,array)
    return grouped

def means(rows,clusters,settings,right=None):
    """Paired right-minus-left differences use the joint defined mask for each metric."""
    keys = sorted(set().union(*(r.keys() for r in rows)))
    if not keys:
        return []
    values = np.array([[r.get(k) for k in keys] for r in rows],dtype=float)
    if right is not None:
        values = np.array([[r.get(k) for k in keys] for r in right],dtype=float) - values
    mask = np.isfinite(values)
    def prepare(inv,n):
        numer = sums(np.where(mask,values,0),inv,n)
        denom = sums(mask,inv,n)
        def estimate(w):
            v = ratio(w @ numer,w @ denom)
            out = dict(zip(keys,v.T))
            if 'sensitivity' in out and 'specificity' in out:
                out['balanced_accuracy'] = (out['sensitivity']+out['specificity'])/2
            return out
        return estimate
    if clusters is None:
        # A full-real point estimate can be computed even when some underlying
        # record IDs have no verified mapping. Its cluster count is unknown.
        point = prepare(np.zeros(len(rows),dtype=int),1)(np.ones((1,1)))
        result = [dict(metric=k,estimate=float(v[0]) if np.isfinite(v[0]) else None,
                       n_units=len(rows),n_clusters=None,replicates=settings.reps,
                       ci_low=None,ci_high=None,defined_replicates=0,
                       ci_status='unverified_record_ids') for k,v in point.items()]
    else:
        result = summarize(clusters,prepare,settings)
    for r in result:
        if r['metric'] in keys:
            r['n_scored'] = int(mask[:,keys.index(r['metric'])].sum())
        else:
            r['n_scored'] = len(rows) if r['estimate'] is not None else 0
        if clusters is not None:
            labels = np.asarray(clusters)
            components = ('sensitivity','specificity') if r['metric'] == 'balanced_accuracy' else (r['metric'],)
            contributors = [len(set(labels[mask[:,keys.index(k)]])) for k in components]
            if min(contributors) < 2:
                r.update(ci_low=None,ci_high=None,ci_status='fewer_than_two_contributing_clusters')
    return result
