"""Matched observed-state geometry; no fabricated timing targets or neural units."""
import numpy as np
import pandas as pd
from .geometry import (fit_pca, rotationality, trajectory_closure, participation_ratio, sequentiality,
                       trajectory_speed, temporal_scaling_gamma, boundary_convergence)

METRICS=['rotationality','window_endpoint_distance','participation_ratio','sequentiality']


def phase_grid(x, bins=51):
    x=np.asarray(x,dtype=float)
    if x.ndim!=3 or x.shape[1]<3 or not np.isfinite(x).all() or bins<5:
        raise ValueError('Invalid trial/time/channel data')
    # Low-pass before reducing resolution; this cannot undo source filtering.
    width=max(1,int(np.ceil(x.shape[1]/bins)))
    if width>1:
        x=np.apply_along_axis(lambda v:np.convolve(np.pad(v,(width//2,width-1-width//2),mode='edge'),
            np.ones(width)/width,mode='valid'),1,x)
    old=np.linspace(0,1,x.shape[1]); new=np.linspace(0,1,bins)
    y=np.stack([np.stack([np.interp(new,old,v) for v in trial.T],axis=1) for trial in x])
    return (np.pad(y,((0,0),(1,1),(0,0)),mode='edge')[:,:-2]+y+
            np.pad(y,((0,0),(1,1),(0,0)),mode='edge')[:,2:])/3


def validate_split(train,test,train_ids,test_ids):
    if train.ndim!=3 or test.ndim!=3 or train.shape[1:]!=test.shape[1:]:
        raise ValueError('Unmatched time/channel dimensions')
    a=list(map(str,train_ids)); b=list(map(str,test_ids))
    if len(a)!=len(train) or len(b)!=len(test): raise ValueError('Missing trial identities')
    if len(set(a))!=len(a) or len(set(b))!=len(b) or set(a)&set(b):
        raise ValueError('Duplicate trials or training/evaluation leakage')
    if not np.isfinite(train).all() or not np.isfinite(test).all(): raise ValueError('Nonfinite states')


def four_metrics(train,test):
    center=train.mean(axis=(0,1)); scale=float(np.sqrt(np.mean((train-center)**2)))
    if scale<=np.finfo(float).eps: raise ValueError('Constant sampled training population')
    a=(train-center)/scale; b=(test-center)/scale
    pca=fit_pca(a,variance_threshold=.8,max_components=min(10,a.shape[2]))
    z=pca.transform(b)
    # Evaluation mean trajectory, identical definition in all modalities.
    covariance=np.atleast_2d(np.cov(b.mean(0),rowvar=False))
    result=dict(rotationality=rotationality(z,1/(b.shape[1]-1)),
        window_endpoint_distance=trajectory_closure(z.mean(0),[0,b.shape[1]-1]),
        participation_ratio=participation_ratio(np.linalg.eigvalsh(covariance)),
        sequentiality=sequentiality(b,smoothing_bins=1))
    if not np.isfinite(list(result.values())).all(): raise ValueError('Nonfinite geometry')
    return result


def shift_channels(x,rng):
    y=x.copy()
    for trial in range(len(y)):
        for channel in range(y.shape[2]):
            y[trial,:,channel]=np.roll(y[trial,:,channel],int(rng.integers(1,y.shape[1])))
    return y


def matched_geometry(train,test,train_ids,test_ids,*,features=16,trials_per_split=4,
                     repeats=20,bins=51,seed=20260929):
    validate_split(train,test,train_ids,test_ids)
    if min(len(train),len(test))<trials_per_split: raise ValueError('Insufficient independent trials for fixed variant')
    train=phase_grid(train,bins); test=phase_grid(test,bins)
    usable=np.flatnonzero(train.std(axis=(0,1))>np.finfo(float).eps)
    if len(usable)<features: raise ValueError('Insufficient variable simultaneous channels for fixed variant')
    rng=np.random.default_rng(seed); rows=[]
    for repeat in range(repeats):
        channels=rng.choice(usable,features,replace=False)
        a=train[rng.choice(len(train),trials_per_split,replace=False)][:,:,channels]
        b=test[rng.choice(len(test),trials_per_split,replace=False)][:,:,channels]
        # Select channels once using training data; never select by the result.
        try:
            observed=four_metrics(a,b)
            null=four_metrics(shift_channels(a,rng),shift_channels(b,rng))
        except ValueError as exc:
            raise ValueError('Fixed resample failed; no result-dependent retries: '+str(exc)) from exc
        rows.append(dict(repeat=repeat,**observed,**{k+'_null':null[k] for k in METRICS},
                         **{k+'_excess':observed[k]-null[k] for k in METRICS}))
    return rows


def hierarchy(table):
    """Resamples -> contexts -> physical sessions -> animals, equal weights."""
    keys=['system','dataset_id','subject','session','context','variant']
    if table.empty or table[keys].isna().any().any(): raise ValueError('Missing linked identities')
    columns=[k+s for s in ['', '_null','_excess'] for k in METRICS]
    contexts=table.groupby(keys,as_index=False)[columns].mean()
    sessions=contexts.groupby([k for k in keys if k!='context'],as_index=False)[columns].mean()
    subjects=sessions.groupby(['system','dataset_id','subject','variant'],as_index=False)[columns].mean()
    datasets=subjects.groupby(['system','dataset_id','variant'],as_index=False)[columns].mean()
    n=subjects.groupby(['system','dataset_id','variant']).size().rename('independent_subjects').reset_index()
    return subjects,datasets.merge(n,validate='one_to_one')


def timing_extension(train,test,train_labels,test_labels,durations,boundaries,*,features=16,
                     trials_per_split=4,repeats=20,bins=51,seed=20260929):
    """Two additional indices only for verified multi-duration, event-boundary data."""
    train=phase_grid(train,bins); test=phase_grid(test,bins)
    labels=sorted(set(map(str,train_labels))&set(map(str,test_labels)))
    a_labels=np.asarray(train_labels).astype(str); b_labels=np.asarray(test_labels).astype(str)
    labels=[c for c in labels if min(np.sum(a_labels==c),np.sum(b_labels==c))>=trials_per_split]
    values=np.asarray([durations[c] for c in labels],float)
    if len(labels)<2 or len(np.unique(values))<2 or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError('Timing extension needs at least two eligible distinct physical durations')
    boundaries=np.asarray(boundaries,int)
    if not len(boundaries) or np.any(boundaries<=0) or np.any(boundaries>=bins):
        raise ValueError('Verified event boundaries required for timing extension')
    mids=(np.r_[0,boundaries[:-1]]+boundaries)//2
    usable=np.flatnonzero(train.std(axis=(0,1))>np.finfo(float).eps)
    if len(usable)<features: raise ValueError('Insufficient simultaneous channels for timing extension')
    rng=np.random.default_rng(seed); rows=[]
    for repeat in range(repeats):
        channels=rng.choice(usable,features,replace=False)
        a=np.concatenate([train[rng.choice(np.flatnonzero(a_labels==c),trials_per_split,False)] for c in labels])[:,:,channels]
        conditions=np.stack([test[rng.choice(np.flatnonzero(b_labels==c),trials_per_split,False)] for c in labels])[:,:,:,channels]
        center=a.mean((0,1)); scale=float(np.sqrt(np.mean((a-center)**2)))
        if scale<=np.finfo(float).eps: raise ValueError('Constant sampled population in timing extension')
        pca=fit_pca((a-center)/scale,max_components=min(10,features))
        means=pca.transform((conditions.mean(1)-center)/scale)
        speeds=[trajectory_speed(m,d) for m,d in zip(means,values)]
        if np.any(np.asarray(speeds)<=0): raise ValueError('Undefined zero-speed temporal scaling')
        mid_distance=[np.linalg.norm(means[i,mids]-means[j,mids],axis=1)
            for i in range(len(means)) for j in range(i+1,len(means))]
        if not np.any(np.asarray(mid_distance)>1e-12): raise ValueError('Undefined zero-distance convergence denominator')
        rows.append(dict(repeat=repeat,temporal_scaling_gamma=temporal_scaling_gamma(values,speeds),
            boundary_convergence=boundary_convergence(means,boundaries,mids),eligible_conditions=len(labels)))
    return rows
