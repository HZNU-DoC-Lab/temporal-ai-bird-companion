"""Outcome-faithful, animal-level inference for the revised mouse intervention.

No model time constants enter this module. FirstLick in DANDI 001610 is already
cue-relative (unlike its spike_times); do not subtract CueOnset again.
"""
import numpy as np
import pandas as pd


def restricted_lick_time(first_lick, no_lick, horizon=5.0):
    first=np.asarray(first_lick,dtype=float)
    none=np.asarray(no_lick,dtype=bool)
    if first.shape!=none.shape or horizon<=0: raise ValueError('Invalid lick input')
    if np.any(np.isfinite(first) & (first<0)): raise ValueError('Negative cue-relative lick time')
    if np.any(~np.isfinite(first) & ~none): raise ValueError('Missing lick without explicit no-lick flag')
    # NoLick is the source response indicator, not an excuse to impute a time.
    # Infinite/absent event times are censored at the specified observation horizon.
    event=np.isfinite(first) & (first<=horizon)
    if np.any(none & event): raise ValueError('NoLick conflicts with an observed lick')
    return np.where(event,first,horizon),~event


def validate_trials(frame):
    required=['subject','session','intervention','block','trial','treated','primary_session',
              'restricted_lick_seconds','no_lick_by_horizon','good_trial']
    if any(k not in frame for k in required): raise ValueError('Missing canonical optogenetic columns')
    if frame.empty or frame[required].isna().any().any(): raise ValueError('Empty or missing optogenetic data')
    if frame.duplicated(['subject','session','trial']).any(): raise ValueError('Duplicate trial identities')
    if not frame.treated.isin([False,True]).all(): raise ValueError('Invalid intervention indicator')
    if not np.isfinite(frame.restricted_lick_seconds).all(): raise ValueError('Nonfinite restricted lick time')
    if (frame.groupby(['subject','session']).intervention.nunique()>1).any(): raise ValueError('Mixed intervention within session')


def paired_blocks(frame, minimum_per_arm=2):
    """Pairs within actual contiguous delay blocks; missing arms are not zeros."""
    validate_trials(frame)
    included=[]; excluded=[]
    for key,group in frame.groupby(['intervention','subject','session','block'],sort=True):
        control=group[~group.treated.astype(bool)]
        treated=group[group.treated.astype(bool)]
        row=dict(zip(['intervention','subject','session','block'],
                     [v.item() if isinstance(v,np.generic) else v for v in key]))
        row.update(n_control=len(control),n_treated=len(treated),weight=len(group))
        if min(len(control),len(treated))<minimum_per_arm:
            excluded.append(dict(row,reason='Insufficient within-block treatment/control overlap')); continue
        row['control_values']=control[['restricted_lick_seconds','no_lick_by_horizon']].to_numpy(float)
        row['treated_values']=treated[['restricted_lick_seconds','no_lick_by_horizon']].to_numpy(float)
        included.append(row)
    return included,excluded


def _session_delta(blocks,rng=None):
    values=[]; weights=[]
    # Conditional on observed blocks, resample trials within arms. Block weights
    # and treatment counts stay fixed; don't bootstrap away a missing arm.
    for b in blocks:
        c=b['control_values']; t=b['treated_values']
        if rng is not None:
            c=c[rng.integers(len(c),size=len(c))]; t=t[rng.integers(len(t),size=len(t))]
        values.append(t.mean(0)-c.mean(0)); weights.append(b['weight'])
    return np.average(values,axis=0,weights=weights)


def behavioral_summary(frame,replicates=2000,seed=20260929):
    """Animal -> sessions -> within-block trials bootstrap, equal animal weights."""
    if replicates<100: raise ValueError('At least 100 bootstrap replicates required')
    blocks,excluded=paired_blocks(frame)
    if not blocks: raise ValueError('No estimable paired blocks')
    rng=np.random.default_rng(seed); groups={}
    for b in blocks:
        groups.setdefault(b['intervention'],{}).setdefault(b['subject'],{}).setdefault(b['session'],[]).append(b)
    results={}
    for intervention,animals in groups.items():
        names=sorted(animals)
        subject_deltas={name:np.mean([_session_delta(b) for b in animals[name].values()],axis=0) for name in names}
        point=np.mean(list(subject_deltas.values()),axis=0)
        boot=[]
        if len(names)>=2:
            for _ in range(replicates):
                sampled=[]
                for name in rng.choice(names,size=len(names),replace=True):
                    sessions=list(animals[name].values())
                    sampled.append(np.mean([_session_delta(sessions[i],rng) for i in rng.integers(len(sessions),size=len(sessions))],axis=0))
                boot.append(np.mean(sampled,axis=0))
        ci=np.quantile(boot,[.025,.975],axis=0).T.tolist() if boot else [None,None]
        results[intervention]=dict(independent_animals=len(names),sessions=sum(len(a) for a in animals.values()),
            delta_restricted_mean_lick_seconds=float(point[0]),delta_no_lick_probability=float(point[1]),
            ci95_restricted_mean_lick_seconds=ci[0],ci95_no_lick_probability=ci[1],
            subject_deltas={k:v.tolist() for k,v in subject_deltas.items()},
            population_inference='animal-level hierarchical bootstrap' if boot else 'descriptive only: one animal')
    return dict(interventions=results,excluded_blocks=excluded,bootstrap_replicates=replicates,
        independent_unit='animal',estimand='stimulated minus control, within delay block; then session and animal aggregation',
        across_intervention_comparison='different animal cohorts; not a randomized contrast between brain regions',
        excludes_temperature_claims=True)
