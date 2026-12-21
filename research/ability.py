"""CPU-only reanalysis of sealed rows. Run through analysis.py using the exported model summaries."""
import io, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from research.frozen_ridge import fit_predict,select_penalty,X
M=['rotationality','participation_ratio','sequentiality','boundary_convergence','trajectory_closure','temporal_scaling_gamma']
V=['any_event','event_fraction','error_mass']
A=['gru','lstm','rate_rnn','tcn']
def same(a,b):
 np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10,equal_nan=True)
def readzip(z,name):
 return pd.read_csv(io.BytesIO((z/(name+'.tsv')).read_bytes()),sep='\t')
def cv(v,scope,arch,ref):
 f=v[v.arch==arch].groupby(['cell','condition_group','outer_fold','recurrence_depth','anchoring_probability','sequence_template'],as_index=False)[M+V+['actual_full']].mean()
 y=f[M].values;fold=f.outer_fold.values;g=f.condition_group.values
 rows=[]
 for k in sorted(set(fold)):
  tr=fold!=k;te=~tr
  assert not set(g[tr])&set(g[te])
  for adj in [False,True]:
   res=[];penalties=[]
   for demand in [False,True]:
    x=X(f,demand)
    if adj:x=np.column_stack((x,f[V].to_numpy()))
    p=select_penalty(x[tr],y[tr],g[tr],20260929+int(k))
    pred,_,scale=fit_predict(x[tr],y[tr],x[te],p)
    res.append(abs(y[te]-pred)/scale);penalties.append(p)
   for j,cell in enumerate(f.cell[te]):
    for l,key in enumerate(M):
     rows.append([scope,arch,cell,k,key,'P1_adjusted' if adj else 'P0',*penalties,res[0][j,l],res[1][j,l]])
 d=pd.DataFrame(rows,columns=['panel','arch','cell','fold','metric','model_spec','base_penalty','demand_penalty','base','demand'])
 d['delta']=d.demand-d.base
 x=ref[(ref['mode']=='within')&(ref.arch==arch)].rename(columns={'condition':'cell','duration':'base'})
 assert x.group.nunique()==len(f) and set(x.cell)==set(f.cell)
 cols=['cell','fold','metric']
 same(x.sort_values(cols)[['base','demand']],d[d.model_spec=='P0'].sort_values(cols)[['base','demand']])
 return d
def geom(v,arches,scope):
 def fit(q):
  g=q[['cell','seed']].apply(tuple,axis=1)
  def center(a):
   a=pd.DataFrame(a)
   return (a-a.groupby(g).transform('mean')).values
  y=center(q[M]);b=center(q[V]);a=center(pd.get_dummies(q.arch,dtype=float)[arches[1:]])
  t=center(np.log(q.actual_full))
  def regress(*parts):
   x=np.column_stack(parts)
   coef,_,rank,_=np.linalg.lstsq(x,y,rcond=None)
   return coef,((y-x@coef)**2).sum(0),rank
  raw,_,rr=regress(t,a)
  _,rs,ra=regress(t,b)
  _,ar,_=regress(t,a)
  beta,ss,rank=regress(t,b,a)
  n=len(arches)-1
  if rank-ra!=n:beta[:]=np.nan
  if rr-n!=np.linalg.matrix_rank(t):raw[:]=np.nan
  denom=(y*y).sum(0);denom[denom<1e-18]=np.nan
  return np.vstack([raw[-n:],beta[-n:],(rs-ss)/denom,(ar-ss)/denom])
 z=fit(v)
 jack=np.stack([fit(v[v.cell!=c]) for c in sorted(v.cell.unique())])
 rows=[]
 labels=[(s,a+' minus gru') for s in ('duration','adjusted') for a in arches[1:]]+[('unique_R2','architecture'),('unique_R2','behavior')]
 for i,(spec,name) in enumerate(labels):
  for j,m in enumerate(M):
   a=jack[:,i,j]
   rows.append([scope,spec,name,m,z[i,j],np.min(a),np.max(a),np.isfinite(a).sum(),len(a)])
 return pd.DataFrame(rows,columns=['panel','spec','contrast','metric','estimate','drop_cell_min','drop_cell_max','estimable_deletions','cells'])
def calculate(q,z):
 support=readzip(z,'support').set_index('scope')
 panels=[];blocks=[];coeff=[];errs=[];agg=[];ranges=[]
 def basic(v,scope):
  for a,x in v.groupby('arch'):
   panels.append([scope,a,len(x),x.cell.nunique(),x.seed.nunique(),int(x.any_event.sum()),int((x.all_requested>0).sum()),x.all_requested.sum(),x.trials.sum(),x.detected.sum(),x.expected.sum(),x.detected.sum()/x.expected.sum(),x.mean_abs_s.mean(),x.mean_abs_normalized.mean()])
 q=q.sort_values(['cell','seed','arch']).reset_index(drop=True)
 basic(q,'all_available')
 for scope,arches,seeds in [('four',A,1),('three',A[:3],5)]:
  v=q[q.arch.isin(arches)&(q.seed<seeds)].copy()
  size=v.groupby('cell').size()
  cells=set(size[size==len(arches)*seeds].index)
  assert cells==set(support.loc[scope,'conditions'].split(','))
  v=v[v.cell.isin(cells)].copy()
  assert (v.groupby(['cell','seed'])[['seconds','N','A','sequence_template','outer_fold','expected','trials']].nunique()==1).all().all()
  basic(v,scope)
  v['support']=v.detected>0
  for key in ['event_fraction','mean_abs_normalized']:
   w=v[v.detected>0].groupby('arch')[key]
   lo,hi=(w.min().max(),w.max().min()) if len(w)==len(arches) else (np.nan,np.nan)
   v['support'] &= v[key].between(lo,hi)
   for a,x in w:ranges.append([scope,key,a,x.min(),x.max(),lo,hi])
  for (cell,seed),x in v.groupby(['cell','seed']):
   pos=bool(x.any_event.all())
   blocks.append([scope,cell,seed,len(x),pos,bool(x.support.all()),pos and x[['event_fraction','mean_abs_normalized']].drop_duplicates().shape[0]==1,x.eval_seed.nunique(),x.actual_full.min(),x.actual_full.max()])
  coeff.append(geom(v,arches,scope))
  ref=readzip(z,'errors-'+scope)
  for arch in arches:
   d=cv(v,scope,arch,ref);errs.append(d)
   for mode,col in [('P0',None),('P1_adjusted',None),('positive',4),('overlap',5)]:
    keep=cells if col is None else {c for c in cells if all(b[col] for b in blocks if b[0]==scope and b[1]==c)}
    r=d[(d.model_spec==('P1_adjusted' if mode=='P1_adjusted' else 'P0'))&d.cell.isin(keep)]
    h=r.groupby(['cell','fold'])[['base','demand','delta']].mean()
    assert len(h)==len(keep)
    fd=h.delta.groupby(level=1).mean()
    a,b,e=h.mean().values
    agg.append([scope,arch,mode,len(h),len(fd),a,b,e,100*(1-b/a) if a>0 else np.nan,fd.min(),fd.max(),int((h.delta<0).sum())])
 def frame(rows,cols):return pd.DataFrame(rows,columns=cols.split())
 return {'paired_behavior':q,'behavior_summary':frame(panels,'panel arch models cells n_seeds detected_models complete_models all_trials trials hits targets hit_rate conditional_s conditional_relative'),
 'blocks':frame(blocks,'panel cell seed models all_positive joint_range exact eval_streams time_min time_max'),
 'support_ranges':frame(ranges,'panel variable arch low high intersect_low intersect_high'),
 'geometry':pd.concat(coeff,ignore_index=True),'predictions':pd.concat(errs,ignore_index=True),
 'effects':frame(agg,'panel arch spec cells folds base demand delta gain_pct fold_min fold_max improved')}
