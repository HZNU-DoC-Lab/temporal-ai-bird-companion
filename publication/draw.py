"""Build the review edition from archived measurements. No network or model fitting."""
from pathlib import Path
import sys, json, textwrap
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

P = Path(__file__).resolve().parent
R = P.parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else R/'outputs/publication'
for name in ('source','figures','tables'):
    (OUT/name).mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none',
                     'svg.hashsalt':'Birds20261219','axes.spines.top':False,'axes.spines.right':False})
ink, jade, orange, gray = '#142F46','#007C77','#B1502B','#546B7C'
meta={'CreationDate':None,'ModDate':None,'Creator':'Temporal AI Birds'}
def data(name):
    return pd.read_csv(R/'data'/(name+'.tsv'),sep='\t')
def frozen(name):
    return pd.read_csv(P/'frozen'/(name+'.tsv'),sep='\t')
def js(n):
    return json.loads((P/'frozen'/(n+'.json')).read_text(encoding='utf8'))
def save(d,n):
    d.to_csv(OUT/(n+'.csv'),index=False,lineterminator='\n',float_format='%.12g')
def check(label,value):
    if not value: raise ValueError(label)
    checks.append([label,'pass'])
def eq(label,a,b):
    np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8,err_msg=label)
    check(label,True)
checks=[]; panels=[]; figures=[]
arch={'gru':'GRU','lstm':'LSTM','rate_rnn':'rate-RNN','tcn':'TCN'}
features={'boundary_convergence':'Boundary','rotationality':'Rotation','sequentiality':'Sequence',
          'temporal_scaling_gamma':'Scaling','trajectory_closure':'Closure','participation_ratio':'Dimension',
          'window_endpoint_distance':'Endpoint'}
def panel(title,units,source,rows):
    return title,units,source,list(rows)
def series(df,label,col,lo=None,hi=None,factor=1):
    for _,v in df.iterrows():
        yield (label(v),factor*v[col],factor*v[lo] if lo else None,factor*v[hi] if hi else None)
def figure(num,title,scope,note,*parts):
    fig=plt.figure(figsize=(11,6.1),facecolor='white')
    fig.text(.045,.929,'TEMPORAL AI BIRDS     /     '+num+'     •     '+scope.upper(),color=jade,weight='bold',fontsize=10)
    fig.text(.045,.84,title,color=ink,weight='bold',fontsize=18)
    for i,(subtitle,units,src,rows) in enumerate(parts):
        key=num+'ab'[i]
        df=pd.DataFrame(rows,columns=['label','estimate','lower','upper'])
        check(key+' unique finite endpoint',df.label.is_unique and len(df)>0 and np.isfinite(df.estimate).all())
        df['unit']=units;df['source']=src
        if num=='S5' and i==1:df['source']='tables/T5-human.csv'
        src=df.source.iloc[0]
        save(df,'source/'+key);panels.append([key,title,subtitle,scope,src,len(df),units,note])
        l=.045+i*.49
        fig.text(l,.745,'AB'[i]+'    '+subtitle,fontsize=12,weight='bold',color=ink)
        ax=fig.add_axes([l+.135,.257,.286,.436])
        low=min(0,df[['estimate','lower']].min().min());high=max(0,df[['estimate','upper']].max().max())
        span=high-low or 1
        for j,r in df.iterrows():
            val=r.estimate; clr=jade if val>=0 else orange
            ax.plot([0,val],[j,j],lw=2,color=clr,alpha=.4)
            if pd.notna(r.lower):
                ax.plot([r.lower,r.upper],[j,j],color=ink,lw=1.6)
            ax.scatter(val,j,color=clr,s=45,zorder=4,edgecolor='white',linewidth=.7)
            ax.text(high+span*.05,j,f'{val:.3f}' if abs(val)<10 else f'{val:.2f}',va='center',fontsize=9,color=ink)
        ax.set_xlim(low-.04*span,high+.31*span);ax.set_ylim(len(df)-.45,-.55)
        ax.set_yticks(range(len(df)),df.label,fontsize=9);ax.tick_params(length=0,pad=5,labelcolor=ink)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5));ax.tick_params(axis='x',labelsize=8)
        ax.spines[['left','bottom']].set_visible(False);ax.set_axisbelow(True)
        ax.grid(axis='x',color='#DDE6EB',linewidth=.6);ax.axvline(0,color=gray,lw=.7)
        ax.set_xlabel(units,color=gray,fontsize=9)
    fig.text(.045,.045,textwrap.fill(note,132),fontsize=10,color=ink,linespacing=1.5,va='bottom')
    for ext in ('pdf','svg','png'):
        fig.savefig(OUT/'figures'/(num+'.'+ext),dpi=220,metadata=meta if ext=='pdf' else {'Date':None} if ext=='svg' else {})
    figures.append((num,title))
    if num.startswith('S'):supp.savefig(fig)
    plt.close(fig)

p=data('primary'); m=p.query('scope=="all"').set_index('architecture')
e=data('effects').query('spec in ["P0","P1_adjusted"]').copy()
b=data('behavior_summary'); a=data('paired_behavior')
ctrl=data('controls'); h=data('H2-decomposition').query('metric=="all6"')
tau=data('tau-effects'); mo=data('H4-intervention-main-table')
clock=data('paired'); her=frozen('Herbst'); eeg=frozen('versus-shuffle'); x=frozen('contrast')
pre=frozen('prelick-summary'); fm=js('fmri'); pair=js('paired')
blocks=pd.read_csv(R/'results/blocks.csv')
eq('full MAE gain',100*(1-m.D_NA/m.D),m.reduction_percent)
eq('representative gain',100*(1-e.demand/e.base),e.gain_pct)
check('distinct architecture cells',not e.duplicated(['panel','arch','spec']).any() and len(e)==14 and e.cells.eq(12).all())
check('distinct representative positions',len(a)==192 and not a.duplicated(['arch','cell','seed']).any())
for r in b.itertuples():
    u=a[a.arch==r.arch]
    if r.panel=='four':u=u[u.seed==0]
    eq(r.panel+' '+r.arch+' denominators',[len(u),u.detected.sum(),u.expected.sum(),u.all_requested.sum(),u.trials.sum(),u.detected.gt(0).sum()],
       [r.models,r.hits,r.targets,r.all_trials,r.trials,r.detected_models])
    eq(r.panel+' '+r.arch+' conditional timing',u.mean_abs_s.mean(),r.conditional_s)
eq('control model counts',ctrl.actual_unique_models.sum(),160)
eq('distinct matched blocks',blocks.groupby('panel').joint_range.sum().loc[['four','three']],[0,11])
eq('mouse cohort identity',mo.set_index('intervention').loc[pre.arm].independent_animals,pre.animals)
eq('EEG decomposition',eeg.model-eeg.mean_shuffle,eeg.excess)
eq('EEG four-feature weights',eeg.query('metric!="all4"').excess.mean(),eeg.query('metric=="all4"').excess.iloc[0])
for r in x.itertuples():
    eq('paired EEG '+r.method,[r.mae,pair['model']['mae']-r.mae],[pair[r.method]['mae'],pair[r.method]['excess']])
for r in frozen('phase-effects').itertuples():
    u=clock[(clock.ms=='overall')&(clock.endpoint==r.metric)].iloc[0]
    eq('clock '+r.metric,[u.CC_minus_SC,u.descriptive_lo,u.descriptive_hi],[r.diff,r.lo,r.hi])
eq('fMRI event contrast',fm['pain']-fm['neutral'],fm['delta_s'])
eq('Herbst source n',her.pairs,[js('origin')['Herbst']['result']['people']]*3)
eq('Herbst target durations',sorted(her.seconds),[1.6,2.4,3.6])
for k in ['relative3_minus1','low','high']:her[k+'_s']=her[k]*her.seconds
save(b,'tables/T1-behavior');save(e,'tables/T2-architectures')
save(h,'tables/T3-transfer');save(tau,'tables/T4-tau')
save(her,'tables/T5-human');save(frozen('matched-coverage'),'tables/T6-coverage')
save(ctrl,'tables/T7-controls')
save(pd.DataFrame([dict(reference=k,**v,low=v['interval'][0],high=v['interval'][1]) for k,v in pair.items()]).drop(columns='interval'),'tables/T8-eeg')
save(pd.DataFrame([{**fm,'low':fm['interval'][0],'high':fm['interval'][1]}]).drop(columns=['slices','interval']),'tables/T9-fmri')
save(mo.merge(pre,left_on='intervention',right_on='arm',validate='one_to_one'),'tables/T10-mouse')
def behavior(panel_id,col,factor):
    return series(b[b.panel==panel_id],lambda v:arch[v.arch],col,factor=factor)
def effect(panel_id,spec):
    return series(e[(e.panel==panel_id)&(e.spec==spec)],lambda v:arch[v.arch],'gain_pct')
def by_model(df,col,labels):
    return [(labels[k]+' / '+arch[v.architecture],v[col],None,None) for k,g in df.groupby('family') for v in g.itertuples()]
figure('F1','Detecting a target and timing it accurately are distinct outcomes','H1   /   12 conditions, seed 0',
       'Each architecture contributes 12 models and 4,800 target events. Panel A retains misses. Panel B averages model errors only where a detection exists. Different detection rates change which events contribute.',
       panel('Target detection','% of targets','data/behavior_summary.tsv',behavior('four','hit_rate',100)),
       panel('Error given a detection','Mean absolute error (ms)','data/behavior_summary.tsv',behavior('four','conditional_s',1000)))
figure('F2','Task information improves held-out predictions in the large grid','H1   /   4,160 models, five seeds',
       'Template terms are held fixed. Count and cue information enter together in the full model. The five folds hold out whole task groups. Positive reductions indicate smaller errors.',
       panel('Model inputs','Standardized MAE','data/primary.tsv',[(arch[k]+' / '+lab,v[col],None,None) for k,v in m.iterrows() for col,lab in [('D','time'),('D_A','+ cue'),('D_N','+ count'),('D_NA','+ both')]]),
       panel('Reduction by fold','Error reduction (%)','data/primary.tsv',series(p[p.scope=='fold'].sort_values(['architecture','value']),lambda v:arch[v.architecture]+' / '+str(int(v.value)+1),'reduction_percent')))
figure('F3','The gain depends on architecture and comparison set','H1   /   12 shared conditions',
       'Each dot compares demand with duration before behavior adjustment. TCN has one seed. The recurrent comparison uses five seeds per condition. The rate-RNN set includes one independent checkpoint evaluation.',
       panel('Four architectures, seed 0','Error reduction (%)','data/effects.tsv',effect('four','P0')),
       panel('Three architectures, five seeds','Error reduction (%)','data/effects.tsv',effect('three','P0')))
figure('F4','The frozen mapping loses to the mean in both public samples','H2   /   six metrics',
       'The DMFC sample has one animal, one record and seven contexts. EEG uses 15 participants. Lines indicate the central 95% of 1,000 shuffled losses. These are reference distributions, not confidence intervals.',
       *[panel(title,'Standardized MAE','data/H2-decomposition.tsv',[(lab,v[k],None,None) for k,lab in [('mean','Mean'),('duration','Duration'),('gp','Demand GP')]]+[('Shuffle median',v.null_median,v.null_low,v.null_high)]) for title,v in [('Macaque DMFC',h.set_index('dataset').loc['DMFC']),('Human EEG',h.set_index('dataset').loc['EEG15'])]])
bird=data('birds')
figure('F5','Timing after cue removal and timing within song','H3 and H2   /   distinct observations',
       'A. Continuation minus synchronization. Intervals resample 238 clock groups, not independent animals. B. Held-out song correlations describe four recordings. Neither panel directly tests transfer between tasks.',
       panel('Macaque intervals','Interval change (ms)','data/H3-tempo.tsv',series(data('H3-tempo'),lambda v:str(int(v.ms))+' ms','CC_minus_SC','descriptive_lo','descriptive_hi')),
       panel('Song timing','Held-out correlation','data/birds.tsv',series(bird,lambda v:v.series,'r')))
def mouse_rows():
    for v in mo.itertuples():
        arm='ALM' if v.intervention.startswith('ALM') else 'D1'
        yield arm+' / lick',v.behavior_delay_seconds,v.behavior_ci_low,v.behavior_ci_high
        yield arm+' / neural',v.neural_progress_seconds,v.neural_ci_low,v.neural_ci_high
figure('F6','Mouse interventions and model time constants','H4   /   separate perturbations',
       'A. Animal-weighted 95% intervals for ALM (11 mice) and D1 (6 mice). B. Change from multiplier 1 in 60 models. Lines show the range after omitting each condition. Model effects do not identify the animal mechanism.',
       panel('Mouse intervention minus control','Seconds','data/H4-intervention-main-table.tsv',mouse_rows()),
       panel('Model detection change','Percentage points','data/tau-effects.tsv',series(tau[tau.metric=='event_fraction'],lambda v:str(v.multiplier)+'x','mean_change','leave_one_cell_out_min','leave_one_cell_out_max',100)))
cov=frozen('matched-coverage').query("tier=='common_window' and variant=='matched16_trials4'")
labels=['HVC numeric','HVC ordered','GRU','LSTM','rate-RNN','TCN','EEG','DMFC','ALM','D1','RA']
names=dict(zip(['HVC_numeric','HVC_ordered123','artificial_gru','artificial_lstm','artificial_rate_rnn','artificial_tcn','human_eeg_openneuro_ds004579_v1','macaque_dmfc_dandi_000130','mouse_opto_ALM_silencing','mouse_opto_bilateral_D1SPN_inhibition','songbird_ra_dandi_001046'],labels))
figure('F7','Common measurement windows across systems','H2   /   historical coverage snapshot',
       'Each estimate uses 16 channels and four trials per split. Labels give observed units. Both HVC rows reuse recordings. Lines show unit quantiles, not uncertainty of a mean. Table T6 includes all variants.',
       *[panel(features[k],'Mean across units','frozen/matched-coverage.tsv',series(cov[cov.metric==k],lambda v:names[v.dataset]+' '+str(int(v.units)), 'mean','p025','p975')) for k in ['rotationality','participation_ratio']])


supp=PdfPages(OUT/'Supplementary_Information.pdf',metadata=meta)
metric=p.query("scope=='metric'")
figure('S1','Prediction gains differ across geometric features','H1   /   five-seed grid',
       'Each dot compares the joint count and cue model with duration. Sequentiality improves most in both families. Boundary convergence is harder to predict in GRU after adding task information.',
       *[panel(arch[k],'Error reduction (%)','data/primary.tsv',series(metric[metric.architecture==k],lambda v:features[v.metric],'reduction_percent')) for k in m.index])
short={'explicit_target_position':'Position','explicit_tempo':'Tempo','fixed_tempo':'Fixed','primary':'Primary','untrained':'Untrained'}
figure('S2','Frozen predictors on matched training controls','H1   /   32 reference models and 128 controls',
       'Each family includes 16 models per architecture. Original predictors are applied without refitting. Gains on untrained models show why prediction alone does not establish successful learning.',
       *[panel(arch[k],'Error reduction (%)','data/controls.tsv',series(ctrl[ctrl.architecture==k],lambda v:short[v.family],'reduction_percent')) for k in m.index])
mech=pd.read_csv(R/'results/mechanisms.csv');sh=data('task-shuffle').query("scope=='all'")
eq('baseline cells',mech.lowest_fixed_score.sum(),432)
figure('S3','Two controls address different explanations','H1   /   behavior and demand labels',
       'A. Number of cells with the lowest complexity-adjusted score across three behavioral accounts. B. Intact loss and the median and central 95% range after task shuffling. Lower loss is better.',
       panel('Simple mechanisms','Conditions','results/mechanisms.csv',series(mech,lambda v:v.family.replace('_',' '),'lowest_fixed_score')),
       panel('Label shuffle','Standardized MAE','data/task-shuffle.tsv',[(arch[r.architecture]+' / '+k,v,l,u) for r in sh.itertuples() for k,v,l,u in [('intact',r.intact,None,None),('shuffle',r.median,r.null025,r.null975)]]))
figure('S4','Changing the EEG endpoint changes the comparison','H2   /   ds004579, four metrics',
       'Demand loss minus comparator loss. Positive means worse. Left: 14 people with usable data. Right: post hoc within-person change from 3 to 7 s in nine people. Participant bootstrap intervals are unadjusted.',
       panel('Absolute levels vs shuffle','Excess standardized MAE','frozen/versus-shuffle.tsv',series(eeg,lambda v:features.get(v.metric,'All four'),'excess','lo','hi')),
       panel('Change within participants','Excess standardized MAE','frozen/paired.json',[(k,v['excess'],*v['interval']) for k,v in [('Shuffle',pair['shuffle']),('Duration',pair['duration']),('No change',pair['mean'])]]))
figure('S5','Three intervals take longer to reproduce than one','H3   /   Herbst, 23 people, behavior only',
       'Paired differences in total reproduction time. Both panels show the same contrast in different units. Lines are 95% participant bootstrap intervals. Additional button presses and memory load also differ.',
       panel('Relative to target duration','Percentage points','frozen/Herbst.tsv',series(her,lambda v:f"{v.seconds:g} s",'relative3_minus1','low','high',100)),
       panel('Elapsed time difference','Three minus one (ms)','frozen/Herbst.tsv',series(her,lambda v:f"{v.seconds:g} s",'relative3_minus1_s','low_s','high_s',1000)))
figure('S6','Neural delays persist after restricting early licking','H4   /   separate protocols',
       'Neural progress relative to control, with animal bootstrap intervals. The restriction uses post-intervention behavior. It cannot rule out differences in movement preparation or execution.',
       panel('All eligible trials','Change (ms)','data/H4-intervention-main-table.tsv',series(mo,lambda v:'ALM' if v.intervention.startswith('ALM') else 'D1','neural_progress_seconds','neural_ci_low','neural_ci_high',1000)),
       panel('No lick before 1.4 s','Change (ms)','frozen/prelick-summary.tsv',series(pre,lambda v:'ALM' if v.arm.startswith('ALM') else 'D1','seconds','lo','hi',1000)))
figure('S7','The effect of removing cues differs by tempo','H3   /   within continuous timing',
       'Macaque continuation minus synchronization. Lines resample clock groups. They cannot establish independent-animal uncertainty. The same clocks contribute to both panels.',
       *[panel(title,unit,'data/paired.tsv',series(clock[clock.endpoint==k],lambda v:v.ms if v.ms=='overall' else v.ms+' ms','CC_minus_SC','descriptive_lo','descriptive_hi')) for k,title,unit in [('mean_interval_ms','Interval change','Milliseconds'),('Hz','Firing rate change','Hz')]])
figure('S8','Song timing survives comparison with time controls','H2   /   three HVC series and one RA series',
       'Positive values mean higher held-out correlation with the original sequence. The contrasts describe each recording. They do not establish a regional difference or an independent transfer advantage.',
       *[panel(title,'Difference in correlation','data/birds.tsv',[(v.series,v.r-getattr(v,k),None,None) for v in bird.itertuples()]) for k,title in [('reverse','Original minus reversed'),('shift','Original minus shifted')]])
msg=[]
for k in ('four','three'):
    sub=blocks[blocks.panel==k];msg.append(f'{int(sub.joint_range.sum())}/{len(sub)}')
figure('S9','Behavior adjustment relies on extrapolation','H1   /   matched tasks, unequal performance',
       f'Common performance support covers {msg[0]} four-way and {msg[1]} recurrent condition-seed blocks. Dots use adjusted regressions across all conditions. No fully matched estimate is available.',
       panel('Four architectures, seed 0','Adjusted reduction (%)','data/effects.tsv',effect('four','P1_adjusted')),
       panel('Three architectures, five seeds','Adjusted reduction (%)','data/effects.tsv',effect('three','P1_adjusted')))
supp.close()
save(pd.DataFrame(panels,columns=['id','figure','endpoint','scope','input','rows','units','interpretation']),'panels')
br=frozen('Breska')
check('Breska behavioral cells',not br.duplicated(['mode','cue','target','valid']).any() and br.responses.le(br.trials).all())
eq('Breska behavioral trials',br.trials.sum(),js('origin')['Breska']['result']['trials'])
save(br,'tables/T11-breska')
save(eeg,'tables/T12-eeg-levels')
save(pd.DataFrame(checks,columns=['comparison','status']),'checks')
index=['# Temporal AI Birds | Figure atlas','',
       '[Supplementary Information](Supplementary_Information.pdf) · [Panel data](panels.csv) · [Checks](checks.csv) · [Tables and methods](CONSISTENCY.md) · [Rebuild](../reproducibility/README.md)','',
       'Review edition · 19 December 2026. These are new renderings from archived estimates. The original project gallery uses F01–F12. F1–F7 follow the seven paper themes. S1–S9 are indexed within this edition.','',
       '| ID | Scientific comparison | Source data | Exports |','|---|---|---|---|']
for k,t in figures:
    exports=' · '.join(f'[{s.upper()}](figures/{k}.{s})' for s in ['pdf','svg','png'])
    index.append(f'| {k} | {t} | [a](source/{k}a.csv) · [b](source/{k}b.csv) | {exports} |')
index+=['','![Representative architectures](figures/F3.png)','','![Herbst behavior](figures/S5.png)','','![EEG endpoints](figures/S4.png)']
(OUT/'README.md').write_text('\n'.join(index)+'\n',encoding='utf8',newline='\n')
print(len(figures),'figures',len(panels),'panels',len(checks),'comparisons')
