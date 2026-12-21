"""Publication extension. Run from the repository root with Python 3.11+."""
from pathlib import Path
import csv, hashlib, shutil, subprocess, sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t
import fitz

root=Path(__file__).resolve().parents[1]
pub=root/'publication'
human=root/'data/figures/human'
out=Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=False)
figs=out/'figures'
tables=out/'tables'
src=out/'source'
for d in (src,figs,tables): d.mkdir()
def read(p): return pd.read_csv(p,sep='\t' if p.suffix=='.tsv' else ',')
def close(x,y): np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-11)
def holm(x):
    p=np.array(x)
    k=np.argsort(p)
    return np.minimum(1,np.maximum.accumulate(p[k]*np.arange(len(p),0,-1)))[np.argsort(k)]
def save(d,p): d.to_csv(p,index=False,lineterminator='\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for r in read(root/'data/figures/index.csv').itertuples():
    p=root/r.path
    if sha(p)!=r.sha256 or read(p).shape!=(r.rows,r.columns):raise ValueError(r.path)
from tempfile import TemporaryDirectory
temp=TemporaryDirectory()
legacy=Path(temp.name)
subprocess.run([sys.executable,'-B',str(pub/'draw.py'),str(legacy)],check=True)
for name,d in [('tables',tables),('source',src),('figures',figs)]:
    for f in (pub/name).glob('*.*'):
        new=legacy/name/f.name
        if f.suffix=='.csv':pd.testing.assert_frame_equal(read(f),read(new),check_dtype=False)
        if f.suffix=='.pdf':
            with fitz.open(f) as orig,fitz.open(new) as redo:
                if orig[0].get_text().split()!=redo[0].get_text().split():raise ValueError(f)
        shutil.copyfile(f,d/f.name)
temp.cleanup()

def tab(i): return read(next(tables.glob('T%d-*.csv'%i)))
def pooled(k):
    a=read(human/(k+'_scores.csv'))
    return a[a.context=='pooled'].assign(dataset=k.upper())
s=pd.concat([pooled(k) for k in ['eeg','meg']],ignore_index=True)
null=pd.concat([read(human/(k+'_null.csv')).assign(dataset=k.upper()) for k in ['eeg','meg']])
if null.duplicated(['dataset','mode','shuffle']).any(): raise ValueError('Duplicate shuffle')
for r in s.itertuples():
    a=null[(null.dataset==r.dataset)&(null['mode']==r.mode)].mae
    close(np.quantile(a,[.025,.5,.975]),[r.null025,r.null50,r.null975])
    for k in ['mean','total','duration']:close(r.model-getattr(r,k),getattr(r,'vs_'+k))
s['draws']=[len(null[(null.dataset==r.dataset)&(null['mode']==r.mode)]) for r in s.itertuples()]
save(s,tables/'T13-calibration.csv')
d=read(human/'meg_duration.csv')
if d.duplicated(['metric','total','mode']).any():raise ValueError('Duplicate contrast')
for k,g in d.groupby('mode'):
    close(holm(g.p),g.holm12)
    df=g.n-(1 if k=='paired' else 2)
    se=(g.high-g.low)/(2*t.ppf(.975,df))
    close(t.sf(abs(g.effect/se),df)*2,g.p)
close(holm(d.p),d.holm24)
save(d,tables/'T14-pairs.csv')
# Aggregate extraction in the public-data workspace, no trial or person identifiers.
rows=[l.strip('|').split('|') for l in (pub/'EVIDENCE.md').read_text(encoding='utf8').splitlines() if l.startswith('|') and l[1].isdigit()]
times=pd.DataFrame([r for r in rows if len(r)==8],columns='total people one three meg_n meg_one meg_three trials'.split()).astype(float).sort_values('total')
e=d[d.metric=='window_endpoint_distance'].sort_values('total')
paired=e[e['mode']=='paired']
close(times.total,paired.total)
close(times.three-times.one,tab(5).sort_values('seconds').relative3_minus1_s)
close(times.meg_three-times.meg_one,paired.dt)
close(times.meg_n,paired.n)
signs=pd.DataFrame([r for r in rows if len(r)==5],columns=['total','n','positive','average','median']).astype(float)
close(signs.average,paired.effect)
close(signs.total,paired.total)
close(signs.n,paired.n)
times=times.merge(signs.drop(columns='n'),on='total',validate='1:1')
save(times,tables/'T15-times.csv')
main=read(root/'data/primary.tsv')
main=main[(main.scope=='all')&(main.metric=='all6')]
close(100*(1-main.D_NA/main.D),main.reduction_percent)
a=tab(2)
close(100*(1-a.demand/a.base),a.gain_pct)
m=tab(10)
co=read(root/'data/cohorts.tsv').set_index('intervention').loc[m.intervention]
close(co.behavior_s,m.behavior_delay_seconds)
close(co.progress_s,m.neural_progress_seconds)
tau=tab(4).query("metric=='event_fraction'")
close(tau.mean_change*100,read(src/'F6b.csv').estimate)
ink,jade,rust,gray='#142F46','#007C77','#B1502B','#546B7C'
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'birds20','axes.spines.top':False,'axes.spines.right':False,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':gray,'xtick.color':ink,'ytick.color':ink,'font.size':10})
info=[]
def start(id,title,scope,foot,n=2):
    global fig,axes,curr
    curr=id
    fig,axes=plt.subplots(1,n,figsize=(11,6.1),squeeze=False)
    axes=axes[0]
    fig.subplots_adjust(top=.70,bottom=.22,left=.102,right=.965,wspace=.39)
    fig.text(.05,.92,id+'     /     '+scope,color=jade,weight='bold')
    fig.text(.05,.835,title,size=17,weight='bold')
    fig.text(.05,.053,foot,color=gray,size=10)
def panel(i,title,df,unit,desc):
    x=axes[i]
    x.set_title(chr(i+65)+'    '+title,loc='left',fontsize=11,weight='bold',pad=12)
    file=curr+chr(97+i)
    save(df,src/(file+'.csv'))
    info.append(dict(id=file,figure=fig.texts[1].get_text(),endpoint=title,scope=fig.texts[0].get_text(),input='source/'+file+'.csv',rows=len(df),units=unit,interpretation=desc))
    return x
def end():
    for ext in ['pdf','svg','png']:
        fig.savefig(figs/(curr+'.'+ext),dpi=360,metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else {})
    plt.close(fig)
def score(k,mode):return s[(s.dataset==k)&(s['mode']==mode)].iloc[0]
def fmt(x):return f'{x:.5f}'
def shift(k):
    f=score(k,'frozen'); c=score(k,'scale')
    return 100*(1-c.model/f.model)
start('F4c','How much prediction error survives calibration?','H2     /     Four shared features   •   held-out people',
      'Smaller errors are better. The duration-only estimate can coincide with the network prediction. See T13 for uncertainty.')
for i,k in enumerate(['EEG','MEG']):
    df=s[s.dataset==k];r=df.iloc[0]
    x=panel(i,f'{k}   /   {r.people} people, {r.cells} cells',df,'MAE',
        f'After fitting the scale on other people, AI error falls by {shift(k):.1f}% relative to its frozen value. This change includes the fitted intercept. Compare the recalibrated baselines in the same column.')
    for field,marker,color,label,dx in [('mean','s',gray,'Mean',-.18),('total','^',rust,'Total time',0),('model','o',jade,'AI',.18)]:
        z=np.arange(len(df))+dx
        x.vlines(z,0,df[field],color=color,lw=2)
        x.plot(z,df[field],marker,ms=8,color=color,label=label)
    x.set_xticks(range(len(df)),[{'frozen':'Frozen','scale':'Scale','scale_cue':'Scale + cue'}[v] for v in df['mode']])
    x.set_xlim(-.55,len(df)-.45);x.set_ylim(0,max(df.model)*1.18);x.set_ylabel('Mean absolute error')
    x.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=9)
end()
start('F5c','Three intervals took longer to reproduce','H3     /     Within-person contrasts   •   three minus one',
      'Pointwise 95% intervals. The same contrast also adds two presses. The adjusted estimate relies on limited overlap in elapsed time.')
x=panel(0,'Time between first and last press',times,'seconds','Each line links condition means for the same participants. Open symbols show the one-interval task. Filled symbols show three intervals.')
for j,(a1,b1,c1,mark) in enumerate([('one','three',jade,'o'),('meg_one','meg_three',rust,'s')]):
    y=np.arange(len(times))+.10-j*.20
    x.hlines(y,times[a1],times[b1],color=c1,lw=2)
    x.plot(times[a1],y,mark,mfc='white',mec=c1,ms=7)
    x.plot(times[b1],y,mark,color=c1,ms=7,label=['Behavior','MEG trials'][j])
x.set_yticks(range(len(times)),[str(o)+' s' for o in times.total]);x.set_xlabel('Reproduced time (s)');x.margins(y=.25);x.legend(frameon=False,fontsize=9)
x=panel(1,'Distance from start to end',e,'feature units','Circles show paired means. Squares show HC3 regression intercepts for equal elapsed times. Distance is endpoint separation, not distance travelled along the trajectory.')
def forest(x,g):
    for j,(mode,col,mark) in enumerate([('paired',jade,'o'),('duration_HC3',rust,'s')]):
        z=g[g['mode']==mode].sort_values('total')
        x.errorbar(z.effect,np.arange(len(z))+.09-j*.18,xerr=[z.effect-z.low,z.high-z.effect],fmt=mark,color=col,capsize=3,label=['Paired','Adjusted'][j])
    x.set_yticks(range(len(times)),[str(o)+' s' for o in times.total]);x.axvline(0,ls=':',color=gray);x.margins(y=.30)
    x.legend(frameon=False,fontsize=8,ncol=2,loc='upper center')
forest(x,e);x.set_xlabel('Three minus one (feature units)')
end()
start('S10','Where does AI fall among scrambled predictions?','H2     /     Scale calibration   •   same fit for every shuffle',
      'Vertical line = AI. Lower errors lie to the left. Discrete predictions can produce ties. See T13 for frozen and cue-adjusted results.')
for i,k in enumerate(['EEG','MEG']):
    r=score(k,'scale');g=null[(null.dataset==k)&(null['mode']=='scale')]
    x=panel(i,k+'   /   '+str(len(g))+' shuffles',g,'MAE',f'{int(r.null_better)} shuffles had lower error and {int(r.null_tied)} tied the network. Shuffling changes the link to task demands, not the evaluation sample.')
    x.hist(g.mae,bins=26,color=jade,edgecolor='white')
    x.axvline(r.model,color=rust,lw=2,ls='--');x.set_xlabel('Calibrated error');x.set_ylabel('Shuffle count')
    x.ticklabel_format(axis='x',style='plain',useOffset=False);x.locator_params(axis='x',nbins=4)
end()
for num,metrics in [('S11',['window_endpoint_distance','rotationality']),('S12',['participation_ratio','sequentiality'])]:
    start(num,'What changes when elapsed time is held constant?','H3     /     MEG   •   paired differences and regression estimates',
          'Intervals are pointwise. Holm correction covers four features at three durations per analysis. T14 also reports the combined family.')
    for i,metric in enumerate(metrics):
        g=d[d.metric==metric]
        x=panel(i,metric.replace('_',' ').capitalize(),g,'three minus one',f'The smallest Holm-adjusted p across the two separate families for this feature was {g.holm12.min():.4f}. The adjusted analysis estimates a difference at zero extra elapsed time.')
        forest(x,g);x.locator_params(axis='x',nbins=4);x.set_xlabel('Three minus one')
    end()
start('S13','How often did the paired difference have the same sign?','H3 + H4     /     People and mice counted separately',
      'Each count uses within-person or within-mouse contrasts. Counts describe direction and are not additional hypothesis tests.')
x=panel(0,'Greater endpoint distance',times,'people','Three minus one, before elapsed-time adjustment. Bars count people with a positive difference at each target. The same people contribute at each duration.')
x.barh(np.arange(len(times)),times.positive,color=jade,height=.46)
x.set_yticks(range(len(times)),[str(v)+' s' for v in times.total])
for j,r in enumerate(times.itertuples()):x.text(r.positive+.3,j,f'{int(r.positive)}/{int(r.meg_n)}',va='center')
x.set_xlim(0,times.meg_n.max()+2);x.set_xlabel('Participants')
x=panel(1,'Later licking and slower neural progress',co.reset_index(),'mice','Bars count mice with both directional changes in the same protocol. No comparison of absolute effect sizes between people and mice is implied.')
x.barh(np.arange(len(co)),co.both_directions,color=rust,height=.4,hatch='//',edgecolor='white')
x.set_yticks(range(len(co)),['ALM' if 'ALM' in v else 'D1' for v in co.index])
for j,r in enumerate(co.itertuples()):x.text(r.both_directions+.25,j,f'{r.both_directions}/{r.animals}',va='center')
x.set_xlim(0,co.animals.max()+3);x.set_xlabel('Mice')
end()
panels=pd.concat([read(pub/'panels.csv'),pd.DataFrame(info)],ignore_index=True)
save(panels,out/'panels.csv')

# A vector reading edition. Tables retain the original full precision in CSV.
import textwrap, re
W,H=792,612
navy=(.078,.184,.275)
teal=(0,.44,.42)
muted=(.30,.38,.44)
sky=(.914,.955,.964)
docs={}
titles={}
def begin(label):
    global doc
    doc=fitz.open()
    docs[label]=doc
    titles[label]=[]
def put(x,y,txt,size=11,bold=False,col=navy,limit=710):
    txt=str(txt).replace('−','-').replace('×','x').replace('–','-')
    ft='hebo' if bold else 'helv'
    width=fitz.get_text_length(txt,fontname=ft,fontsize=size)
    if y>575 and y<590:raise ValueError(('footer',y,txt))
    if width>limit: size*=limit/width
    if size<6.8:raise ValueError((txt,size))
    pg.insert_text((x,y),txt,fontname=ft,fontsize=size,color=col)
def page(tag,title):
    global pg
    pg=doc.new_page(width=W,height=H)
    titles[list(docs)[-1]].append(title)
    pg.draw_rect(fitz.Rect(0,0,W,6),color=None,fill=teal)
    put(40,34,'TEMPORAL AI BIRDS     /     '+tag.upper(),10,True,teal)
    put(643,34,'20 DECEMBER 2026',9,True,muted)
    put(40,74,title,23,True)
    pg.draw_line((40,578),(752,578),color=sky,width=1.5)
    put(40,595,'RESEARCH REVIEW     /     Public exploratory estimates   +   model experiments     /     Protected evaluation withheld',8,False,muted)
def para(y,text,sz=11.6,leading=16):
    for l in textwrap.wrap(text,width=int(1320/sz),break_long_words=False):
        put(41,y,l,sz,False,navy)
        y+=leading
    return y
def section(y,title,text):
    put(40,y,title,13,True,teal)
    return para(y+21,text)+18
def grid(y,labels,rows,weights=None,dy=24,size=10):
    if weights is None:weights=np.ones(len(labels))
    widths=np.array(weights)*712/sum(weights)
    for i,row in enumerate([labels]+list(rows)):
        if y+dy>574: raise ValueError((titles[list(docs)[-1]][-1],y))
        if i%2==0:pg.draw_rect(fitz.Rect(40,y,752,y+dy),color=None,fill=sky if i else navy)
        x=40
        for value,w in zip(row,widths):
            put(x+5,y+dy*.5+size*.34,value,size,i==0,(1,1,1) if not i else navy,w-9)
            x+=w
        y+=dy
    return y
def ci(v,l,h,k=3):return f'{v:+.{k}f} [{l:.{k}f}, {h:.{k}f}]'
def label(k):return {'gru':'GRU','lstm':'LSTM','rate_rnn':'rate-RNN','tcn':'TCN'}[k]

def gain(k):
    v=main[main.architecture==k].iloc[0]
    return f'{v.reduction_percent:.2f}%'
begin('Statistical_Results_Report')
page('Statistical results report    /    01','Does the brain keep time the way trained networks do?')
y=section(119,'One duration can hide two different problems',
 'Imagine making one response after 12 seconds or marking four intervals within the same span. The second task requires tracking progress and deciding when to reset. We asked whether knowing those demands helps predict the shape of neural activity, and whether model predictions carry over to brains.')
y=grid(y,['Question','Evidence in this edition','Where to look'],[
 ['H1   Task structure',f'Error reduction in the large grid: GRU {gain("gru")}, LSTM {gain("lstm")}.','F1-F3, S1-S3, S9'],
 ['H2   Brain prediction','Calibration changes the scale. No reliable advantage over elapsed time.','F4, F4c, S4, S10'],
 ['H3   One or three','Longer reproductions. Neural evidence remains uncertain after correction.','F5, F5c, S5, S7, S11-S12'],
 ['H4   Intervention','Later licking and slower neural progress. Movement remains a candidate.','F6, S6, S13']], [1.7,5.6,2.15],32)
y=section(y+36,'How to interpret the evidence',
 'H1 tests prediction in held-out task conditions. H2 uses public neural data already seen during development. H3 combines a within-person comparison with a separate monkey task. H4 compares experimental interventions with their own controls. The four questions have different independent units.')
section(y,'Scope','The model comparisons are complete for the approved representative design. The larger rate grid, extra rate controls, additional TCN seeds and independent protected scoring remain outside this release.')
page('H1    /    Generalization across tasks','Knowing the task improves predictions of network geometry')
counts=read(root/'data/model-counts.tsv')
large=counts[counts.scope=='all'].set_index('architecture')
y=section(111,'Predict a new task, not a new random seed',
 'We grouped equivalent tasks and kept all architectures and seeds of a group in one outer fold. Inner folds selected ridge penalties. Training-fold scales standardized six features. We averaged absolute errors across features within task, then weighted task groups equally. The baseline uses log total time, its square and template. Total time includes calibration, target and tail.')
rr=[]
for r in main.itertuples():
    v=large.loc[r.architecture]
    z=read(root/'data/primary.tsv')
    folds=z[(z.scope=='fold')&(z.architecture==r.architecture)&(z.metric=='all6')].reduction_percent
    rr.append([label(r.architecture),int(v.models-v.excluded_incomplete_seed_set),int(r.condition_groups),f'{r.D:.4f}',f'{r.D_A:.4f}',f'{r.D_N:.4f}',f'{r.D_NA:.4f}',gain(r.architecture),f'{folds.min():.2f} to {folds.max():.2f}'])
y=grid(y,['Network','Models','Groups','Time','+ cue','+ count','+ both','Gain','Fold range (%)'],rr,[1,1,1,1,1,1,1,1,1.75])
y=section(y+37,'What the percentage measures',
 'Gain equals 100 times one minus the ratio of full to baseline error. The full predictor adds log count and cue probability with quadratic terms and interactions. The gain concerns the geometry of hidden activity. Behavioral accuracy and variance explained have different meanings. Fold ranges describe variation across held-out tasks.')
b=read(root/'data/all-benchmark-scores.tsv')
ctrl=tab(7)
y=section(y,'Could the input itself explain the result?',
 'The frozen predictors retained some gain in untrained controls ('+', '.join(label(r.architecture)+' %.2f%%'%r.reduction_percent for r in ctrl[ctrl.family=='untrained'].itertuples())+'). T7 compares these with matched trained networks and explicit cues. Among '+str(b.demand_cell_id.nunique())+' tasks, lowest complexity-adjusted scores were distributed as follows: '+', '.join(k.replace('_',' ')+' '+str(v) for k,v in b[b.lowest_fixed_score].family.value_counts().items())+'. Behavioral fits alone cannot identify a biological mechanism.')
page('H1    /    Architecture and behavior','The result depends on which networks are compared')
y=para(110,'The representative grid crosses one versus four intervals, absent versus certain cues and three base intervals (0.627, 1.312 and 2.744 s). The first seed also appears in the five-seed panel. These samples overlap with the large grid.')
br=tab(1)
items=[]
for r in a[a.spec=='P0'].itertuples():
    z=br[(br.panel==r.panel)&(br.arch==r.arch)].iloc[0]
    adj=a[(a.panel==r.panel)&(a.arch==r.arch)&(a.spec=='P1_adjusted')].iloc[0]
    items.append([label(r.arch),z.n_seeds,f'{z.detected_models}/{z.models}',f'{z.hit_rate:.1%}',f'{z.conditional_s*1000:.0f}',f'{r.base:.4f}',f'{r.demand:.4f}',f'{r.gain_pct:+.2f}%',f'{adj.gain_pct:+.2f}%'])
y=grid(y+8,['Network','Seeds','Any hit','Hit rate','MAE (ms)','Time','Demand','Gain','Adjusted'],items)
y=section(y+32,'Behavior constrains what we can infer',
 'Any hit counts models. Hit rate counts target events. Timing MAE uses only detections. Misses remain in the geometry comparison. Only 11 of 60 recurrent condition-seed blocks and none of the four-way blocks had common performance support. Adjusted estimates therefore extrapolate beyond observed overlap.')
section(y,'Interpretation','The causal convolutional network shows that a gain can occur without recurrence in this seed. The rate network does not reproduce the average gated-network gain here. Unequal task mastery prevents attributing the difference solely to architecture. Individual conditions can disagree with the overall mean.')
page('H2    /    Frozen six-feature mapping','The frozen model missed both biological benchmarks')
y=section(113,'From a trained network to a neural recording',
 'A Gaussian process selected on artificial data predicted six summary features. The initial mapping used 575 models and 52 conditions. Its parameters remained fixed for biological scoring. A later analysis of the larger network grid does not replace this prediction. Lower error indicates closer agreement.')
y=grid(y,['Source','Mean','Duration','Frozen GP','GP minus mean','Shuffle 2.5-97.5%','No worse'],[[r.dataset,*[f'{x:.4f}' for x in (r.mean,r.duration,r.gp)],f'{r.vs_mean:+.4f}',f'{r.null_low:.4f} to {r.null_high:.4f}',int(r.shuffle_no_worse)] for r in tab(3).itertuples()],[1,1,1,1,1.5,1.8,1])
g=tab(3).query("dataset=='EEG15'").iloc[0]
y=section(y+34,'Sampling limits',
 'The macaque dorsomedial frontal cortex (DMFC) sample contains one animal, one recording and seven contexts. Its shuffle range describes randomized predictions. It cannot measure animal-to-animal variability. For the 15-person EEG sample the participant interval for GP minus mean was '+ci(g.vs_mean,g.mean_lo,g.mean_hi)+'. Both comparisons used 1,000 shuffles.')
r=tab(12).iloc[0]
y=section(y,'Reprocessing changes the endpoint',
 f'The historical 44-person EEG sample overlaps the 15-person version. Reprocessing yielded {r.people} usable people. On four features, ridge error exceeded the shuffled average by {ci(r.excess,r.lo,r.hi)}. The nine-person duration-change analysis in T8 used paired measurements. Neither comparison is an independent replication.')
section(y,'Other public observations','The HVC and RA song recordings preserve time structure relative to reversed and shifted controls (S8). This tests sequence information within a recording. The fMRI task lacks the event-to-first-volume alignment required for a neural prediction (T9).')
page('H2    /    Human EEG and MEG','Calibration removes much of the initial error')
y=section(111,'Give every predictor the same opportunity',
 'For each held-out person we estimated feature intercepts and nonnegative slopes on the other people. The cue variant allows separate EEG intercepts for rhythmic, random and repeated cues. We applied the same procedure to the mean, both duration baselines, AI and each shuffled mapping. Scores average absolute errors within person, then across people.')
y=grid(y,['Source','Fit','N','Cells','Mean','Total time','Interval','AI','AI minus total time (95%)'],[[r.dataset,r.mode,r.people,r.cells,*[fmt(x) for x in (r.mean,r.total,r.duration,r.model)],ci(r.vs_total,r.total_lo,r.total_hi,5)] for r in s.itertuples()],[.85,1.2,.45,.6,1,1,1,1,3.15],23,9)
y=section(y+32,'What does the change in scale buy?',
 f'From frozen to calibrated predictions, AI error falls by {shift("EEG"):.1f}% for EEG and {shift("MEG"):.1f}% for MEG. These are descriptive changes after fitting intercepts and slopes. They cannot partition the sources of error. EEG covers 88 of 114 cells. With just two durations and no distinct AI predictions for all three cue types, the adjusted predictions coincide with total time.')
r=score('MEG','scale')
section(y,'MEG and the simple alternatives',
 f'Across six cells per person, AI minus mean was {ci(r.vs_mean,r.mean_lo,r.mean_hi,5)}. The interval against total time spans zero. {r.null_better} of {r.draws} shuffled mappings scored better. Intervals use 2,000 participant resamples of fixed held-out errors. They are pointwise, with no adjustment for comparing alternative mappings.')

page('H3    /    Matched targets','Three intervals end farther from the starting state on average')
y=para(111,f'Herbst participants reproduced one or three intervals at the same target total. The behavior sample includes {int(times.people.iloc[0])} people. After the original exclusions, {int(times.meg_n.iloc[0])} people contributed {int(times.trials.sum()):,} usable MEG trials. Times below average first-to-last press durations within person before averaging across people.')
y=grid(y+7,['Target','One (s)','Three (s)','MEG one','MEG three','Positive pairs','Mean distance change (95%)'],[[r.total,*[f'{v:.3f}' for v in (r.one,r.three,r.meg_one,r.meg_three)],f'{r.positive:.0f}/{r.meg_n:.0f}',ci(z.effect,z.low,z.high)] for r,z in zip(times.itertuples(),paired.itertuples())],[.8,.85,.9,1,1,1.2,2.5])
y=section(y+33,'Did extra time account for the difference?',
 'Paired tests compare people. We also regressed each paired feature difference on extra elapsed time. The intercept estimates the difference at equal observed times. Few people took no extra time. HC3 standard errors account for unequal residual variance but cannot solve limited overlap. Distance measures endpoint separation, not path length or speed.')
z=e[e['mode']=='duration_HC3'].sort_values('p').iloc[0]
y=section(y,'Uncertainty after multiple comparisons',
 f'The smallest adjusted-model endpoint p occurred at {z.total} s. The intercept was {ci(z.effect,z.low,z.high)}. Its nominal p was {z.p:.5f}, Holm p was {z.holm12:.4f} across four metrics and three targets and {z.holm24:.4f} across both analyses. {(d.holm12<.05).sum()} contrasts met the separate family thresholds. Positive pairs are descriptive.')
section(y,'What the design cannot separate','One interval requires two presses and three intervals require four. Extra presses are inseparable from extra intervals. Memory demands also change. The comparison identifies a task difference, without isolating its cause.')
page('H3 and H4    /    Animal evidence','Neural progress and licking change together')
phase=read(pub/'frozen/phase-effects.tsv')
q=phase[phase.metric=='mean_interval_ms'].iloc[0]
y=section(112,'Monkey tapping tests a change of phase',
 f'Across {q.clocks} groups of matching event clocks, continuation minus synchronization was {ci(q["diff"],q.lo,q.hi,2)} ms. The interval describes variation across clocks. The longest target contributes strongly. Shared timestamps do not identify simultaneous neurons. Neither this phase contrast nor the serial reaction control compares one interval with several at equal total time.')
y=grid(y,['Intervention','Mice / sessions','First lick (s)','Neural progress (s)','No early lick (s)'],[[r.arm.split('_')[0] if 'ALM' in r.arm else 'Bilateral D1',f'{r.independent_animals} / {r.sessions}',ci(r.behavior_delay_seconds,r.behavior_ci_low,r.behavior_ci_high),ci(r.neural_progress_seconds,r.neural_ci_low,r.neural_ci_high),ci(r.seconds,r.lo,r.hi)] for r in m.itertuples()],[1.2,1.2,2,2,2],26,9)
y=section(y+36,'First contact need not mark movement onset',
 'Within each protocol, treated and control trials were compared within session and summarized by mouse. Intervals use 2,000 hierarchical draws. Negative progress means a lag. A lag persists when we restrict the comparison to trials without a lick before 1.4 s. The restriction depends on post-treatment behavior. Preparatory movement can begin well before contact.')
y=section(y,'Changing a model time constant',
 'We compared each trained rate network with itself at its original time constant. Averaging seeds within task and then tasks gives these changes in detection, in percentage points: '+', '.join(f'{r.multiplier}x  {100*r.mean_change:+.2f}' for r in tau.itertuples())+'. T4 shows leave-one-condition ranges. A change in detection alone does not establish a change in perceived time.')
section(y,'Interpretation','The animal interventions changed both action timing and neural dynamics. A causal claim specific to internal timing still requires independent measurements of movement onset and speed.')
page('Interpretation    /    Secondary endpoints','What the average prediction error conceals')
features=read(root/'data/figures/F02.csv').pivot(index='category',columns='series',values='estimate')
y=grid(102,['Held-out geometric feature']+list(features.columns),[[k]+[f'{v:+.2f}%' for v in row] for k,row in features.iterrows()],[3,1,1])
y=section(y+33,'Different features need different explanations',
 'Positive values denote reductions in error. Sequentiality captures whether units become active in a consistent order. It is the most predictable gain in both networks. A model can improve that estimate while making worse predictions for the convergence of trajectories near boundaries.')
song=read(root/'data/figures/F09.csv')
y=section(y,'Singing provides a within-recording check',
 'Correlations for held-out song segments with the original time alignment were '+', '.join(f'{r.category} {r.estimate:.3f}' for r in song[song.series=='Aligned'].itertuples())+'. Reversal and time shifts test temporal organization. Series are not independent species or matched biological replications.')
section(y,'Limits on interpretation','A network may learn the order of events without learning to report each target. Conversely, a delay in licking need not imply altered time perception. We kept the behavior and representation outcomes separate throughout.')
page('Methods    /    Evidence map','What each comparison can establish')
y=grid(102,['Stage','Analysis and unit','Reference','Scope'],[
 ['00-02','Task identity, versioning and numerical checks','Methods / source ledger','Engineering evidence'],
 ['03-04','Behavior and six features by seed and task','F1, T1, model-counts','Endpoint failures retained'],
 ['05-06','Matched controls and simple mechanisms','S2-S3, T7','Frozen transfer and behavior'],
 ['07-08','Model perturbations and task holdouts','F2-F3, F6, T2, T4','Representative rate subset'],
 ['09-10','Feature windows and mapping selection','F7, T6','Historical coverage'],
 ['11-14','Predictions, shuffles, freeze and scoring','F4, F4c, T3, T13','Public exploratory evaluation'],
 ['15','Animal and human within-task contrasts','F5-F6, S5-S7, T10, T14','No paired macaque test'],
 ['16-17','Review figures, source tables and integrity','panels.csv, SHA256SUMS','Document verification']], [1,3.8,2.35,2.65],26,10)
y=section(y+36,'Reading the estimates',
 'A smaller error gives a better prediction. A positive percentage gain means improvement. In contrast, positive AI minus baseline means worse prediction. Fold ranges, leave-one-condition ranges and shuffle quantiles answer different questions from confidence intervals.')
section(y,'Reproduction and limits',
 'The review package includes plotting tables, the original analysis definitions and scripts. Run publication/review.py against the repository snapshot to regenerate this edition. The protected evaluation remains sealed. The original large rate grid, 64 extra controls and TCN replications are outside the approved design.')
def showfig(id):
    frame=panels[panels.id.str[:-1]==id]
    first=frame.iloc[0]
    page('Figure '+id+'    /    '+first.scope.split('/')[-1].strip().replace('•','-'),first.figure)
    with fitz.open(figs/(id+'.pdf')) as f:pg.show_pdf_page(fitz.Rect(40,90,752,409),f,0,clip=fitz.Rect(0,84,792,390))
    tt='   '.join(dict.fromkeys(frame.interpretation))
    head='A. '+first.endpoint+'.    B. '+frame.iloc[1].endpoint+'.'
    put(40,430,head,11,True,teal)
    y=para(454,tt,11.5,16)
    if y>579: raise ValueError((id,y))
    put(40,571,'Plot sources   /   '+',  '.join('source/'+v+'.csv' for v in frame.id),8,False,muted)
order=list(dict.fromkeys(panels.id.str[:-1]))
begin('Main_Figures')
for i in sorted(x for x in order if x.startswith('F')):showfig(i)
begin('Supplementary_Information')
page('Supplement    /    Reading guide','How to read the controls and sensitivity analyses')
y=section(114,'S1-S3 and S9   /   Artificial networks','The training comparisons use matched conditions. The frozen predictor learned its coefficients elsewhere. Untrained networks retain structure from their inputs. Testing a model on a new task differs from predicting how quickly it responds. Fold extrema describe task variation.')
y=section(y,'S4, S8 and S10   /   Mapping to brains','Six-feature and four-feature scores have different definitions. Do not compare their numerical scales. Human calibration uses held-out people. Mean, total duration, individual interval, AI and shuffled baselines all receive the same fitting opportunity. Shuffle counts in T13 separate lower errors from ties.')
y=section(y,'S5, S7 and S11-S13   /   Paired time judgments','Each person contributes one difference per target to each feature. Paired t intervals use n minus one degrees of freedom. The duration-adjusted intercept uses n minus two and HC3 standard errors. T14 shows nominal and Holm values separately. Each pointwise interval is unadjusted.')
y=section(y,'S6   /   Selecting trials before a lick','Restriction to trials without early contact tests the robustness of a neural delay. The selection occurs after intervention and cannot isolate a direct causal effect. Treatment arms are compared within protocol only.')
section(y,'Tables','The following pages include all rows. Wide tables use keyed column groups. Full precision, variable names and flags are preserved in tables/. A dash denotes unavailable values.')
for i in sorted((x for x in order if x.startswith('S')),key=lambda x:int(x[1:])):showfig(i)
names=['Target detection and conditional timing','Behavior-adjusted and unadjusted prediction','Frozen six-feature transfer','Time constants and estimable outcomes','Behavioral time differences','Historical common-window estimates','Controls evaluated with frozen predictors','Changes between EEG durations','Behavioral timing in the imaging task','Intervention and no-early-lick contrasts','Breska behavioral records by condition','Reprocessed EEG and shuffled predictions','Held-out prediction and calibration','Paired MEG differences and multiplicity','Reproduction times and paired direction counts']
def cell(x):
    if pd.isna(x):return '-'
    if isinstance(x,float):return f'{x:.6g}' if abs(x)>1e-12 else ('0' if x==0 else f'{x:.2e}')
    return str(x).replace('_',' ')
for i,name in enumerate(names,1):
    frame=tab(i)
    ids={1:2,2:3,3:1,4:2,5:1,6:4,7:2,8:1,9:1,10:1,11:3,12:1,13:2,14:3,15:1}
    head=list(frame.columns)
    if i==13:head=['dataset','mode']+[x for x in head if x not in ['dataset','mode','context']]
    if i==14:head=['total','metric','mode','n','effect','low','high','p','holm12','holm24','dt','dt_min','dt_max','nonpositive']
    if i==7:head=head[:-2]
    if i==10:head=[x for x in head if 'verified' not in x and x!='arm']
    def width(k):return max([fitz.get_text_length(cell(x),fontsize=8.2) for x in frame[k]]+[fitz.get_text_length(cell(k),fontname='hebo',fontsize=8.2)])+13
    keys=head[:ids[i]]
    chunks=[keys.copy()]
    for col in head[len(keys):]:
        if (i==14 and col=='dt') or sum(width(x) for x in chunks[-1])+width(col)>710:chunks.append(keys.copy())
        chunks[-1].append(col)
    for j,cols in enumerate(chunks,1):
        for offset in range(0,len(frame),24):
            block=frame.iloc[offset:offset+24]
            page(f'Table T{i}   /   columns {j} of {len(chunks)}    /    rows {offset+1}-{offset+len(block)} of {len(frame)}',name)
            y=grid(99,[cell(k) for k in cols],[[cell(x) for x in row] for row in block[cols].values],[width(k) for k in cols],17,8.2)
            put(40,553,'Full precision    /    tables/'+next(tables.glob(f'T{i}-*.csv')).name+'     •     Column names shown with spaces for readability.'.replace('•','-'),9,False,muted)
            if i in [4,7,13,14,15] and y<495:
                para(y+30,{4:'Mean change uses model minus reference. The range omits one task at a time.',7:'Fold minima and maxima are descriptive. These are transfer estimates using the original predictor.',13:'Total = total duration. Duration = individual interval. Lower errors are better. Contrast signs are AI minus comparator. Null summaries describe task shuffles.',14:'HC3 estimates the intercept at equal elapsed time. The p column is nominal. Holm12 adjusts within analysis, Holm24 across analyses. dt is extra time in seconds.',15:'One and three are mean first-to-last response times in seconds. Positive counts refer to paired increases in endpoint distance. Average and median are differences, in feature units.'}[i],11)
def stamp(document,index,num):
    p=document[index]
    p.insert_text((711,595),f'{num:03d}',fontname='hebo',fontsize=9,color=teal)
full=fitz.open()
cover=full.new_page(width=W,height=H)
cover.draw_rect(fitz.Rect(0,0,W,180),fill=navy,color=None)
cover.insert_text((46,52),'TEMPORAL AI BIRDS      /      RESEARCH REVIEW      /      20 DECEMBER 2026',fontsize=11,color=(.62,.91,.86),fontname='hebo')
cover.insert_text((46,109),'How networks and brains keep time',fontsize=31,fontname='hebo',color=(1,1,1))
cover.insert_text((46,145),'Task demands, neural trajectories and the limits of cross-system prediction',fontsize=14,color=(1,1,1))
toc=[]; startno=2
for j,(key,part) in enumerate(docs.items()):
    title=key.replace('_',' ')
    toc.append([1,title,startno])
    cover.insert_text((48,245+j*74),title,fontsize=19,color=navy,fontname='hebo')
    cover.insert_text((630,245+j*74),f'{startno:02d} - {startno+len(part)-1:02d}',fontsize=16,color=teal,fontname='hebo')
    cover.insert_text((48,269+j*74),['H1-H4   /   Questions, methods, estimates and competing explanations','Original atlas with calibration and timing continuations','Controls, paired estimates, uncertainty and complete table series'][j],fontsize=11,color=muted)
    startno+=len(part)
cover.insert_text((48,548),'Public exploratory data    /    Statistical review copy    /    Protected evaluation remains sealed',fontsize=10,color=muted)
for key,part in docs.items():
    toc.extend([[2,title,len(full)+i+1] for i,title in enumerate(titles[key])])
    full.insert_pdf(part)
    part.set_toc([[1,title,i+1] for i,title in enumerate(titles[key])])
    for i in range(len(part)):stamp(part,i,i+1)
    part.save(out/('Birds_'+key+'.pdf'),garbage=4,deflate=True)
full.set_toc(toc)
for i in range(len(full)):stamp(full,i,i+1)
full.save(out/'Birds_Full_Results_Package.pdf',garbage=4,deflate=True)
print('Review pages:',len(full),'Panels:',len(panels))

# Verify the combined rendering and the companion tables independently.
if panels.id.duplicated().any(): raise ValueError('Nonunique panel')
for r in panels.itertuples():
    if len(read(src/(r.id+'.csv')))!=r.rows:raise ValueError(r.id)
    for ext in ['pdf','svg','png']:
        if not (figs/(r.id[:-1]+'.'+ext)).stat().st_size:raise ValueError(r.id)
# Match the new panel and table exports to the approved review snapshot.
snapshot = root/'data/figures/review'
exports = {f.relative_to(out) for folder in (tables,src) for f in folder.glob('*.csv')
           if not (pub/f.relative_to(out)).is_file()}
if exports != {p.relative_to(snapshot) for p in snapshot.glob('*/*.csv')}:
    raise ValueError('Review CSV membership mismatch')
for name in sorted(exports):
    pd.testing.assert_frame_equal(read(out/name),read(snapshot/name),check_exact=False,
                                  rtol=1e-10,atol=1e-12,obj=name.as_posix())
print('Compared',len(exports),'review CSVs')
files=[]
for folder in [tables,src]:
    for f in sorted(folder.glob('*.csv')):
        frame=read(f)
        files.append(dict(path=f.relative_to(out).as_posix(),rows=len(frame),fields='|'.join(frame.columns),sha256=sha(f)))
save(pd.DataFrame(files),out/'plot-index.csv')
with fitz.open(out/'Birds_Full_Results_Package.pdf') as book:
    page_id=1
    for k in docs:
        with fitz.open(out/('Birds_'+k+'.pdf')) as part:
            for page_obj in part:
                region=fitz.Rect(0,0,W,580)
                if page_obj.get_pixmap(clip=region).samples!=book[page_id].get_pixmap(clip=region).samples:raise ValueError(page_id)
                page_id+=1
    if page_id!=len(book):raise ValueError('Book length')
report=(root/'STATISTICAL_RESULTS_REPORT.md').read_text(encoding='utf8')
for v in [*map(gain,main.architecture),*[fmt(r.model) for r in s.itertuples()],f'{z.p:.5f}',f'{z.holm12:.4f}',f'{z.holm24:.4f}']:
    if v not in report: raise ValueError('Check report against tables: '+v)
(out/'SHA256SUMS').write_text(''.join(sha(p)+'  '+p.relative_to(out).as_posix()+'\n' for p in sorted(out.rglob('*')) if p.is_file()),encoding='utf8')
