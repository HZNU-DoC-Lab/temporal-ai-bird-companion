"""Redraw the Birds review figures from aggregate and model-level tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analysis import ROOT, OUT, table, verify

INK, TEAL, BLUE, CORAL, GRAY = "#142e42", "#00796d", "#3f5ba8", "#c44e34", "#687885"
COLORS = [TEAL, BLUE, CORAL, "#967031"]
plt.rcParams.update({"font.size": 10.5, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#bccad4", "axes.axisbelow": True,
                     "svg.fonttype": "none", "svg.hashsalt": "birds"})
NAMES = {"gru":"GRU","lstm":"LSTM","rate_rnn":"rate-RNN","tcn":"TCN"}


def draw(num, title, subtitle, labels, series, xlabel, note, decimals=1, left=.22, colors=COLORS):
    height = max(3.65, 2.55 + len(labels)*.44)
    fig, ax = plt.subplots(figsize=(10.8,height))
    fig.subplots_adjust(left=left,right=.95,top=1-1.04/height,bottom=.87/height)
    fig.text(.036,1-.26/height,f"BIRDS    /    {num:02d}",size=10,color=TEAL,weight="bold")
    fig.text(.036,1-.57/height,title,size=16,weight="bold")
    fig.text(.036,1-.82/height,subtitle,size=10.3,color=GRAY)
    fig.text(.036,.12/height,note,size=9.4,color=GRAY)
    y = np.arange(len(labels))
    h = .78/len(series)
    for i,(name,v) in enumerate(series):
        lo = hi = None
        if isinstance(v,tuple):
            v,lo,hi = map(np.asarray,v)
        xx = np.asarray(v)
        yy = y+(i-(len(series)-1)/2)*h
        color=colors[i]
        if lo is None:
            bars=ax.barh(yy,xx,height=h*.81,label=name,color=color)
            if len(labels)<=7 and len(series)<=3:
                ax.bar_label(bars,fmt=f"%.{decimals}f",padding=4,fontsize=9,color=INK)
        else:
            ax.errorbar(xx, yy, xerr=[xx-lo,hi-xx],fmt="o",label=name,capsize=4,
                        color=color,elinewidth=2.2,markersize=7)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="x",color="#e3eaee")
    ax.axvline(0,color=GRAY,lw=.9)
    ax.margins(x=.15,y=.13)
    ax.set_xlabel(xlabel,labelpad=7)
    if len(series)>1:
        fig.legend(ncol=len(series),loc="upper right",bbox_to_anchor=(.97,1-.025/height),
                   frameon=False,fontsize=9.5,handlelength=1.35)
    for ext in ("png","svg"):
        fig.savefig(OUT/"figures"/f"F{num:02d}.{ext}",dpi=155,
                    metadata={"Date":None} if ext=="svg" else {"Software":"Birds"})
    plt.close(fig)


def run():
    verify()
    (OUT/"figures").mkdir(parents=True,exist_ok=True)
    main=table("primary")
    two=["gru","lstm"]
    def grouped(t,col,by="architecture"):
        return [(NAMES[k],t[t[by]==k][col].values) for k in two]
    m=main[main.scope=="all"].set_index("architecture").loc[two]
    draw(1,"Counting intervals improves prediction beyond duration",
         "Whole conditions held out  •  4,160 models  •  lower error is better",
         ["GRU","LSTM"],[(label,m[k]) for label,k in zip(["Duration","Add cues","Add count","Add both"],["D","D_A","D_N","D_NA"])],
         "Mean absolute error in standardized units","All models include template controls. Effective conditions receive equal weight.",3)
    draw(2,"Sequentiality shows the largest reduction in error",
         "The same prediction task, broken down by representation feature",
         ["Boundary convergence","Participation ratio","Rotationality","Sequentiality","Temporal scaling","Trajectory closure"],
         grouped(main[main.scope=="metric"].sort_values("metric"),"reduction_percent"),
         "Error reduction (%)","Negative values indicate larger errors after adding task demands.",left=.25)
    f=main[main.scope=="fold"].sort_values("value")
    draw(3,"Both recurrent families improve in every fold",
         "Five outer folds  •  a fold contains all seeds of a task group",
         ["Fold "+str(i) for i in range(1,6)],grouped(f,"reduction_percent"),
         "Error reduction (%)","The folds share training observations. Their spread is descriptive.")
    ctrl=table("controls").sort_values("family")
    draw(4,"How much does the frozen predictor gain on control models?",
         "32 matched primary models and 128 controls  •  two seeds per group",
         ["Explicit position","Explicit tempo","Fixed tempo","Primary","Untrained"],grouped(ctrl,"reduction_percent"),
         "Error reduction (%)","Predictors were transferred from the primary models without refitting on the controls.")
    e=table("effects")
    for i,(panel,label) in enumerate([("four","First seed across four architectures"),("three","Five seeds across three recurrent architectures")]):
        v=e[e.panel==panel]
        order=list(NAMES)[:4-i]
        series=[(label2,v[v.spec==k].set_index("arch").loc[order].gain_pct) for label2,k in [("Original","P0"),("Behavior adjusted","P1_adjusted")]]
        draw(5+i,label,"12 shared conditions  •  signed gains relative to each analysis baseline",
             [NAMES[k] for k in order],series,"Error reduction (%)",
             "Adjustment extrapolates beyond observed behavioral overlap. The two baselines differ.",2)
    b=table("behavior_summary")
    b=b[b.panel=="four"].set_index("arch").loc[list(NAMES)]
    draw(7,"Detecting an event and completing a sequence differ",
         "12 conditions per architecture  •  160 trials per model  •  first seed",
         list(NAMES.values()),[("Target hits",100*b.hit_rate),("Complete trials",100*b.all_trials/b.trials)],
         "Percent of targets or trials","Complete trials require detection of every requested target. Zero detections remain in the denominator.")
    bio=table("H2-decomposition")
    bio=bio[bio.metric=="all6"].set_index("dataset").loc[["DMFC","EEG15"]]
    draw(8,"The frozen GP trails both simple baselines",
         "Six features  •  compare predictors within each source  •  lower error is better",
         ["DMFC  /  1 animal","EEG  /  15 people"],[(name,bio[k]) for name,k in zip(["Mean","Duration","Frozen GP"],["mean","duration","gp"])],
         "Mean absolute error in standardized units","Seven DMFC contexts share one recording. The EEG cohort overlaps the legacy sample.",3)
    bird=table("birds")
    draw(9,"Song segments retain temporal structure",
         "Held-out song segments  •  three HVC series and one RA series",
         bird.series,[(n,bird[k]) for n,k in zip(["Aligned","Reversed","Shifted"],["r","reverse","shift"])],
         "Correlation","These within-recording controls measure repeatability. They do not test a frozen network-to-animal prediction.",2)
    h=table("H3-tempo")
    draw(10,"Continuation is shorter at the longest interval",
         "Continuation minus paced tapping  •  238 groups defined by event times",
         [str(k)+" ms" for k in h.ms],[("Change",(h.CC_minus_SC,h.descriptive_lo,h.descriptive_hi))],
         "Interval change (ms)","Whiskers show descriptive clock-group resampling intervals. Group counts cannot establish animal identity.")
    mouse=table("H4-intervention-main-table")
    draw(11,"Licking is delayed and neural progress falls",
         "Within-protocol contrasts  •  animal-weighted estimates with 95% intervals",
         ["ALM  /  11 mice","D1  /  6 mice"],[("Lick delay",(mouse.behavior_delay_seconds,mouse.behavior_ci_low,mouse.behavior_ci_high)),
         ("Neural progress",(mouse.neural_progress_seconds,mouse.neural_ci_low,mouse.neural_ci_high))],
         "Difference from control (seconds)","Action preparation and movement speed remain competing explanations.")
    tau=table("tau-effects")
    v=tau[tau.metric=="event_fraction"]
    draw(12,"Longer model time constants reduce event detection",
         "60 rate-RNNs  •  four perturbations per model  •  reference multiplier 1.0",
         [f"{k:g} ×" for k in v.multiplier],[("Hit change",v.mean_change*100)],
         "Change in target hit rate (percentage points)","The model perturbation is a sensitivity test. It is separate from the animal intervention.",2)


if __name__=="__main__":
    run()
