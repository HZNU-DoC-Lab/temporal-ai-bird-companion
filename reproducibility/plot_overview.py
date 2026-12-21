"""Regenerate the exact values sent to the original 12 review charts."""
import csv
from pathlib import Path
import sys
from unittest.mock import patch
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import plots

def export(num,title,subtitle,labels,series,xlabel,note,*args,**kwargs):
    table=[['category','series','estimate','lower','upper','unit','title','scope','note']]
    for name,values in series:
        if isinstance(values,tuple):
            vals,lo,hi=values
        else:
            vals,lo,hi=values,['']*len(labels),['']*len(labels)
        for label,v,l,h in zip(labels,vals,lo,hi,strict=True):
            table.append([str(label).replace('\n',' '),name,v,l,h,xlabel,title,subtitle,note])
    p=root/'data/figures'/f'F{num:02d}.csv'
    if '--build' in sys.argv:
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('w',encoding='utf8',newline='') as f:
            csv.writer(f,lineterminator='\n').writerows(table)
    with p.open(encoding='utf8',newline='') as f:
        if list(csv.reader(f))!=[list(map(str,r)) for r in table]:
            raise ValueError(p)
    print(p.name,len(table)-1)

with patch.object(plots,'draw',export),patch.object(plots,'OUT',root):
    plots.run()
