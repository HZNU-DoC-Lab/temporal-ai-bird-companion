"""Read-only independent checks. Compare the regenerated sources, not font bytes."""
import re, json, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
from matplotlib.image import imread

p=Path(__file__).resolve().parent
root=p.parent
def require(ok,desc):
    if not ok:raise ValueError(desc)
def compare(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
def check_pdf(path,n):
    raw=path.read_bytes()
    require(raw.startswith(b'%PDF-') and raw.strip().endswith(b'%%EOF') and
            len(re.findall(rb'/Type\s*/Page\b',raw))==n,str(path))
def verify(base):
    catalog=pd.read_csv(base/'panels.csv')
    ids=[f'{letter}{i}' for letter,m in [('F',7),('S',9)] for i in range(1,m+1)]
    require(sorted(catalog.id)==sorted(k+b for k in ids for b in 'ab'),'panel coverage')
    for r in catalog.itertuples():
        f=base/'source'/(r.id+'.csv')
        a=pd.read_csv(f)
        require(len(a)==r.rows and a.source.eq(r.input).all() and a.unit.eq(r.units).all(),r.id)
        source_base={'frozen':p,'tables':base,'data':root,'results':root}[Path(r.input).parts[0]]
        require((source_base/r.input).is_file(),r.input)
        require(a.label.is_unique and np.isfinite(a.estimate).all(),r.id)
        require(((a.lower<=a.upper)|(a.lower.isna()&a.upper.isna())).all(),r.id)
        svg=ET.parse(base/'figures'/(r.id[:-1]+'.svg'))
        text=' '.join(svg.getroot().itertext())
        for v in a.estimate:
            require((f'{v:.3f}' if abs(v)<10 else f'{v:.2f}') in text,'missing displayed value '+r.id)
    for k in ids:
        check_pdf(base/'figures'/(k+'.pdf'),1)
        require(imread(base/'figures'/(k+'.png')).std()>.01,'blank image '+k)
    check_pdf(base/'Supplementary_Information.pdf',9)
    def vals(k):
        return pd.read_csv(base/'source'/(k+'.csv')).set_index('label').estimate
    def data(name):
        return pd.read_csv(root/'data'/(name+'.tsv'),sep='\t')
    for suffix,group in [('a','four'),('b','three')]:
        for num,spec in [('F3','P0'),('S9','P1_adjusted')]:
            d=data('effects').query('panel==@group and spec==@spec')
            labels=d.arch.map(dict(gru='GRU',lstm='LSTM',tcn='TCN',rate_rnn='rate-RNN'))
            compare(vals(num+suffix).loc[labels],100*(1-d.demand/d.base))
    z=data('H2-decomposition').query('metric=="all6"').set_index('dataset')
    for k,src in [('a','DMFC'),('b','EEG15')]:
        compare(vals('F4'+k).loc[['Mean','Duration','Demand GP','Shuffle median']],z.loc[src,['mean','duration','gp','null_median']].astype(float))
    compare(vals('S5b'),vals('S5a')*10*pd.Series({i:float(i.split()[0]) for i in vals('S5a').index}))
    compare(vals('S4a')['All four'],vals('S4a').drop('All four').mean())
    compare(vals('F5a').sort_index(),vals('S7a').drop('overall').sort_index())
    report=(root/'STATISTICAL_RESULTS_REPORT.md').read_text(encoding='utf8')
    for v in vals('S5b'):
        require(f'{v:.0f} ms' in report,'human timing text')
    for v in vals('S6b'):
        require(f'{abs(v):.0f} ms' in report,'mouse timing text')
    for v in vals('S4b'):
        require(f'{abs(v):.4f}' in report,'paired EEG text')
    require(f"{vals('S4a')['All four']:.4f}" in report,'EEG level text')
    for k in ('F3a','F3b','S9a','S9b'):
        for v in vals(k):
            require(f'{abs(v):.2f}%' in report,k+' gain')
    for m in [root/'README.md',root/'README.en.md',root/'README.zh-CN.md',p/'README.md',p/'CONSISTENCY.md',p/'frozen/diagnostics.md',root/'reproducibility/README.md']:
        for target in re.findall(r'\]\(([^)]+)\)',m.read_text(encoding='utf8')):
            link=target.split('#')[0]
            if link and '://' not in link:require((m.parent/link).exists(),str(m)+' '+link)
    print('Verified panel sources, figures, report values, links and supplement:',base.name)

if __name__=='__main__':
    for line in (p/'SHA256SUMS').read_text().splitlines():
        _,name=line.split('  ',1)
        require((p/name).resolve().is_relative_to(p.resolve()) and (p/name).is_file(),name)
    verify(p)
    if '--outputs' in sys.argv:
        out=root/'outputs/publication'
        verify(out)
        for rel in ('source','tables','.'):
            files=lambda q: {f.name for f in (q/rel).glob('*.csv')}
            require(files(p)==files(out),rel)
            for name in files(p):
                pd.testing.assert_frame_equal(pd.read_csv(p/rel/name),pd.read_csv(out/rel/name),rtol=1e-8,atol=1e-10)
        print('Rebuilt panel data and tables agree.')
