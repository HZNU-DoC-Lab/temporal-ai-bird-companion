"""Check the reviewed plotting tables and rebuild their index with --build."""
from pathlib import Path
import csv, hashlib, json, sys

root = Path(__file__).resolve().parents[1]
base = root / "data/figures"
build = "--build" in sys.argv

def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t" if p.suffix == ".tsv" else ","))
    if len(rows)<2 or any(len(r)!=len(rows[0]) for r in rows) or len(set(rows[0]))!=len(rows[0]):
        raise ValueError(p)
    return rows

def check(p, rows):
    if build:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("w", encoding="utf8", newline="") as f:
            csv.writer(f,lineterminator="\n").writerows(rows)
    if read(p)!=rows:
        raise ValueError(p)

sources = {}
for folder in ["data","publication/frozen"]:
    for src in sorted((root/folder).glob("*.tsv")):
        dest = base / folder / (src.stem+".csv")
        check(dest,read(src))
        sources[dest] = src.relative_to(root).as_posix()
for name in ["paired","fmri"]:
    src = root/"publication/frozen"/(name+".json")
    obj = json.loads(src.read_text())
    if name=="paired":
        rows = [["reference","mae","excess","low","high"]]+[[k,v["mae"],v["excess"],*v["interval"]] for k,v in obj.items()]
    else:
        keys=["people","runs","events","pain","neutral","delta_s"]
        rows=[keys+["low","high"],[obj[k] for k in keys]+obj["interval"]]
    dest=base/"publication/frozen"/(name+".csv")
    check(dest,[list(map(str,r)) for r in rows])
    sources[dest]=src.relative_to(root).as_posix()
for folder in ["publication/source","publication/tables","publication/frozen","results","data/figures/human"]:
    for p in sorted((root/folder).glob("*.csv")):
        sources[p] = folder
review = base / "review"
for p in sorted(review.glob("*/*.csv")):
    sources[p] = "publication/review.py"
for p in sorted(base.glob("F*.csv")):
    sources[p]="plots.py"
panels = {r["id"]:r for r in csv.DictReader((root/"publication/panels.csv").open())}
assert set(panels)=={p.stem for p in sources if p.parent==root/"publication/source"}
index=[["path","source","rows","columns","fields","sha256"]]
for p,src in sorted(sources.items(), key=lambda item: item[0].relative_to(root).parts):
    rows=read(p)
    if p.parent==root/"publication/source":
        meta=panels[p.stem]
        assert len(rows)-1==int(meta["rows"])
        src=meta["input"]
    index.append([p.relative_to(root).as_posix(),src,str(len(rows)-1),str(len(rows[0])),"|".join(rows[0]),hashlib.sha256(p.read_bytes()).hexdigest() if build else ""])
if build:
    check(base/"index.csv",index)
else:
    stored = read(base/"index.csv")
    if stored[0] != index[0] or [r[:-1] for r in stored] != [r[:-1] for r in index]:
        raise ValueError("Plot table inventory differs")
print(len(index)-1,"plot tables;",len(panels),"original panels verified")
