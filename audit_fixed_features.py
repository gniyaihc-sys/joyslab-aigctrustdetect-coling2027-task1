#!/usr/bin/env python3
"""Independent, train-only audit of frozen handcrafted G03 CPU features.

No fitting, model changes, test file inputs, text outputs, nor prediction data.
Aggregates actual existing extractor outputs by authentic class, and language
and fold from the original training split. Nonzero counts are document
prevalence, not necessarily a count of literal regex matches.
"""
import argparse, csv, hashlib, json, math
from pathlib import Path
import sys
import numpy as np

TRAIN_SHA="621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b"
SPLIT_SHA="3d70088c32c8e749c763317c9e7ddc59aaec73f3a6ff51e348f7add246f7d681"
FIELDS=("human_written_text","llm_generated_text","llm_refined_text")
LABELS=("HWT","LGT","HLT")
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)
def extractors(root):
    sys.path.insert(0,str(root/"g03/frozen/G03deploy"))
    from cpufold import style, extra, universal
    return style,extra,universal
def vector(text,mods):
    features={}
    for m in mods:
        part=m.features(text)
        require(not (features.keys() & part.keys()),"duplicate feature names")
        features.update(part)
    return tuple(features), np.asarray(list(features.values()),dtype=np.float64)

class Aggregate:
    def __init__(self,n):
        self.n=0
        self.nz=np.zeros(n,dtype=np.int64)
        self.pos=np.zeros(n,dtype=np.int64)
        self.mean=np.zeros(n)
        self.m2=np.zeros(n)
    def add(self,x):
        self.n+=1
        self.nz+=(x!=0)
        self.pos+=(x>0)
        delta=x-self.mean
        self.mean+=delta/self.n
        self.m2+=delta*(x-self.mean)
    def rows(self,names):
        return {k:dict(n=self.n,nonzero=int(self.nz[i]),positive=int(self.pos[i]),
            document_prevalence=float(self.nz[i]/self.n),mean=float(self.mean[i]),
            population_stddev=float(math.sqrt(max(0.,self.m2[i]/self.n))))
            for i,k in enumerate(names)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",type=Path)
    p.add_argument("--split",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    mods=extractors(a.root.resolve())
    names,v=vector("",mods)
    require(len(names)==len(set(names)) and np.isfinite(v).all(),"bad feature schema")
    if a.smoke:
        ag=Aggregate(len(names))
        for s in ("A synthetic example.", "標點、空格  測試。", "1. **List**"):
            k,x=vector(s,mods);require(k==names and np.isfinite(x).all(),"bad values")
            ag.add(x)
        require(all(r["n"]==3 and 0<=r["document_prevalence"]<=1 for r in ag.rows(names).values()),"bad aggregation")
        print("PASS",len(names),"fixed feature dimensions; synthetic inputs only")
        return
    require(a.train and a.split and a.out,"provide train, split, out")
    require(a.train.name=="train.json" and digest(a.train)==TRAIN_SHA,"only checksum-pinned official train.json allowed")
    require(digest(a.split)==SPLIT_SHA,"unexpected training split")
    with a.split.open(newline="",encoding="utf-8-sig") as f:meta=list(csv.DictReader(f))
    require(len(meta)==len({r["group_id"] for r in meta})==19200,"split count")
    by={}
    for r in meta:
        require(r["fold"] in "012345" and r["component"] and r["lang"],"invalid split metadata")
        require(by.setdefault(r["component"],r["fold"])==r["fold"],"component leakage")
    agg={}
    def add(key,x):
        if key not in agg:agg[key]=Aggregate(len(names))
        agg[key].add(x)
    with a.train.open(encoding="utf8") as f:
        require(f.readline().strip()=="[","unexpected official training record framing")
        for j,r in enumerate(meta):
            group=json.loads(f.readline().strip().rstrip(","))
            require(group["group_id"]==r["group_id"] and set(group)=={"group_id",*FIELDS},"group schema mismatch")
            for label,field in zip(LABELS,FIELDS):
                k,x=vector(group[field],mods)
                require(k==names and np.isfinite(x).all(),"nonfinite or reordered feature")
                add(("all_train",label),x)
                add(("all_train/lang="+r["lang"],label),x)
                add(("fold="+r["fold"],label),x)
                if r["fold"] in "1234":
                    add(("fit_folds_1_4",label),x)
                    add(("fit_folds_1_4/lang="+r["lang"],label),x)
            if (j+1)%1000==0:print("training groups audited",j+1,"/19200",flush=True)
        require(f.readline().strip()=="]" and not f.read().strip(),"unexpected extra training data")
    require(all(agg[("all_train",l)].n==19200 and agg[("fit_folds_1_4",l)].n==12799 for l in LABELS),"count mismatch")
    payload=dict(scope="official training only; frozen handcrafted extractors; no fitting",
        train_sha256=TRAIN_SHA,split_sha256=SPLIT_SHA,features=len(names),
        extractor_sha256={m.__name__:digest(Path(m.__file__)) for m in mods},
        statistics={scope+"/"+label:ag.rows(names) for (scope,label),ag in sorted(agg.items())})
    with a.out.open("x",encoding="utf8") as f:json.dump(payload,f,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    print("PASS: 57600 official training texts, feature prevalence audit",flush=True)
if __name__=="__main__":main()
