#!/usr/bin/env python3
"""Offline packaging for the revised Phase 2 rule, not a submission tool.

Use only after authorization for the public materials and verification that the
public repository contains the identical report and actual replay sources.
Validates IDs from official checksum-pinned input; NEVER exposes text.
Does not publish, contact GitHub, submit, generate predictions, or fit models.
"""
import argparse, hashlib, json, re, zipfile
from pathlib import Path
from urllib.parse import urlsplit

PHASE2_SHA = "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139"
COUNT=1000
FILES=("prediction.json","technical_report.pdf","github_url.txt")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def require(ok,m):
    if not ok:raise ValueError(m)
def check_predictions(data, ids):
    result=json.loads(data.decode("utf8"))
    require(type(result) is list and len(result)==COUNT,"prediction count")
    require(all(type(r) is dict and set(r)=={"id","label"} and type(r["id"]) is str
          and type(r["label"]) is int and r["label"] in (0,1,2) for r in result),"prediction schema")
    rid={r["id"] for r in result}
    require(len(rid)==COUNT and rid==ids,"missing, duplicated, or unknown IDs")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--test",required=True,type=Path)
    p.add_argument("--predictions-zip",required=True,type=Path)
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--github-url",required=True)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    require(a.test.name=="testp2.json" and sha(a.test)==PHASE2_SHA,"invalid official input digest")
    source=json.loads(a.test.read_bytes())
    require(type(source) is list and len(source)==COUNT,"official input count")
    ids={r["id"] for r in source}
    require(len(ids)==COUNT and all(type(x) is str for x in ids),"bad official IDs")
    del source
    u=urlsplit(a.github_url)
    require(u.scheme=="https" and u.netloc=="github.com" and not u.query and not u.fragment
            and re.fullmatch(r"/[A-Za-z0-9-]+/[A-Za-z0-9_.-]+/?",u.path),"canonical GitHub repository URL required")
    with zipfile.ZipFile(a.predictions_zip) as z:
        require(z.namelist()==["prediction.json"] and z.testzip() is None,"bad frozen prediction ZIP")
        data=z.read("prediction.json")
    check_predictions(data,ids)
    pdf=a.report.read_bytes()
    require(pdf.startswith(b"%PDF-") and b"%%EOF" in pdf[-1024:],"invalid PDF file signature")
    url=(a.github_url+"\n").encode("utf8")
    with zipfile.ZipFile(a.out,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for name,raw in zip(FILES,(data,pdf,url)):z.writestr(name,raw)
    with zipfile.ZipFile(a.out) as z:
        require(z.namelist()==list(FILES) and z.testzip() is None,"archive validation")
        check_predictions(z.read("prediction.json"),ids)
        require(z.read("technical_report.pdf")==pdf and z.read("github_url.txt")==url,"byte mismatch")
    print(json.dumps({"format_validation":"PASS","count":COUNT,"input_sha256":PHASE2_SHA,
        "zip_sha256":sha(a.out),"report_sha256":sha(a.report),
        "repo_visibility_and_contents":"must be verified independently before submission",
        "file":str(a.out)},indent=2))
if __name__=="__main__":main()
