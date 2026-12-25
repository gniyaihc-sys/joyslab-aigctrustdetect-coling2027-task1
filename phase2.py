"""Phase 2 orchestration, private/offline. Frozen Phase 1 G12Mix50 only.
Requires an independently obtained official GitHub release SHA-256 and count.
Preparation/validation may read IDs/schema; classifier receives one text only.
No training, calibration, test-distribution measurements or test adaptation.
"""
import argparse, gc, hashlib, json, math, multiprocessing as mp, os, pathlib, re, sys, time, zipfile
P=pathlib.Path(__file__).resolve().parent
G=P/'g03/frozen'
Q=P/'g12/G12'
CK=G/'G03run/receipt/verified/out/checkpoint'
HEAD=G/'G03blend/results/head.json'
G03_PINS={
 HEAD:'017538fa04913e8c066841d0f938a319443dd3674e0bc766aaf8484feae62685',
 CK/'checksums.json':'55986cd8c0b63e2ad6c1490b59008e2f377c40dab42013e73bc9f50a6ca3bfb3',
 CK/'detector.safetensors':'ddcaa7424af3403512773d1e21ef916ecd21c7484b9c56bfe600d5dc6fa77029',
}
QCK=P/'g12/recovery/G12/results/step12799.pt'
QSHA='a54269f8f757951ea86b70c8413de8fee52b43a4eb66827e229285777efedf03'
PHASE1_SHA='be880a3f5bc35b39d9d97018a7ccea9cbdb8b909dcfd1a8c6d7ee9499b72bf79'
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def guard(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.sendto','subprocess.Popen','os.system'):
        raise PermissionError('offline inference only')
def inputs(args):
    assert __debug__
    src=pathlib.Path(args.input).resolve()
    assert src.name=='testp2.json' and re.fullmatch('[0-9a-f]{64}',args.sha256)
    assert args.sha256!=PHASE1_SHA and sha(src)==args.sha256
    rows=json.loads(src.read_bytes())
    assert isinstance(rows,list) and len(rows)==args.count and args.count>0
    assert all(type(r)==dict and set(r) in ({'id','text'},{'id','text','lang'}) and type(r['id']) is str and type(r['text']) is str for r in rows)
    ids=[r['id'] for r in rows];assert len(set(ids))==len(rows)
    run=P/('phase2-'+args.sha256)
    run.mkdir(mode=0o700,exist_ok=True)
    cfg=run/'manifest.json'
    expected={'input_sha256':args.sha256,'count':args.count,'qwen_sha256':QSHA,'g03_sha256':G03_PINS[CK/'detector.safetensors'],'g03_head_sha256':G03_PINS[HEAD],'qwen_weight':0.5,'g03_weight':0.5,'window':256,'orchestrator_sha256':sha(__file__)}
    if cfg.exists():assert json.loads(cfg.read_text())==expected
    else: cfg.write_text(json.dumps(expected,indent=2))
    return rows,ids,run
def checkprob(a):
    assert isinstance(a,list) and len(a)==3 and all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in a) and abs(sum(a)-1)<1e-6
    return a
def load_journal(path,ids,kind='probabilities'):
    done=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    assert len(done)<=len(ids) and [d['id'] for d in done]==ids[:len(done)]
    for d in done:
        assert set(d)=={'id',kind}
        if kind=='probabilities':checkprob(d[kind])
        else:assert type(d[kind]) is int and d[kind] in (0,1,2)
    return done
def write(f,d):
    f.write(json.dumps(d,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())
def gprob(text):
    assert type(text)==str
    return checkprob(gmodel.predict_proba(text).tolist())
def setup_g(threads):
    global gmodel
    for p,h in G03_PINS.items(): assert sha(p)==h
    sys.path.insert(0,str(G))
    from G03deploy.detector import Detector
    import torch
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    gmodel=Detector(CK,HEAD,device='cpu')
    assert gmodel.head is not None and not gmodel.neural.model.training
    sys.addaudithook(guard)
def g03(args,rows,ids,run):
    path=run/'g03.jsonl';done=load_journal(path,ids)
    if len(done)==len(ids):return
    setup_g(1); gc.collect();gc.freeze()
    print('G03 ready',flush=True)
    assert args.workers>0
    start=time.monotonic();offset=len(done)
    with mp.get_context('fork').Pool(args.workers) as pool, path.open('a') as f:
        pool.apply_async(gprob,('Independent inference check.',)).get(timeout=120)
        stream=pool.imap(gprob,(rows[j]['text'] for j in range(offset,len(rows))),chunksize=1)
        for i in range(offset,len(rows)):
            a=stream.next(timeout=180);write(f,{'id':ids[i],'probabilities':a})
            if (i+1)%25==0 or i==offset:print('G03',i+1,'/',len(rows),round(time.monotonic()-start,2),flush=True)
def setup_q(threads):
    global qmodel,qtok
    os.chdir(Q);sys.path.insert(0,str(Q))
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    for line in (Q/'base.sha256').read_text().splitlines():
        h,p=line.split();assert sha(Q/p)==h
    assert sha(QCK)==QSHA
    import torch
    from model import Full,AutoTokenizer
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    qtok=AutoTokenizer.from_pretrained('base',local_files_only=True)
    qmodel=Full('base')
    w=torch.load(QCK,map_location='cpu',weights_only=True)['weights'];assert w.keys()==qmodel.params().keys()
    with torch.no_grad():
        for k,v in qmodel.params().items():v.copy_(w[k])
    qmodel.eval();torch.set_float32_matmul_precision('high')
    sys.addaudithook(guard)
def qprob(text):
    import torch
    assert type(text)==str
    with torch.inference_mode():
        b=qmodel(qtok.encode(text,add_special_tokens=False) or [0],'paired')[0][0].softmax(0).cpu().numpy().tolist()
    return checkprob(b)
def qwen(args,rows,ids,run):
    g=load_journal(run/'g03.jsonl',ids)
    assert len(g)==len(ids)
    path=run/'prediction.jsonl';done=load_journal(path,ids,'label')
    if len(done)==len(ids):return
    setup_q(args.threads)
    import numpy as np
    print('Qwen ready',flush=True)
    start=time.monotonic();offset=len(done)
    with path.open('a') as f:
        for i in range(offset,len(rows)):
            assert rows[i]['id']==g[i]['id']
            a=np.array(g[i]['probabilities'],dtype=float)
            # Original GPU implementation obtains NumPy float32 from torch softmax.
            b=np.array(qprob(rows[i]['text']),dtype=np.float32)
            y=int((.5*a+.5*b).argmax())
            write(f,{'id':ids[i],'label':y})
            if (i+1)%25==0 or i==offset:print('Mix50',i+1,'/',len(rows),round(time.monotonic()-start,2),flush=True)
def finalize(args,rows,ids,run):
    done=load_journal(run/'prediction.jsonl',ids,'label');assert len(done)==len(ids)
    out=run/'JoyLab-Phase2-G12Mix50.zip'
    if not out.exists():
        with zipfile.ZipFile(out,'x') as z:
            z.writestr(zipfile.ZipInfo('prediction.json'),json.dumps(done,separators=(',',':')).encode(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(out) as z:
        assert z.namelist()==['prediction.json'] and z.testzip() is None
        decoded=json.loads(z.read('prediction.json'))
    assert decoded==done
    assert len(decoded)==len(ids) and len({r['id'] for r in decoded})==len(ids)
    assert {r['id'] for r in decoded}==set(ids)
    assert all(set(r)=={'id','label'} and type(r['label']) is int and r['label'] in (0,1,2) for r in decoded)
    report={'validation':'PASS','input_sha256':args.sha256,'count':len(ids),'zip_sha256':sha(out),'file':out.name,'frozen_qwen_weight':0.5}
    (run/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
def main():
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('g03','qwen','finalize','smoke-g03','smoke-qwen'))
    p.add_argument('--input');p.add_argument('--sha256');p.add_argument('--count',type=int)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--threads',type=int,default=8)
    args=p.parse_args()
    if args.stage=='smoke-g03':
        setup_g(1);gprob('Independent inference check.');print('PASS: G03 frozen synthetic single-text smoke');return
    if args.stage=='smoke-qwen':
        setup_q(args.threads);qprob('Independent inference check.');print('PASS: Qwen frozen synthetic single-text smoke');return
    rows,ids,run=inputs(args)
    {'g03':g03,'qwen':qwen,'finalize':finalize}[args.stage](args,rows,ids,run)
if __name__=='__main__':main()
