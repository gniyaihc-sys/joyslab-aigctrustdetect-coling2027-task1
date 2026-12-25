"""Independent format and identifier audit, no classifier or text analysis."""
import argparse, hashlib, json, pathlib, re, zipfile
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def validate(src,zp,expected,count):
    assert __debug__
    assert src.name=='testp2.json'
    assert re.fullmatch('[0-9a-f]{64}',expected)
    assert expected!='be880a3f5bc35b39d9d97018a7ccea9cbdb8b909dcfd1a8c6d7ee9499b72bf79'
    assert sha(src)==expected
    rs=json.loads(src.read_bytes()); assert type(rs) is list and len(rs)==count and count>0
    ids=[r['id'] for r in rs]; assert all(type(v) is str for v in ids) and len(set(ids))==count
    del rs
    with zipfile.ZipFile(zp) as z:
        assert z.namelist()==['prediction.json'] and z.testzip() is None
        ps=json.loads(z.read('prediction.json'))
    assert type(ps) is list and len(ps)==count
    assert all(type(r) is dict and set(r)=={'id','label'} and type(r['id']) is str and type(r['label']) is int and r['label'] in (0,1,2) for r in ps)
    pids=[r['id'] for r in ps]
    assert len(set(pids))==count and set(pids)==set(ids)
    return {'validator':'independent','status':'PASS','input_sha256':expected,'records':count,'zip_sha256':sha(zp),'name':zp.name}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=pathlib.Path);p.add_argument('zip',type=pathlib.Path);p.add_argument('sha256');p.add_argument('count',type=int)
    a=p.parse_args();print(json.dumps(validate(a.input,a.zip,a.sha256,a.count),indent=2))
