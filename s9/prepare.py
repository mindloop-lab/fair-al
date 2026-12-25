"""Check the shipped source subset and optionally fetch only hash-pinned data."""
from pathlib import Path
import argparse,hashlib,urllib.request,tempfile,os
root=Path(__file__).resolve().parent
base='https://raw.githubusercontent.com/Zoew420/DeepASD/8673bf02a96915c26d7270fdf41fb88edd8ae877/'
def sha(data):return hashlib.sha256(data).hexdigest()
def reference():
    sums={p:h for h,p in (line.split('  ') for line in (root/'reference/tag_sums').read_text().splitlines())}
    n=0
    for folder in ['src','tests','reference/results','reference/results_pool']:
        for f in (root/folder).rglob('*'):
            if not f.is_file() or '__pycache__' in f.parts or f.name.startswith('.'):continue
            key=f.relative_to(root).as_posix().removeprefix('reference/')
            data=f.read_bytes()
            if sums.get(key) not in (sha(data),sha(data.replace(b'\r\n',b'\n'))):
                raise ValueError(key+' failed release check')
            n+=1
    if n!=sum(k.startswith(('tests/','src/','results/','results_pool/')) and k!='results/NUMBER_RECOMPUTE.csv' for k in sums):raise ValueError('release subset size')
    print(n,'reference files passed')
def inputs(fetch=False):
    for line in (root/'data.sha256').read_text().splitlines():
        h,p=line.split('  '); f=root/p
        if not f.exists() and fetch:
            f.parent.mkdir(parents=True,exist_ok=True)
            with urllib.request.urlopen(base+p,timeout=90) as src:
                payload=src.read(16000000)
            if sha(payload)!=h:raise ValueError(p+' upstream hash mismatch')
            with tempfile.NamedTemporaryFile(dir=f.parent) as tmp:
                tmp.write(payload); tmp.flush();os.link(tmp.name,f)
        if not f.exists():raise FileNotFoundError(p+' supply locally or run prepare.py --fetch')
        if sha(f.read_bytes())!=h:raise ValueError(p+' mismatch, kept unchanged')
        print('verified',p)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--fetch',action='store_true')
    group.add_argument('--reference-only',action='store_true')
    a=parser.parse_args()
    reference()
    if not a.reference_only:inputs(a.fetch)
