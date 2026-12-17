"""Source preparation. No model code or model artifacts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, requests, re, tarfile, hashlib, tempfile, gzip, shutil
root=Path('/kaggle/input')
if not root.exists() or list(Path('/dev').glob('nvidia*')):
    raise RuntimeError('Kaggle CPU only')
def repo(name):
    try:
        url='https://api.github.com/repos/'+name+'/commits'
        info=requests.get(url,params={'until':'2022-10-31T00:00:00Z','per_page':1},timeout=30).json()[0]
        rev=info['sha']
        base='https://raw.githubusercontent.com/'+name+'/'+rev+'/'
        key=name.split('/')[-1]
        license=requests.get(base+'LICENSE',timeout=35).content
        print(name,rev,license[:60],flush=True)
        if key!='cpython' and not license.lstrip().startswith(b'Attribution 4.0 International'):
            return
        if key=='cpython' and b'PYTHON SOFTWARE FOUNDATION LICENSE' not in license:
            return
        folder=Path(key)
        folder.mkdir()
        (folder/'LICENSE.txt').write_bytes(license)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'src.tgz'
            dig=hashlib.sha256()
            with requests.get('https://codeload.github.com/'+name+'/tar.gz/'+rev,stream=True,timeout=150) as resp,path.open('wb') as out:
                resp.raise_for_status()
                for block in resp.iter_content(2**20):
                    dig.update(block)
                    out.write(block)
            count=0
            with tarfile.open(path) as tar,gzip.open(folder/'docs.jsonl.gz','wt') as out:
                for m in tar:
                    f=m.name.partition('/')[2]
                    if not m.isfile() or m.size>6_000_000: continue
                    if f.endswith(('.collection.xml','.cnxml')) or f.startswith('Doc/') and f.endswith('.rst') or f=='README.md':
                        raw=tar.extractfile(m).read().decode()
                        if f.endswith('.collection.xml'):
                            print(f,re.findall('licenses/[^"]+',raw)[:1],flush=True)
                        out.write(json.dumps([f,raw])+'\n')
                        count+=1
            (folder/'metadata.json').write_text(json.dumps(dict(repo=name,rev=rev,sha256=dig.hexdigest(),files=count)))
            print(name,count,flush=True)
    except Exception as e:
        print(name,str(e)[:240],flush=True)
def papers():
    src=next(root.rglob('arxiv-metadata-oai-snapshot.json'))
    n=0
    dig=hashlib.sha256()
    with src.open('rb') as f,gzip.open('research.jsonl.gz','wt') as out:
        for line in f:
            dig.update(line)
            if b'creativecommons.org/licenses/by/4.0' not in line: continue
            p=json.loads(line)
            if p['license'].rstrip('/') not in ('http://creativecommons.org/licenses/by/4.0','https://creativecommons.org/licenses/by/4.0') or p['update_date']>='2022-11-01': continue
            if not re.match(r'^(cs\.(RO|SY|CV|AI|DS|CG|LG|CL)|eess\.|math\.|physics\.|stat\.|quant-ph)',p['categories']):continue
            if re.search(r'(?i)withdraw|erratum|retract|corrigendum',str(p['comments'])+p['title']): continue
            out.write(json.dumps({k:p[k] for k in ('id','title','authors','authors_parsed','abstract','license','categories','update_date','versions')})+'\n')
            n+=1
    print('papers',n,flush=True)
    Path('research.json').write_text(json.dumps(dict(records=n,sha256=dig.hexdigest())))
with ThreadPoolExecutor(3) as pool:
    futures=[pool.submit(papers)]+[pool.submit(repo,name) for name in ['python/cpython','openstax/osbooks-writing-guide','openstax/osbooks-psychology','openstax/osbooks-introduction-sociology','openstax/osbooks-chemistry-bundle']]
    for f in futures: f.result()
