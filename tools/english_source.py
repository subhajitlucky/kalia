from pathlib import Path
import requests, json, subprocess, hashlib, shutil, sys, tempfile, gzip
from lxml import etree
if not Path('/kaggle/working').exists() or list(Path('/dev').glob('nvidia*')):
    raise RuntimeError("Kaggle CPU only")
name='math.stackexchange.com.7z'
print("starting",shutil.which('7z'),flush=True)
for item in ('stackexchange','stackexchange_202407','stackexchange_202312'):
    try:
        meta=requests.get('https://archive.org/metadata/'+item,timeout=35).json()
        entry=next(x for x in meta['files'] if x['name']==name)
        url='https://archive.org/download/'+item+'/'+name
        print(url,entry.get('size'),entry.get('sha1'),flush=True)
        response=requests.get(url,stream=True,timeout=90)
        response.raise_for_status()
        break
    except Exception as e:
        print(item,str(e)[:150],flush=True)
else:
    for q in ('stackexchange','math.stackexchange','proofwiki'):
        print([x['id'] for x in requests.get('https://huggingface.co/api/datasets',params={'search':q,'limit':100}).json()],flush=True)
    raise RuntimeError('No archive')
with tempfile.TemporaryDirectory() as tmp:
    arc=Path(tmp)/name
    h=hashlib.sha1()
    with arc.open('wb') as f:
        for b in response.iter_content(2**20):
            f.write(b)
            h.update(b)
            if f.tell()%(512*2**20)==0: print(f.tell(),flush=True)
    if h.hexdigest()!=entry['sha1']:
        raise ValueError('archive digest')
    print('downloaded',flush=True)
    if not shutil.which('7z'):
        subprocess.run([sys.executable,'-m','pip','install','-q','py7zr'],check=True)
        import py7zr
        with py7zr.SevenZipFile(arc) as z:
            z.extract(path=tmp,targets=['Users.xml','Posts.xml'])
    def rows(file):
        if shutil.which('7z'):
            proc=subprocess.Popen(['7z','x','-so',str(arc),file],stdout=subprocess.PIPE)
            stream=proc.stdout
        else:
            stream=(Path(tmp)/file).open('rb')
        with stream:
            for line in stream:
                if line.lstrip().startswith(b'<row '):
                    yield dict(etree.fromstring(line).attrib)
        if shutil.which('7z') and proc.wait()!=0:
            raise ValueError(file)
    authors={u['Id']:u['DisplayName'] for u in rows('Users.xml')}
    print('users ready',len(authors),flush=True)
    counts=[0,0,0]
    with gzip.open('posts.jsonl.gz','wt',compresslevel=2) as out:
        for p in rows('Posts.xml'):
            t=int(p['PostTypeId'])
            if t not in (1,2) or p.get('ClosedDate') or p.get('CommunityOwnedDate'):
                continue
            if max(p['CreationDate'],p.get('LastEditDate',''))>='2022-11-01' or p.get('OwnerUserId') not in authors:
                continue
            if t==1 and (not p.get('AcceptedAnswerId') or int(p['Score'])<0):
                continue
            if t==2 and (int(p['Score'])<2 or len(p['Body'])<320):
                continue
            r={k:p[k] for k in ('Id','OwnerUserId','CreationDate','LastEditDate','LastEditorUserId','Score','ContentLicense','ParentId','AcceptedAnswerId','Tags','Body','Title') if k in p}
            r['author']=authors[p['OwnerUserId']]
            r['editor']=authors.get(p.get('LastEditorUserId'))
            out.write(json.dumps(r,ensure_ascii=False)+'\n')
            counts[t]+=1
    print(counts,flush=True)
    Path('source.json').write_text(json.dumps(dict(url=url,sha1=h.hexdigest(),counts=counts,posts=hashlib.sha256(Path('posts.jsonl.gz').read_bytes()).hexdigest())))
