from pathlib import Path
import json,requests,hashlib,tarfile,io
if not Path('/kaggle/input').is_dir() or list(Path('/dev').glob('nvidia*')):
    raise RuntimeError('Kaggle CPU only')
repo='openstax/osbooks-calculus-bundle'
res=requests.get('https://api.github.com/repos/'+repo+'/commits?until=2022-10-31T00:00:00Z&per_page=1',timeout=40)
print(res.status_code,res.text[:260],flush=True)
rev=res.json()[0]['sha']
arc=requests.get('https://codeload.github.com/'+repo+'/tar.gz/'+rev,timeout=300).content
print(rev,hashlib.sha256(arc).hexdigest(),len(arc),flush=True)
with tarfile.open(fileobj=io.BytesIO(arc)) as t:
    n=0
    for m in t:
        if not m.isfile():
            continue
        name=m.name.split('/',1)[1]
        if name.endswith('.cnxml') or name.endswith('.collection.xml') or name=='README.md' or name.startswith('LICENSE'):
            data=t.extractfile(m).read()
            if not name.endswith('.cnxml'):
                print(name,data[:650])
            elif b'<example' in data and n<2:
                i=data.find(b'<example')
                print(data[i:i+1350])
                n+=1
Path('calculus.tgz.bin').write_bytes(arc)
