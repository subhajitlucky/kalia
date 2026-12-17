import requests,hashlib,json
from pathlib import Path
if not Path('/kaggle/input').exists() or list(Path('/dev').glob('nvidia*')):
    raise RuntimeError('CPU only')
for domain,code in [('proofwiki',4902289)]:
    name='naturalproofs_'+domain+'.json'
    for url in [f'https://zenodo.org/records/{code}/files/{name}?download=1',f'https://zenodo.org/api/records/{code}/files/{name}/content']:
        try:
            res=requests.get(url,timeout=100)
            print(url,res.status_code,len(res.content),hashlib.sha256(res.content).hexdigest(),flush=True)
            data=res.json()
            print(data.keys(),str(data['dataset'].keys()),str(data['splits'].keys()),flush=True)
            Path(name).write_bytes(res.content)
            print(str(data['dataset']['theorems'][123])[:1800],str(data['splits'])[:240],flush=True)
            break
        except Exception as e:
            print(str(e)[:120])
