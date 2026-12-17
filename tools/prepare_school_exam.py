import argparse
import sys,json,random,hashlib,ast,sysconfig,base64,collections
from pathlib import Path
sys.path.insert(0,'tools')
from kalia_school_math import *
cli=argparse.ArgumentParser(description='From repository root, rebuild the exam and prepare a private CPU pilot.')
cli.add_argument('source',type=Path,help='SVAMP.json from pinned revision in exam README')
cli.add_argument('stage',type=Path,help='Kaggle submission directory')
args=cli.parse_args()
d=Path('eval/school_math_v1');src=args.source
d.mkdir(parents=True,exist_ok=True)
assert hashlib.sha256(src.read_bytes()).hexdigest()=='5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e'
rng=random.Random(20261209);groups=collections.defaultdict(list); bodies={}
for r in json.loads(src.read_text()):
 q=(r['Body'].strip()+' '+r['Question'].strip()).strip()
 bodies[r['ID']]=r['Body']; row=dict(id=r['ID'],q=q,eq=r['Equation'],answer=r['Answer'])
 if grade(row['eq'],row)!=[True,True]: continue
 groups[r['Type'].replace('Divison','Division')].append(row)
# Avoid identical story bodies across development and exam.
used=set();usedq=set();splits={'exam':[],'dev':[]}
for rows in groups.values():
 rng.shuffle(rows)
 for split,n in [('exam',50),('dev',10)]:
  count=0
  for r in rows:
   key=' '.join(re.findall(r'[a-z]+',r['q'].rsplit('?',1)[0].lower()))
   stem=' '.join(re.findall(r'[a-z]+',bodies[r['id']].lower()))
   if key in usedq or stem in used:continue
   splits[split].append(r);used.add(stem);usedq.add(key);count+=1
   if count==n:break
  assert count==n,(split,count)
for s,rows in splits.items():
 rng.shuffle(rows);(d/(s+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
assert not {r['q'] for r in synthetic()}&{r['q'] for r in splits['exam']+splits['dev']}
preds=[dict(id=r['id'],prediction=rules(r['q']),grade=grade(rules(r['q']),r)) for r in splits['exam']]
(d/'rule-results.json').write_text(json.dumps(preds,indent=2))
print('baseline:',[sum(p['grade'][i] for p in preds) for i in range(2)])
stage=args.stage;stage.mkdir(parents=True,exist_ok=True)
stdlib=Path(sysconfig.get_path('stdlib')); prose=[]
for name in ['calendar','textwrap','statistics','fractions','pathlib','functools']:
 mod=ast.parse((stdlib/(name+'.py')).read_text())
 prose.extend(x for node in ast.walk(mod) if isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef)) and (x:=ast.get_docstring(node)))
s="import base64,sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path.cwd()))\n"
for n,b in [('model.py',Path('model.py').read_bytes()),('dev.json',(d/'dev.json').read_bytes()),('prose.txt','\n'.join(prose).encode()),('PYTHON-LICENSE.txt',(stdlib/'LICENSE.txt').read_bytes())]:
 s+='Path('+repr(n)+').write_bytes(base64.b64decode('+repr(base64.b64encode(b).decode())+'))\n'
(stage/'run.py').write_text(s+Path('tools/kalia_school_math.py').read_text()+'\npilot()\n')
(stage/'kernel-metadata.json').write_text(json.dumps(dict(id='subhajitlucky/kalia-school-scratch-pilot',title='KALIA School Scratch Pilot',code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_internet=True,kernel_sources=['subhajitlucky/kalia-n4-equation-retrain'])))
print('questions',len(splits['exam']),len(splits['dev']),len(synthetic()))
