"""NaturalProofs 2021, ProofWiki edition. Requires the Kaggle packaging script."""
import json, hashlib, re, html, random, shutil, subprocess, sys, tarfile, tempfile
from urllib.parse import quote
from pathlib import Path
from collections import Counter
import requests, tiktoken, numpy as np

inp=Path('/kaggle/input')
if not inp.is_dir() or list(Path('/dev').glob('nvidia*')):
    raise RuntimeError('Kaggle CPU only')
out=Path('/kaggle/working/worked-01')
out.mkdir()
enc=tiktoken.get_encoding('gpt2')
rng=random.Random(5410)
reject=Counter()
def check(ok,msg):
    if not ok:
        raise ValueError(msg)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

source,=inp.rglob('naturalproofs_proofwiki.json')
fingerprint=sha(source)
check(fingerprint=='5ecbad2ad0078aa679d48d219148a96bca2c9bc2a3c04d8476b7eb725602f5a5','dataset')
db=json.loads(source.read_bytes())
splits=db['splits']
held={i for k in ('valid','test') for i,_ in splits[k]['examples']}
dev={i for i,_ in splits['valid']['examples']}-{i for i,_ in splits['test']['examples']}
train=set(splits['train']['ref_ids'])-held
templates={'paren':'(#1)','set':r'\{#1\}','sqbrk':'[#1]','norm':r'\Vert #1\Vert',
           'size':r'\vert #1\vert','tuple':'(#1)','struct':r'\langle #1\rangle',
           'map':'#1(#2)','openint':'(#1,#2)','closedint':'[#1,#2]','abs':r'\vert #1\vert'}
single={letter:r'\mathbb{'+letter+'}' for letter in 'NRZQC'}
single.update({'d':r'\mathrm{d}','rd':r'\mathrm{d}','divides':r'\mid'})
atom=re.compile(r'\\[A-Za-z]+|\\.|[^\s]')
def normalize(s):
    def grab(pos):
        m=atom.search(s,pos)
        if not m or m[0]=='}':
            raise ValueError('argument')
        if m[0]!='{':
            if m[0][1:] in templates:
                raise ValueError('ambiguous')
            return m[0],m.end()
        depth=1
        for t in atom.finditer(s,m.end()):
            depth+=(t[0]=='{')-(t[0]=='}')
            if depth==0:
                return s[m.end():t.start()],t.end()
        raise ValueError('braces')
    p=0
    items=[]
    for m in re.finditer(r'\\([a-zA-Z]+)',s):
        if m.start()<p:
            continue
        name=m[1]
        if name in templates:
            result=templates[name]
            end=m.end()
            for key in ['#1','#2']:
                if key in result:
                    arg,end=grab(end)
                    result=result.replace(key,normalize(arg))
            items.extend([s[p:m.start()],result])
            p=end
        elif name in single:
            items.extend([s[p:m.start()],single[name]+' '])
            p=m.end()
    return ''.join(items)+s[p:]

link=re.compile(r'\[\[([^\[\]\n]+)\]\]')
def wiki(lines):
    raw=html.unescape('\n'.join(lines))
    if re.search(r'(?i)https?://|(?:file|category|image|user|talk):|(?:proofwanted|proof wanted|handwaving|missinglinks|questionable)|<[/!a-zA-Z]+[ >]|#REDIRECT|�',raw):
        raise ValueError('context')
    raw=link.sub(lambda m:m[1].split('|')[-1].removeprefix('Definition:'),raw)
    raw=raw.replace("''","").replace('{{iff}}','if and only if')
    raw=re.sub(r'\{\{[Dd]efof\|([^{}|]+)\}\}',r'Definition of \1',raw)
    def equation(m):
        fields={}
        for part in m[1].split('|')[1:]:
            k,sep,v=part.partition('=')
            k=k.strip()
            if not sep or k not in ('l','r','c','ll','n') or k in fields:
                raise ValueError('unsupported equation')
            fields[k]=v.strip()
        if not fields.get('r') or '$' in fields['r']+fields.get('l',''):
            raise ValueError('empty equation')
        prefix='('+fields['n']+') ' if fields.get('n') else ''
        comment=' — '+fields['c'] if fields.get('c') else ''
        return prefix+'$'+fields.get('ll','')+' '+fields.get('l','')+' = '+fields['r']+'$'+comment
    raw=re.sub(r'(?ms)^\s*\{\{eqn\s*(\|.*?)^\s*\}\}[ \t]*$',equation,raw)
    raw=re.sub(r'\{\{(?:begin|end)-eqn\}\}','',raw)
    raw='\n'.join(x.strip().lstrip(':').strip() for x in raw.splitlines() if x.strip())
    formula=[]
    def conv(m):
        s=normalize(m[1].strip()).strip()
        if not s or '#' in s or re.search(r'\\(?:def|input|href|html|include|url|require|newcommand|O)\b',s):
            raise ValueError('unsafe or ambiguous')
        formula.append(s)
        return '$'+s+'$'
    text=re.sub(r'\$([^$\n]+)\$',conv,raw)
    prose=re.sub(r'\$[^$\n]+\$',' ',text)
    if re.search(r'[\[\]{}$\\|_]|==|[a-z0-9]{26}|(?i:see below|as above|previous proof|proof [0-9]|to be completed|the diagram|the figure|left as an exercise)',prose):
        raise ValueError('markup')
    return text,formula,prose

def pairs():
    for t in db['dataset']['theorems']:
        idx=t['id']
        if (idx not in train and idx not in dev) or not t['proofs']:
            reject['reserved_or_absent']+=1
            continue
        split='train' if idx in train else 'dev'
        if split=='train' and set(t['ref_ids']) & held:
            reject['held_ref']+=1
            continue
        try:
            statement,f1,prose=wiki(t['contents'])
        except ValueError as e:
            reject[str(e)]+=1
            continue
        if not statement or len(prose.split())<3 or statement.endswith(':'):
            reject['statement']+=1
            continue
        for j,proof in enumerate(t['proofs']):
            if split=='train' and set(proof['ref_ids']) & held:
                reject['held_ref']+=1
                continue
            lines=proof['contents']
            stop=[i for i,s in enumerate(lines) if re.fullmatch(r'\s*\{\{qed\}\}\s*',s,re.I)]
            if len(stop)!=1 or any(not re.fullmatch(r'\[\[Category:.*\]\]|[a-z0-9]{25,}|',s.strip()) for s in lines[stop[0]+1:]):
                reject['no_clean_end']+=1
                continue
            try:
                prooftext,f2,english=wiki(lines[:stop[0]])
            except ValueError as e:
                reject[str(e)]+=1
                continue
            if (len(re.findall(r'[A-Za-z]{2,}',english))<25 or len(f2)<4 or
                prooftext.count('\n')<4 or len(set(f2))<3 or prooftext.endswith((':',',','=')) or
                not re.search(r'(?i)\b(?:by|since|therefore|so|thus|hence|because|then|from|follows|implies|suppose|using|gives|if)\b',english)):
                reject['depth']+=1
                continue
            text='Theorem\n'+statement+'\n\nProof\n'+prooftext
            ids=enc.encode_ordinary(text)
            if not 160<=len(ids)<=1023:
                reject['length']+=1
                continue
            yield dict(split=split,id=idx,proof=j,title=t['title'],categories=t['categories'],
                url='https://proofwiki.org/wiki/'+quote(t['title'].replace(' ','_')),
                author='ProofWiki contributors',license='CC BY-SA 3.0',text=text),f1+f2,ids

