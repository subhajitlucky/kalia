"""Private, Kaggle CPU only. Human-authored worked mathematics."""
import gzip, hashlib, json, os, random, re, shutil, subprocess, sys, tempfile, tarfile
from collections import Counter
from pathlib import Path
from lxml import html
import requests, tiktoken, numpy as np

inp=Path('/kaggle/input')
out=Path('/kaggle/working/english-02')
if not inp.exists() or list(Path('/dev').glob('nvidia*')):
    raise RuntimeError('Kaggle CPU only')
out.mkdir()
enc=tiktoken.get_encoding('gpt2')
rng=random.Random(5401)
reject=Counter()
def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()

posts,=inp.rglob('posts.jsonl.gz')
source=json.loads(posts.with_name('source.json').read_text())
check(source['sha1']=='6e40030ea91a180fbadb1cf1edfea075994ab1ce' and sha(posts)==source['posts'],'wrong archive')
def stream():
    with gzip.open(posts,'rt') as f:
        yield from map(json.loads,f)

TOPICS=set("""real-analysis complex-analysis functional-analysis calculus multivariable-calculus
linear-algebra abstract-algebra group-theory ring-theory field-theory commutative-algebra
number-theory analytic-number-theory elementary-number-theory algebraic-number-theory
algebraic-geometry differential-geometry general-topology algebraic-topology metric-spaces
probability probability-theory stochastic-processes statistics measure-theory integration
definite-integrals improper-integrals sequences-and-series convergence-divergence limits
ordinary-differential-equations partial-differential-equations differential-equations fourier-analysis
combinatorics graph-theory discrete-mathematics generating-functions recurrence-relations
convex-analysis optimization inequalities matrices eigenvalues-eigenvectors vector-spaces
operator-theory hilbert-spaces manifolds tensor-products category-theory representation-theory
set-theory logic combinatorial-proofs laplace-transform special-functions polynomials
complex-integration contour-integration mathematical-statistics numerical-methods""".split())
BAD=re.compile(r'(?i)\b(?:hint|edit|update|erratum|typo|incorrect|mistake|wrong|am i right|my attempt|my work|what i tried|i tried|stuck|thanks|thank you|please|sorry|your|posted|linked|comments?|another answer|other answer|as above|see above|leave it|left to|homework|chatgpt|wolfram|mathematica|maple|wikipedia|proof verification|is this correct|not sure|possibly|i guess|figure|diagram|picture|image|graph below)\b|https?://|www\.|@[a-zA-Z]|�|<\|endoftext\|>|\\(?:href|url|includegraphics|newcommand|def|html|require|input)\b')
MATH=re.compile(r'(?<!\\)(\$\$|\$)(.+?)(?<!\\)\1|\\\[(.+?)\\\]|\\\((.+?)\\\)',re.S)
WHY=re.compile(r'\b(?:since|because|hence|therefore|thus|so|then|implies|implying|using|applying|substituting|integrating|differentiating|follows|gives|yields|consequently|suppose|assume|observe|notice|indeed|first|finally|where|which means|by)\b',re.I)

def clean(raw):
    doc=html.fragment_fromstring(raw,create_parent='div')
    if any(el.tag not in ('p','br','em','strong','i','b','a','li','ul','ol','blockquote') for el in doc.iterdescendants()):
        return
    for el in doc.iterdescendants():
        if el.tag=='a' and (len(el.text_content())<5 or re.search(r'(?i)\b(here|this|link|answer|wiki|reference)\b',el.text_content())):
            return
        if el.tag in ('p','br','li','blockquote','ul','ol'):
            el.tail='\n'+(el.tail or '')
        if el.tag=='li':
            el.text='• '+(el.text or '')
    text=re.sub(r'\n[ \t\n]*','\n',doc.text_content().strip())
    text=re.sub(r'(?i)(?:^|\s)(?:thank you|thanks)(?: very much| in advance| for your help)?[.!\s]*$','',text).strip()
    text=re.sub(r'(?i)^please (?=(?:show|prove|find|compute|calculate|evaluate|determine|derive|solve)\b)','',text)
    if re.search(r'(?i)\b(?:my (?:solution|proof|approach)|what i have|my question is about|check my|help me|give me|any hints?|i am trying|i have tried|i don.t understand|i think|i believe|is my|can someone|is it correct|i.m confused|the following link|below is|see also|as mentioned|see here|yourself|attached)\b',text):
        return
    if BAD.search(text) or re.search(r'(?i)(?:[a-z0-9._%+-]+@[\w.-]+\.\w+|\\\$)',text):
        return
    formula=[]
    def take(m):
        s=(m[2] or m[3] or m[4]).strip()
        formula.append(s)
        return ' '
    prose=MATH.sub(take,text)
    if not formula or any(not x or '$' in x for x in formula) or re.search(r'[$\\{}^_]|[<>]=?',prose):
        return
    return text,formula,prose

def groups(q,a):
    ids={p[k] for p in (q,a) for k in ('OwnerUserId','LastEditorUserId') if k in p}
    labels={'dev' if int(hashlib.sha256(('5401/'+x).encode()).hexdigest()[:8],16)%10==0 else 'train' for x in ids}
    return labels.pop() if len(labels)==1 else None

def credit(p):
    return {**{k:v for k,v in p.items() if k!='Body'},'url':'https://math.stackexchange.com/'+('a/' if 'ParentId' in p else 'q/')+p['Id'],
        'license_url':'https://creativecommons.org/licenses/by-sa/'+p['ContentLicense'].split()[-1]+'/',
        'original_body_sha256':hashlib.sha256(p['Body'].encode()).hexdigest()}

def pairs():
    qs={}
    for q in stream():
        if 'AcceptedAnswerId' not in q:
            continue
        if not TOPICS.intersection(re.split(r'[<>|]',q['Tags'])) or BAD.search(q.get('Title','')) or len(q['Body'])>1700:
            reject['question_scope']+=1
            continue
        qs[q['AcceptedAnswerId']]=q
    print('scope',len(qs),flush=True)
    for a in stream():
        q=qs.pop(a['Id'],None)
        if not q or a.get('ParentId')!=q['Id']:
            continue
        split=groups(q,a)
        if not split or any(p.get('ContentLicense') not in ('CC BY-SA 2.5','CC BY-SA 3.0','CC BY-SA 4.0') or not p['author'] or ('LastEditorUserId' in p and not p['editor']) for p in (q,a)):
            reject['split_or_credit']+=1
            continue
        if len(a['Body'])>3600:
            reject['oversize']+=1
            continue
        question=clean(q['Body'])
        answer=clean(a['Body'])
        if not question or not answer:
            reject['format_or_context']+=1
            continue
        qt,qm,qp=question
        at,am,ap=answer
        reasons=WHY.findall(ap.lower())
        if (len(re.findall(r'[A-Za-z]{2,}',ap))<35 or len(set(reasons))<2 or
            len(am)<3 or sum(map(len,am))<90 or
            len(re.findall(r'=|<|>|\\(?:le|ge|implies|iff|to|sim|equiv|lt|gt)', ' '.join(am)))<3 or
            len(re.findall(r'[A-Za-z]{2,}',qp))<2 or
            not re.search(r'(?i)\?|\b(?:show|prove|find|compute|calculate|evaluate|determine|establish|derive|solve|demonstrate)\b',qp) or
            re.search(r'(?i)\b(?:can you|try to|can anyone|how do|how can|rest is|finish|complete the proof|should be able|can be shown|easy to see|straightforward|obvious|trivial)\b',ap) or
            at.endswith((':',',','?','...')) or 'Solution\n' in qt or
            (int(a['Score'])<5 and len(set(reasons))<3) or
            len(re.findall(r'(?i)\b(?:the|it|we|a|of|that|is|in|for|to|and|this|as|if)\b',ap))<5):
            reject['depth_or_incomplete']+=1
            continue
        text='Problem\n'+qt+'\n\nSolution\n'+at
        ids=enc.encode_ordinary(text)
        if len(ids)>1023 or len(ids)<220:
            reject['context']+=1
            continue
        yield dict(split=split,question=credit(q),answer=credit(a),text=text),qm+am,ids
    reject['missing_eligible_answer']=len(qs)

def katex(tmp):
    # Fetch the published KaTeX distribution, never evaluate post text as code.
    import base64
    meta=requests.get('https://registry.npmjs.org/katex/0.16.22',timeout=40).json()
    tar=requests.get(meta['dist']['tarball'],timeout=60).content
    check('sha512-'+base64.b64encode(hashlib.sha512(tar).digest()).decode()==meta['dist']['integrity'],'katex')
    arc=tmp/'k.tgz'
    arc.write_bytes(tar)
    with tarfile.open(arc) as z:
        (tmp/'katex.js').write_bytes(z.extractfile('package/dist/katex.js').read())
    node=shutil.which('node')
    if not node:
        subprocess.run([sys.executable,'-m','pip','install','-q','--target',str(tmp/'nodejs'),'nodejs-wheel-binaries'],check=True)
        node=next(str(p) for p in (tmp/'nodejs').rglob('node') if p.is_file())
    (tmp/'validate.js').write_text("""
const k=require('./katex.js'), rl=require('readline').createInterface({input:process.stdin})
const cache=new Map()
function valid(s) {
 if(cache.has(s)) return cache.get(s)
 let ok=false
 try {let v=k.renderToString(s,{throwOnError:true,trust:false,strict:'ignore',maxExpand:400,maxSize:50,output:'mathml'})
      ok=!v.includes('katex-error') && !v.includes('mathcolor="#cc0000"')}
 catch(e) {}
 if(s.length<80 && cache.size<150000) cache.set(s,ok)
 return ok
}
rl.on('line',line=>console.log(JSON.parse(line).every(valid)?'1':'0'))
""")
    return subprocess.Popen([node,str(tmp/'validate.js')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)

def render(tmp):
    proc=katex(tmp)
    for r,formula,ids in pairs():
        proc.stdin.write(json.dumps(formula)+'\n')
        proc.stdin.flush()
        verdict=proc.stdout.readline().strip()
        check(verdict in ('0','1'),'renderer failure')
        if verdict=='0':
            reject['math_render']+=1
            continue
        r['formula_count']=len(formula)
        yield r,np.asarray(ids,dtype='<u2')
    proc.stdin.close()
    check(proc.wait()==0,'renderer failed')

powers=np.array([pow(1000003,i,1<<64) for i in range(13)],dtype=np.uint64)
def grams(ids):
    if len(ids)<13:
        return np.empty(0,dtype=np.uint64)
    return np.lib.stride_tricks.sliding_window_view(ids,13).astype(np.uint64)@powers

def hits(ids,refs):
    windows=grams(ids)
    return np.any(refs[np.searchsorted(refs,windows).clip(max=len(refs)-1)]==windows)

def exclusions():
    idx,=inp.rglob('references.bin')
    check(sha(idx)==BOOKS['excluded']['sha256'],'reference index')
    parts=[np.fromfile(idx,dtype='<u8')]
    for prefix,meta in [('books-01',BOOKS),('math-01',ARCHIVE),('math-1024',MM),('lean-strict',LEAN)]:
        for name in ('train.bin','dev.bin'):
            if prefix=='lean-strict':
                path,=inp.rglob('lean-strict/'+name)
            else:
                path=idx.with_name(prefix+'-'+name)
            check(sha(path)==meta['files'][name],str(path))
            arr=np.fromfile(path,dtype='<u2')
            for i in range(0,len(arr),200000):
                parts.append(grams(arr[i:i+200012]))
    return np.unique(np.concatenate(parts))

def norm(s):
    return ' '.join(re.findall(r'[a-z]+|\d+|[^\s\w]',s.lower()))

def select(rows,refs):
    seen=set()
    shingles=set()
    dev=[]
    devrefs=None
    for r,ids in sorted(rows,key=lambda z:(z[0]['split'],-int(z[0]['answer']['Score']))):
        if r['split']=='train' and devrefs is None:
            check(dev,'empty dev')
            devrefs=np.unique(np.concatenate(dev))
        if hits(ids,refs) or (devrefs is not None and hits(ids,devrefs)):
            reject['overlap']+=1
            continue
        q,a=map(norm,r['text'].split('\n\nSolution\n',1))
        keys=[hashlib.sha256(t.encode()).digest() for t in (q,a)]
        words=a.split()
        fingerprints={hashlib.blake2b(' '.join(words[i:i+12]).encode(),digest_size=8).digest() for i in range(len(words)-11)}
        if seen.intersection(keys) or len(fingerprints & shingles)>=.5*len(fingerprints):
            reject['duplicate']+=1
            continue
        seen.update(keys)
        shingles.update(fingerprints)
        if r['split']=='dev':
            dev.append(grams(ids))
        yield r,ids

def pack(split,rows):
    rng.shuffle(rows)
    with (out/(split+'.bin')).open('wb') as b,(out/(split+'.jsonl')).open('w') as f:
        for r,ids in rows:
            r.update(offset=b.tell()//2,length=len(ids),sha256=hashlib.sha256(r['text'].encode()).hexdigest())
            b.write(ids.tobytes()+np.asarray([50256],dtype='<u2').tobytes())
            f.write(json.dumps(r,ensure_ascii=False)+'\n')

def verify(split,refs):
    ids=np.fromfile(out/(split+'.bin'),dtype='<u2')
    pos=0
    authors=set()
    posts=set()
    topics=Counter()
    licenses=Counter()
    formulas=0
    with (out/(split+'.jsonl')).open() as f:
        for n,r in enumerate(map(json.loads,f),1):
            end=pos+r['length']
            check(r['offset']==pos and ids[end]==50256 and 220<=end-pos<=1023 and
                  enc.decode(ids[pos:end].tolist(),errors='strict')==r['text'] and
                  enc.encode_ordinary(r['text'])==ids[pos:end].tolist(),'round trip')
            check(not hits(ids[pos:end],refs),'overlap')
            q,a=r['question'],r['answer']
            check(q['AcceptedAnswerId']==a['Id'] and q['Id']==a['ParentId'] and
                  groups(q,a)==split==r['split'] and int(a['Score'])>=2,'pair')
            for p in [q,a]:
                check(p['Id'] not in posts and max(p['CreationDate'],p.get('LastEditDate',''))<'2022-11-01','post')
                posts.add(p['Id'])
                licenses[p['ContentLicense']]+=1
                authors.update(p[k] for k in ('OwnerUserId','LastEditorUserId') if k in p)
            topics.update(TOPICS.intersection(re.split(r'[<>|]',q['Tags'])))
            formulas+=r['formula_count']
            pos=end+1
    check(pos==len(ids),'length')
    return dict(tokens=pos-n,records=n,formulas=formulas,contributors=len(authors),topics=topics,licenses=licenses),authors

with tempfile.TemporaryDirectory() as tmp:
    rows=list(render(Path(tmp)))
print('rendered',len(rows),reject,flush=True)
refs=exclusions()
print('references ready',len(refs),flush=True)
selected=list(select(rows,refs))
stats={}
for split in ['dev','train']:
    pack(split,[(r,ids) for r,ids in selected if r['split']==split])
    stats[split],users=verify(split,refs)
    if split=='dev':
        held=users
        refs=np.unique(np.concatenate([refs]+[grams(ids) for r,ids in selected if r['split']=='dev']))
    else:
        check(not held & users,'shared contributor')
    print(split,stats[split],flush=True)
sample=random.Random(5402).sample((out/'train.jsonl').read_text().splitlines(),40)
for i in range(0,40,10):
    (out.parent/("review"+str(i)+".txt")).write_text("\n\n".join(str(j)+" "+r["answer"]["url"]+"\n"+r["text"] for j,r in enumerate(map(json.loads,sample[i:i+10]),i+1)))
preview='\n\n'.join(str(i)+' '+r['answer']['url']+'\n'+r['text'] for i,r in enumerate(map(json.loads,sample),1))
(out.parent/'review.txt').write_text(preview)
(out/'NOTICE.txt').write_text('Mathematics Stack Exchange contributors. Posts and modified text retain CC BY-SA terms per contribution. See JSONL author, editor, source permalink, license URL and revisions at https://math.stackexchange.com/posts/{Id}/revisions for full credit. HTML formatting and links removed, list markers and headings added, whitespace normalized and some courtesies stripped. Keep indexes with binaries. Private candidate pending review.\n')
report=dict(source=source,stats=stats,rejected=reject,seed=5402,context=1024,dtype='<u2',tokenizer='gpt2',eos=50256,
            sample_sha256=hashlib.sha256(preview.encode()).hexdigest(),files={p.name:sha(p) for p in out.iterdir()})
(out/'manifest.json').write_text(json.dumps(report,indent=2,sort_keys=True))
print('verified',reject,flush=True)
