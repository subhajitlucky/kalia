"""Exact decimal representations and integer arithmetic for Kalia 1C."""
from math import prod
small='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
tens='zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()
def words(n):
    if n<20: return small[n]
    for unit,name in ((1000,'thousand'),(100,'hundred')):
        if n>=unit:
            a,b=divmod(n,unit)
            return words(a)+' '+name+(' '+words(b) if b else '')
    a,b=divmod(n,10)
    return tens[a]+('-'+small[b] if b else '')
def parse(s):
    total=w=0
    for p in s.replace('-',' ').split():
        if p=='thousand': total+=1000*w; w=0
        elif p=='hundred': w*=100
        elif p in small: w+=small.index(p)
        else: w+=10*tens.index(p)
    return total+w
def representation(r):
    k=r.choice(['repeat','join','read','write','ungroup','recover'])
    n=r.randint(3,6)
    s=str(r.randint(10**(n-1),10**n-1))
    v=int(s)
    a=' '.join(s)
    assert parse(words(v))==v==sum(int(c)*10**j for j,c in enumerate(s[::-1]))
    if k=='repeat':
        q=r.choice([f'Copy {s} without changing any digits.',f'Repeat the number {s} exactly.',f'Transcribe this integer unchanged: {s}.'])
        return k,(v,),q,[],s
    if k=='join':
        q=r.choice([f'Join these digits in order: {a}.',f'Write {a} as a single numeral, keeping every digit in order.'])
        y=0
        for c in s: y=10*y+int(c)
        assert y==v
        return k,(v,),q,[],str(y)
    if k=='read':
        q=r.choice([f'Write {words(v)} in digits.',f'Convert the words "{words(v)}" to an integer in decimal notation.'])
        return k,(v,),q,[],s
    if k=='write':
        q=r.choice([f'Spell out {v} in English.',f'Write the integer {v} in words.'])
        return k,(v,),q,[],words(v)
    if k=='ungroup':
        if n<4: return
        fmt=f'{v:,}'
        assert fmt.replace(',','')==s
        q=r.choice([f'Remove the thousands separator from {fmt}.',f'Rewrite {fmt} using digits only.'])
        return k,(v,),q,[],s
    j=r.randrange(n)
    masked=s[:j]+'?'+s[j+1:]
    target=sum(map(int,s))
    rest=sum(int(c) for c in masked if c!='?')
    assert str(target-rest)==s[j]
    q=r.choice([f'The digits of {masked} add to {target}. Which digit is missing?',f'Replace ? in {masked} so that the digit sum is {target}. Identify the missing digit.'])
    return k,(v,j),q,[f'The visible digits sum to {rest}.',f'Subtract from the required total: {target} - {rest} = {s[j]}.'],s[j]

def columns(a,b,minus):
    base=1
    carry=total=0
    steps=[]
    while a or b:
        a,x=divmod(a,10)
        b,y=divmod(b,10)
        if minus:
            diff=x-y-carry
            c=int(diff<0)
            v=diff+10*c
            steps.append(f'Place {base}: {x} - {y} - {carry} = {diff}. '+(f'Borrow ten to write {v}.' if c else f'Write {v} without borrowing.'))
        else:
            w=x+y+carry
            c,v=divmod(w,10)
            steps.append(f'Place {base}: {x} + {y} + {carry} = {w}. Write {v} and carry {c}.')
        assert 0<=v<=9
        total+=base*v
        base*=10
        carry=c
    if minus: assert carry==0
    elif carry:
        steps.append(f'Write the final carry {carry} in the {base} place.')
        total+=carry*base
    return total,steps

def arithmetic(r):
    m=r.choice(['add','subtract','multiply','divide','remainder_div','two_operations'])
    cap=r.choice([99,999,9999])
    a,b=sorted([r.randint(10,cap),r.randint(10,cap)],reverse=True)
    steps=[]
    key=(a,b)
    if m in ('add','subtract'):
        minus=m=='subtract'
        if not minus and r.getrandbits(1): a,b=b,a
        sign='-' if minus else '+'
        q=r.choice([f'Calculate {a} {sign} {b}.',f'{a} {sign} {b} =',f'Subtract {b} from {a}.' if minus else f'Add {a} and {b}.'])
        total,steps=columns(a,b,minus)
        assert total==(a-b if minus else a+b)
    elif m=='multiply':
        if b>999: b=r.randint(11,99)
        key=tuple(sorted((a,b)))
        if r.getrandbits(1): a,b=b,a
        q=r.choice([f'What is {a} times {b}?',f'{a} * {b} =',f'Find the product of {a} and {b}.'])
        parts=[]
        for j,c in enumerate(str(b)[::-1]):
            d=int(c)*10**j
            if d:
                part=sum([a]*int(c))*10**j
                assert part==a*d
                parts.append(part)
                steps.append(f'{a} times {d} gives {part}.')
        total=sum(parts)
        if len(parts)>1: steps.append(' + '.join(map(str,parts))+f' = {total}.')
        assert total==a*b
    elif m in ('divide','remainder_div'):
        d=r.randint(2,99)
        rem=0 if m=='divide' else r.randint(1,d-1)
        v=a*d+rem
        key=(v,d)
        div,res=divmod(v,d)
        assert div==a and res==rem and div*d+rem==v
        q=r.choice([f'Calculate {v} divided by {d}.',f'{v} / {d} =']) if not rem else r.choice([f'Give the quotient and remainder for {v} divided by {d}.',f'Divide {v} by {d} and report both integer quotient and remainder.'])
        running=prefix=0
        for digit in str(v):
            partial=10*running+int(digit)
            qdigit,running=divmod(partial,d)
            assert 0<=qdigit<=9 and 0<=running<d and partial==d*qdigit+running
            if qdigit or prefix:
                prefix=10*prefix+qdigit
                steps.append(f'{partial} = {d} × {qdigit} + {running}. The quotient so far is {prefix}.')
        assert (prefix,running)==(div,rem)
        steps.insert(0,'Divide from left to right. Append each new digit to the remainder before dividing again.')
        steps.append(f'Check: {d} × {div} + {rem} = {v}, with {rem} less than {d}.')
        total=f'{div} remainder {rem}' if rem else div
    else:
        f=r.randint(2,24)
        key=(a,b,f)
        q=r.choice([f'Evaluate {a} - {b} + {f} × {b}.',f'Multiply {b} by {f}, then add the difference between {a} and {b}.'])
        total=a-b+f*b
        steps=[f'The product is {f} × {b} = {f*b}.',f'The difference is {a} - {b} = {a-b}.',f'Add the results: {a-b} + {f*b} = {total}.']
        assert total==a+sum([b]*(f-1))
    return m,key,q,steps,str(total)

def generate(k,r):
    return representation(r) if k=='A' else arithmetic(r)
