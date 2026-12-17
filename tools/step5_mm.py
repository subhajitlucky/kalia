"""Independent stack replay for the pinned, officially verified set.mm prefix."""
import itertools
from dataclasses import dataclass

TOPICS = {
    1: "logic", 23571: "zf", 100350: "zfc", 105594: "tarski",
    107700: "numbers", 171723: "number-theory", 189069: "structures",
    195266: "categories", 206842: "order", 211106: "algebra",
    260308: "linear-algebra", 276138: "topology", 320282: "analysis",
    337770: "functions", 378874: "geometry", 392156: "graph-theory",
}
END = 417703


def check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class Rule:
    name: str
    kind: str
    expr: tuple
    hyps: tuple = ()
    distinct: tuple = ()


def instructions(tokens, required):
    if tokens[0] != "(":
        yield from tokens
        return
    close = tokens.index(")")
    table = [h.name for h in required] + tokens[1:close]
    acc = 0
    for c in "".join(tokens[close+1:]):
        if "U" <= c <= "Y":
            acc = 5*acc + ord(c)-84
        elif "A" <= c <= "T":
            i = 20*acc + ord(c)-65
            yield table[i] if i < len(table) else i-len(table)
            acc = 0
        else:
            check(c=="Z" and not acc,"invalid compressed instruction")
            yield None
    check(not acc,"incomplete compressed number")


def substitute(expr, values):
    return tuple(itertools.chain.from_iterable(values.get(s,(s,)) for s in expr))


def apply(rule, args, variables, distinct):
    values = {}
    parents = []
    for hyp,(expr,ref) in zip(rule.hyps,args,strict=True):
        if hyp.kind=="$f":
            check(expr[0]==hyp.expr[0], "type mismatch "+rule.name)
            values[hyp.expr[1]] = expr[1:]
        else:
            check(expr==substitute(hyp.expr,values), "premise mismatch "+rule.name)
            parents.append(ref)
    for x,y in rule.distinct:
        for a in variables.intersection(values[x]):
            for b in variables.intersection(values[y]):
                check(a!=b and (a,b) in distinct,"distinct variable violation "+rule.name)
    return substitute(rule.expr, values), tuple(parents)


def replay(rule, proof, rules, active, variables, distinct):
    stack, saved, steps = [], [], []
    used = set()
    for cmd in instructions(proof,rule.hyps):
        if cmd is None:
            check(stack,"empty save")
            saved.append(stack[-1])
        elif isinstance(cmd,int):
            check(0<=cmd<len(saved),"invalid backreference")
            stack.append(saved[cmd])
        elif cmd in active:
            h = active[cmd]
            used.add(cmd)
            stack.append((h.expr,cmd))
        else:
            check(cmd in rules,"out of scope or forward reference "+cmd)
            r = rules[cmd]
            n = len(r.hyps)
            check(len(stack)>=n,"stack underflow "+cmd)
            args = stack[-n:] if n else ()
            if n:
                del stack[-n:]
            expr, parents = apply(r,args,variables,distinct)
            ref = None
            if expr[0]=="|-":
                check(None not in parents,"missing premise")
                ref = len(steps)+1
                steps.append((cmd,parents,expr))
            stack.append((expr,ref))
    check(len(stack)==1 and stack[0][0]==rule.expr,"wrong conclusion "+rule.name)
    return steps, used


def parse(stream):
    """The official checker enforces declaration syntax. Replay enforces proof semantics."""
    rules, active, variables, distinct = {}, {}, set(), set()
    scopes = []
    comment = False

    def tokens():
        nonlocal comment
        for number,line in enumerate(stream,1):
            if number==END:
                break
            for token in line.split():
                if comment:
                    if token=="$)":
                        comment=False
                elif token=="$(":
                    comment=True
                else:
                    yield number,token

    it = tokens()
    def read(end):
        result = []
        for _,s in it:
            if s==end:
                return result
            result.append(s)
        raise ValueError("truncated declaration")

    for line,label in it:
        if label=="$"+"{":
            scopes.append((active.copy(), variables.copy(), distinct.copy()))
        elif label=="$}":
            active, variables, distinct = scopes.pop()
        elif label=="$c":
            read("$.")
        elif label=="$v":
            variables.update(read("$."))
        elif label=="$d":
            distinct.update(itertools.permutations(read("$."),2))
        else:
            _,kind = next(it)
            check(kind in {"$e","$f","$a","$p"},"unexpected "+kind)
            expr = tuple(read("$=" if kind=="$p" else "$."))
            if kind in {"$f","$e"}:
                active[label]=Rule(label,kind,expr)
                continue
            needed = variables.intersection(expr)
            for h in active.values():
                if h.kind=="$e":
                    needed.update(variables.intersection(h.expr))
            hyps = tuple(h for h in active.values() if h.kind=="$e" or h.expr[1] in needed)
            dv = tuple(sorted((a,b) for a,b in distinct if a<b and a in needed and b in needed))
            rule = Rule(label,kind,expr,hyps,dv)
            if kind=="$p":
                steps, used = replay(rule,read("$."),rules,active,variables,distinct)
                extra = [h.expr for name,h in active.items()
                         if name in used and h.kind=="$f" and h.expr[1] not in needed]
                allvars = needed.union(e[1] for e in extra)
                aux = sorted((a,b) for a,b in distinct if a<b and a in allvars and b in allvars
                             and (a not in needed or b not in needed))
                topic = TOPICS[max(k for k in TOPICS if k<=line)]
                yield topic, line, rule, steps, extra, aux
            rules[label]=rule
    check(not scopes and not comment,"unclosed block at cutoff")
