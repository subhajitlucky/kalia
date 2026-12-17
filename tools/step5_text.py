"""Allowlisted OpenStax CNXML conversion. Unsupported structures break a passage."""
import re
import xml.etree.ElementTree as ET


class Reject(ValueError):
    pass


def tag(node):
    return node.tag.rsplit("}", 1)[-1]


def xml(data):
    if b"<!ENTITY" in data or b"<!DOCTYPE" in data:
        raise Reject("xml_declaration")
    return ET.fromstring(data)


def math(node):
    name = tag(node)
    if name in {"mo", "mn", "mi", "mtext"} and not len(node):
        text = (node.text or "").strip().replace("\u2062", "·").replace("\u2061", "")
        if not text and name != "mo":
            raise Reject("empty_math")
        return text
    if (node.text or "").strip() or any((c.tail or "").strip() for c in node):
        raise Reject("mixed_math")
    args = [math(c) for c in node]
    if name in {"math", "mrow"} and args:
        return " ".join(args)
    if name == "mspace" and not args:
        return " "
    if not all(x.strip() for x in args):
        raise Reject("math_argument")
    if name == "msqrt" and args:
        return "√(" + " ".join(args) + ")"
    if name == "mfenced" and len(args) == 1:
        return node.get("open","(") + args[0] + node.get("close",")")
    if len(args) == 2:
        a,b = args
        if name == "mfrac":
            return f"({a})/({b})"
        if name in {"msup","msub"}:
            if len(node[0]) and len(a) > 1:
                a = f"({a})"
            return a + ("^" if name=="msup" else "_") + "{" + b + "}"
        if name == "mover" and b in {"→","¯","^","ˆ"}:
            return {"→":"vec","¯":"bar","^":"hat","ˆ":"hat"}[b] + f"({a})"
    if name == "msubsup" and len(args)==3:
        return "(%s)_{%s}^{%s}" % tuple(args)
    raise Reject("math_" + name)


def inline(node):
    name = tag(node)
    if name == "math":
        result = " ".join(math(node).split())
        if not result or len(result)>350 or re.search(r"[\ufffd\ue000-\uf8ff]",result):
            raise Reject("math_noise")
        return result
    if name not in {"para","title","term","emphasis","sub","sup","equation","span","foreign",
                    "quote","cite","example","exercise","problem","solution","section","label","newline"}:
        raise Reject("unsupported_" + name)
    result = (node.text or "") + "".join(inline(c)+(c.tail or "") for c in node)
    if name in {"sup","sub"}:
        return ("^" if name=="sup" else "_") + "{" + result + "}"
    if name in {"title","para","solution","problem","equation","label","newline"}:
        return "\n" + result + "\n"
    return result


def clean(node):
    text = "\n".join(" ".join(s.split()) for s in inline(node).splitlines() if s.strip())
    if re.search(r"(?i)_{3,}|https?:|www\.|@|�|[\ue000-\uf8ff]|copyright|all rights reserved|"
                 r"\b(?:figure|diagram|illustration|table|video|worksheet|classroom|instructor|"
                 r"pictured|pictured above|following graph|click here|shown below|appendix|"
                 r"download|previous example|previous exercise|your classmates|answer key|row for|first row|across the graph|following information|next \d+ exercises|TI-83|later in the chapter|density of matter is higher than the critical density|"
                 r"weapon\w*|gun|bullet\w*|rifle\w*|missile\w*|bomb\w*|firearm\w*|cannon\w*)\b",text):
        raise Reject("context_or_noise")
    if re.search(r"\{\s*\}|\([^()\n]{1,14}/[^()\n]{1,14}\)\^|"
                 r"\b(?:two figures|these figures|tables|diagrams|as depicted|point like [A-Z]|"
                 r"earlier chapter|previous chapter|following exercises|previous section)\b",text):
        raise Reject("ambiguous_notation_or_reference")
    if (tag(node)=="example" and not {"problem","solution"}.issubset({tag(x) for x in node.iter()})
            and not re.search(r"(?ms)^Strategy$.*^Solution$\n.{60,}",text)):
        raise Reject("incomplete_example")
    return text


def blocks(node):
    for child in node:
        if tag(child)=="section":
            yield None, "boundary"
            if not re.search("review|summary|exercise|reference|solution|homework|further|concept-questions",
                             child.get("class",""),re.I):
                yield from blocks(child)
            yield None, "boundary"
        elif tag(child) in {"para","equation","example"}:
            try:
                text = clean(child)
                yield text, tag(child)
            except Reject as exc:
                yield None, str(exc)
        else:
            yield None, "omitted_" + tag(child)


def passages(doc, enc, stats):
    content = doc.find("{*}content")
    if content is None:
        return
    buf = []
    for text,kind in [*blocks(content),(None,"boundary")]:
        stats[kind] += 1
        if buf and (not text or kind=="example" or len(enc.encode_ordinary("\n\n".join(buf+[text])))>980):
            yield "\n\n".join(buf),"prose"
            buf = []
        if text:
            if kind=="example":
                yield text,"example"
            else:
                buf.append(text)


def quality(text, ids):
    if re.search(r"[\x7f-\x9f]|â€|Ã.|(?i:\b(?:figures \d|photo that opens|in the photograph|"
                 r"heavy line|formula above|equation above|these graphs|each graph|this diagram|"
                 r"the graph shows|the following questions|diagram below|answer the questions|"
                 r"these illustrations|preceding example|in this picture|the first calculation shows)\b)",text):
        return "visual_reference_or_encoding"
    if re.search(r"(?i:as seen in part|in panel \(|as you can see,|as illustrated in|the preceding two chapters)",text) or re.match(r"^[A-Z] (?:=|≈|∝|[_{])",text):
        return "missing_context"
    if not 128 <= len(ids) <= 1023:
        return "length"
    if not re.match(r"""[A-Z“"‘(]""",text) or text[-1] not in '.?!’”")':
        return "fragment"
    words = re.findall(r"[a-z]{3,}",text.casefold())
    if len(set(words)) < 35 or sum(map(len,words)) < .42*len(text):
        return "low_prose"
    if len(re.findall(r"[.?!](?:\s|$)",text)) < 3 or re.match(
            r"(?i)(?:as shown|thus,|therefore,|similarly,|from this|in this case|this equation|"
            r"the above|these results|as we saw|in the preceding|in the previous|as a result,)",text):
        return "context"
    return None
