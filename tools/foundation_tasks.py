"""Independent short-answer development probes and deterministic grading."""
import random
import string

FACTS = [
    ("What is the capital of Canada?", "Ottawa"),
    ("What is the capital of Australia?", "Canberra"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the capital of Spain?", "Madrid"),
    ("What is the capital of Portugal?", "Lisbon"),
    ("Which planet has the Great Red Spot?", "Jupiter"),
    ("Which gas makes up most of Earth's atmosphere?", "nitrogen"),
    ("What is the chemical symbol for iron?", "Fe"),
    ("What is the chemical symbol for silver?", "Ag"),
    ("What is the chemical symbol for sodium?", "Na"),
    ("What is the SI unit of electric current?", "ampere|amp"),
    ("What is the SI unit of force?", "newton"),
    ("What is the SI unit of frequency?", "hertz"),
    ("Which organ pumps blood around the human body?", "heart|the heart"),
    ("Which organelle is the primary site of photosynthesis in plants?", "chloroplast|chloroplasts"),
    ("Which process converts a liquid into a solid by cooling?", "freezing|solidification"),
    ("What is the name of Earth's natural satellite?", "moon|the moon"),
    ("Who wrote Pride and Prejudice?", "Jane Austen|Austen"),
    ("Who wrote The Hobbit?", "J. R. R. Tolkien|J.R.R. Tolkien|Tolkien"),
    ("Which ocean lies between Africa and Australia?", "Indian Ocean|the Indian Ocean"),
    ("On which continent is Argentina?", "South America"),
    ("What is the official language of Austria?", "German"),
    ("What is the currency of India?", "rupee|Indian rupee|the Indian rupee"),
    ("Which month immediately precedes September?", "August"),
    ("How many sides does a hexagon have?", "6|six"),
    ("How many degrees are in a right angle?", "90|ninety|90 degrees"),
    ("How many minutes are in two hours?", "120"),
    ("How many bits are in a byte?", "8|eight"),
    ("Which data structure follows first in, first out?", "queue|a queue"),
    ("What is the decimal value of binary 1010?", "10|ten"),
    ("What is the smallest prime number?", "2|two"),
    ("What is the square root of 144?", "12|twelve"),
]


def probes():
    rng = random.Random(2512)
    result = []

    def add(task, prompt, gold):
        result.append(dict(task=task, prompt=prompt, gold=str(gold)))

    for q,a in FACTS:
        add("facts", f"Q: {q}\nA:", a)
    for i in range(32):
        x,y = rng.randrange(32,95),rng.randrange(3,19)
        op,ans = ("+",x+y) if i%2 else ("-",x-y)
        add("arithmetic", f"{x} {op} {y} =", ans)
        a,b = rng.sample("Jaya Milo Avni Ezra Lena Arlo Rita Ivan Joan Luca".split(),2)
        larger = i%4 in (0,3)
        subj,obj = (b,a) if i%2 else (a,b)
        diff = "more" if larger else "fewer"
        add("comparison", f"Q: {a} owns {x} stamps. {subj} owns {y} {diff} stamps than {obj}. How many stamps does {b} own?\nA:",
            x+y if larger==bool(i%2) else x-y)
        u,v = rng.sample("red blue brown green white pink yellow orange gray".split(),2)
        first,second = (a,b) if i%2 else (b,a)
        add("reading", f"Q: {first} picked the {u} box and {second} picked the {v} box. What color was {a}'s box?\nA:", u if first==a else v)
        word = "".join(rng.choices(string.ascii_lowercase,k=5))
        add("instruction", f"User: Write only the last two letters of {word}.\nAssistant:",word[-2:])
    assert len(set(r["prompt"] for r in result))==len(result)==160
    return result


def correct(text, gold):
    answer = text.strip().split("\n")[0].strip().rstrip(".!?").strip().casefold()
    return bool(answer) and answer in gold.casefold().split("|")
