"""Input validation and reproducible, shared perturbation plans."""
from __future__ import annotations
import csv
import json
import math
import random
from pathlib import Path
from dataclasses import dataclass, asdict
from itertools import combinations, permutations


def read_records(source):
    if isinstance(source, (str, Path)):
        p = Path(source)
        with p.open(encoding="utf-8-sig", newline="") as f:
            if p.suffix.lower() == ".csv":
                return list(csv.DictReader(f))
            if p.suffix.lower() == ".jsonl":
                return [json.loads(line) for line in f if line.strip()]
            return json.load(f)
    return list(source)


def code(value):
    """Normalize integer-valued numeric codes without changing string codes."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value.is_integer():
            return str(int(value))
    if not isinstance(value, (str, int, float)):
        return None
    return str(value).strip() or None


def load_personas(source, id_column="persona_id", attributes=None):
    rows = read_records(source)
    if not rows:
        raise ValueError("No personas supplied")
    attrs = tuple(attributes if attributes is not None else (k for k in rows[0] if k != id_column))
    if not attrs or len(set(attrs)) != len(attrs) or id_column in attrs or any(not isinstance(k,str) or not k.strip() for k in attrs):
        raise ValueError("Supply unique, nonempty attribute names, excluding the ID column")
    out = {}
    for row in rows:
        pid = code(row.get(id_column))
        if pid is None or pid in out:
            raise ValueError(f"Missing or duplicate persona ID: {pid}")
        values = {}
        for a in attrs:
            v = row.get(a)
            if v is None or isinstance(v, (dict,list)) or (isinstance(v,float) and not math.isfinite(v)) or not str(v).strip():
                raise ValueError(f"Missing/non-scalar attribute {a!r} for persona {pid!r}; resolve missingness explicitly")
            values[a] = str(v)
        out[pid] = values
    return out, attrs


@dataclass(frozen=True)
class Question:
    question_id: str
    text: str
    options: dict[str, str]
    ordinal: bool = False


def load_questions(source):
    out = {}
    for row in read_records(source):
        qid = code(row.get("question_id"))
        text = row.get("question", row.get("question_text"))
        options = row.get("options", row.get("response_options"))
        if isinstance(options, str):
            options = json.loads(options)
        if not qid or qid in out or not isinstance(text,str) or not text.strip() or not isinstance(options,dict) or len(options)<2:
            raise ValueError(f"Invalid or duplicate question: {qid}")
        normalized = {code(k): str(v) for k,v in options.items()}
        if None in normalized or len(normalized)!=len(options) or any(not v.strip() for v in normalized.values()):
            raise ValueError(f"Invalid options for {qid}")
        ordinal = row.get("ordinal", False)
        if isinstance(ordinal,str):
            if ordinal.lower() not in ("true","false","1","0"):
                raise ValueError(f"Invalid ordinal flag for {qid}")
            ordinal = ordinal.lower() in ("true","1")
        if not isinstance(ordinal,bool):
            raise ValueError(f"Ordinal flag must be boolean for {qid}")
        out[qid] = Question(qid,text,normalized,ordinal)
    if not out:
        raise ValueError("No questions supplied")
    return out


@dataclass(frozen=True)
class Condition:
    condition: str
    family: str
    attributes: tuple[str,...] = ()
    removed: tuple[str,...] = ()
    n_removed: int = 0
    attribute: str = ""

    def to_dict(self):
        return asdict(self)


def generate_conditions(attributes, *, seed=42, reversal=True, shuffles=10,
                        leave_one_out=True, removal_levels=None, removal_repetitions=10,
                        repeats=0, no_persona=False, subsets=None):
    """Sample without replacement; canonical/reversal excluded from random shuffles.

    The same plan is applied to every persona. If the requested number exceeds
    the number of distinct possibilities, enumerate all possibilities instead.
    """
    attrs = tuple(attributes); n=len(attrs)
    if not n or len(set(attrs))!=n:
        raise ValueError("Attributes must be nonempty and unique")
    for k in (shuffles,removal_repetitions,repeats):
        if type(k) is not int or k<0:
            raise ValueError("Counts must be nonnegative integers")
    rng=random.Random(seed)
    out=[Condition("full","full",attrs)]
    rev=attrs[::-1]
    if reversal and n>1:
        out.append(Condition("reversed","reversal",rev))
    excluded={attrs,rev} if reversal else {attrs}
    count=min(shuffles,math.factorial(n)-len(excluded))
    if count:
        if math.factorial(n)<=100000:
            orders=rng.sample([p for p in permutations(attrs) if p not in excluded],count)
        else:
            orders=[]; seen=set(excluded)
            while len(orders)<count:
                p=tuple(rng.sample(attrs,n))
                if p not in seen:
                    orders.append(p); seen.add(p)
        out.extend(Condition(f"shuffle_{i}","shuffle",p) for i,p in enumerate(orders))
    if leave_one_out:
        for i,a in enumerate(attrs):
            out.append(Condition(f"remove_{i}","leave_one_out",tuple(x for x in attrs if x!=a),(a,),1,a))
    levels=tuple(dict.fromkeys(removal_levels if removal_levels is not None else [d for d in (1,3,5,8) if d<n]))
    for d in levels:
        if type(d) is not int or not 1<=d<=n:
            raise ValueError(f"Invalid removal level {d}; use 1..{n}")
        k=min(removal_repetitions,math.comb(n,d))
        if math.comb(n,d)<=100000:
            draws=rng.sample(list(combinations(range(n),d)),k)
        else:
            draws=[]; seen=set()
            while len(draws)<k:
                p=tuple(sorted(rng.sample(range(n),d)))
                if p not in seen:
                    draws.append(p); seen.add(p)
        for i,draw in enumerate(draws):
            removed=tuple(attrs[j] for j in draw)
            out.append(Condition(f"random_remove_{d}_{i}","removal",tuple(a for a in attrs if a not in removed),removed,d))
    if no_persona:
        out.append(Condition("no_persona","baseline",(),attrs,n))
    for name, fields in (subsets or {}).items():
        fields=tuple(fields)
        if len(set(fields))!=len(fields) or not set(fields)<=set(attrs):
            raise ValueError(f"Invalid subset {name}")
        removed=tuple(a for a in attrs if a not in fields)
        out.append(Condition(str(name),"baseline",tuple(a for a in attrs if a in fields),removed,len(removed)))
    out.extend(Condition(f"repeat_{i}","repeat",attrs) for i in range(repeats))
    if len({c.condition for c in out})!=len(out):
        raise ValueError("Duplicate condition names")
    return out
