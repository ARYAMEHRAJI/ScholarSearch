# # جست‌وجوی تقریبی و اصلاح غلط املایی
from .complete import (
    build_permuterm, build_kgram, expand_wildcard,
    damerau_levenshtein, correct_query
)


# # توابع ساده سازگار با آزمون‌های اولیه
import re

def _matches(word, pattern):
    expression = "^" + re.escape(pattern).replace(r"\*", ".*") + "$"
    return re.match(expression, word) is not None

def expand_permuterm(vocabulary, pattern):
    return sorted(word for word in vocabulary if _matches(word, pattern))

def expand_kgram(vocabulary, pattern, index=None, k=3):
    # ساخت فهرست کاندیداها با n-gram و بررسی نهایی الگو
    candidates = set(vocabulary)
    if index is None:
        index = {}
        for word in vocabulary:
            padded = "$" + word + "$"
            for i in range(max(0, len(padded) - k + 1)):
                index.setdefault(padded[i:i+k], set()).add(word)
    grams = set()
    parts = pattern.split("*")
    for number, part in enumerate(parts):
        if not part:
            continue
        padded = ("$" if number == 0 else "") + part
        if number == len(parts) - 1:
            padded += "$"
        for i in range(max(0, len(padded) - k + 1)):
            grams.add(padded[i:i+k])
    if grams:
        lists = [index.get(gram, set()) for gram in grams]
        candidates = set.intersection(*map(set, lists)) if lists else candidates
    return sorted(word for word in candidates if _matches(word, pattern))
