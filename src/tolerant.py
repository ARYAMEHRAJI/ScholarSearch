"""Wildcard و اصلاح غلط املایی با الگوریتم‌های پایه."""
from collections import defaultdict
from src.scholarsearch import tokenize

def build_permuterm(vocabulary):
    """ساخت چرخش‌های واژه با علامت پایان $."""
    rotations = []
    for word in vocabulary:
        marked = word + "$"
        for position in range(len(marked)):
            rotations.append((marked[position:] + marked[:position], word))
    rotations.sort()
    return rotations

def build_kgram(vocabulary, k=3):
    """ساخت فهرست واژه‌های دارای هر سه‌حرف."""
    index = defaultdict(set)
    for word in vocabulary:
        marked = "$" + word + "$"
        for position in range(len(marked) - k + 1):
            index[marked[position:position + k]].add(word)
    return dict(index)

def wildcard_brute_force(vocabulary, pattern):
    """روش مرجع ساده برای کنترل خروجی wildcard."""
    import re
    expression = "^" + re.escape(pattern).replace(r"\*", ".*") + "$"
    return sorted(word for word in vocabulary if re.match(expression, word))

def expand_permuterm(vocabulary, pattern):
    """جست‌وجوی wildcard با چرخش‌های Permuterm و تطبیق دقیق نهایی."""
    if pattern.count("*") != 1:
        return wildcard_brute_force(vocabulary, pattern)
    rotations = build_permuterm(vocabulary)
    marked = pattern.replace("*", "$")
    pivot = marked.index("$")
    prefix = marked[pivot:] + marked[:pivot]
    candidates = set()
    for rotation, word in rotations:
        if rotation.startswith(prefix):
            candidates.add(word)
    return wildcard_brute_force(candidates, pattern)

def expand_kgram(vocabulary, pattern, index=None, k=3):
    """با k-gram کاندیداها را کم می‌کند و در پایان الگو را دقیق کنترل می‌کند."""
    if index is None:
        index = build_kgram(vocabulary, k)
    pieces = pattern.split("*")
    grams = set()
    for number, piece in enumerate(pieces):
        if len(piece) < k:
            continue
        if number == 0:
            marked = "$" + piece
        elif number == len(pieces) - 1:
            marked = piece + "$"
        else:
            marked = piece
        for position in range(max(0, len(marked) - k + 1)):
            grams.add(marked[position:position + k])
    if not grams:
        candidates = set(vocabulary)
    else:
        lists = [index.get(gram, set()) for gram in grams]
        candidates = set.intersection(*map(set, lists)) if lists else set(vocabulary)
    return sorted(wildcard_brute_force(candidates, pattern))

def damerau_levenshtein(first, second):
    """فاصله ویرایشی با پشتیبانی از جابه‌جایی دو حرف کنار هم."""
    rows, cols = len(first) + 1, len(second) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if first[i - 1] == second[j - 1] else 1
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and first[i - 1] == second[j - 2] and first[i - 2] == second[j - 1]:
                table[i][j] = min(table[i][j], table[i - 2][j - 2] + 1)
    return table[-1][-1]

def make_ngrams(word, k=3):
    """سه‌حرفی‌ها با علامت ابتدا و انتهای واژه."""
    word = "$" + word + "$"
    return set(word[i:i + k] for i in range(len(word) - k + 1))

def jaccard(first, second):
    """شباهت جاکارد بین مجموعه سه‌حرفی‌ها."""
    a, b = make_ngrams(first), make_ngrams(second)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)

def correct_word(vocabulary, word, threshold=0.2):
    """پیشنهاد نزدیک‌ترین واژه با Jaccard و فاصله Damerau."""
    if word in vocabulary:
        return word
    candidates = []
    for candidate in vocabulary:
        if jaccard(word, candidate) >= threshold and damerau_levenshtein(word, candidate) <= 2:
            candidates.append(candidate)
    if not candidates:
        return word
    candidates.sort(key=lambda item: (damerau_levenshtein(word, item), -jaccard(word, item), item))
    return candidates[0]

def correct_query(vocabulary, query, threshold=0.2):
    """اصلاح جداگانه واژه‌های پرس‌وجو."""
    fixed = []
    for word in tokenize(query):
        fixed.append(correct_word(vocabulary, word, threshold))
    return " ".join(fixed)
