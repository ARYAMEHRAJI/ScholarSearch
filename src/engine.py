"""# موتور کامل جست‌وجوی ScholarSearch
# کدها عمداً با تابع‌ها و ساختارهای ساده نوشته شده‌اند.
# الگوریتم‌های جایگذاری و جست‌وجوی مکانی مطابق مباحث کتاب IIR هستند."""

import csv
import json
import math
import os
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher


# هشتگ: #پیش_پردازش_متن
def normalize(text):
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    text = text.replace("’", "'").replace("–", "-").replace("—", "-")
    return text


def tokenize(text):
    text = normalize(text)
    text = text.replace("-", " ")
    return re.findall(r"[a-z0-9]+", text)


def preprocess(text):
    return [(word, position) for position, word in enumerate(tokenize(text))]


# هشتگ: #پاکسازی_داده
def load_collection(csv_path):
    documents = []
    first_by_id = {}
    audit = {
        "rows": 0, "malformed_extra_columns": 0, "empty_abstracts": 0,
        "missing_ids": 0, "missing_titles": 0, "duplicate_same_paper": 0,
        "duplicate_id_different_title": 0, "extra_values": []
    }
    with open(csv_path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            audit["rows"] += 1
            paper_id = (row.get("paperId") or "").strip()
            title = (row.get("title") or "").strip()
            abstract = (row.get("abstract") or "").strip()
            extras = [value for key, value in row.items()
                      if key not in ("paperId", "title", "abstract") and value and value.strip()]
            if extras:
                audit["malformed_extra_columns"] += 1
                if len(audit["extra_values"]) < 30:
                    audit["extra_values"].append({"paperId": paper_id, "values": extras})
            if not paper_id:
                audit["missing_ids"] += 1
                continue
            if not title:
                audit["missing_titles"] += 1
                continue
            if not abstract:
                audit["empty_abstracts"] += 1

            if paper_id in first_by_id:
                old = first_by_id[paper_id]
                if normalize(old["title"]) == normalize(title):
                    audit["duplicate_same_paper"] += 1
                    if len(abstract) > len(old["abstract"]):
                        old["abstract"] = abstract
                    continue
                audit["duplicate_id_different_title"] += 1

            document = {
                "docID": len(documents), "paperId": paper_id,
                "title": title, "abstract": abstract
            }
            documents.append(document)
            if paper_id not in first_by_id:
                first_by_id[paper_id] = document

    audit["kept_documents"] = len(documents)
    audit["unique_paper_ids"] = len(set(d["paperId"] for d in documents))
    return documents, audit


# هشتگ: #سیاست_حذف_واژه‌های_پرتکرار
def count_words(documents):
    counts = Counter()
    for document in documents:
        counts.update(tokenize(document["title"]))
        counts.update(tokenize(document["abstract"]))
    return counts


def make_stopword_sets(documents, english_stopwords=None):
    counts = count_words(documents)
    first_30 = set(word for word, count in counts.most_common(30))
    over_1000 = set(word for word, count in counts.items() if count > 1000)
    return {
        "S0": set(), "S1": first_30, "S2": over_1000,
        "S3": set(english_stopwords or [])
    }, counts


def apply_stopwords(tokens, stopwords):
    return [(word, position) for word, position in tokens if word not in stopwords]


# هشتگ: #ساخت_ایندکس_مکانی
def build_memory_index(documents, stopwords=None):
    stopwords = stopwords or set()
    index = {
        "title": defaultdict(lambda: defaultdict(list)),
        "abstract": defaultdict(lambda: defaultdict(list)),
        "paper_ids": {}, "surface": set(), "stopwords": set(stopwords)
    }
    for document in documents:
        doc_id = document["docID"]
        index["paper_ids"][doc_id] = document["paperId"]
        for field in ("title", "abstract"):
            tokens = preprocess(document[field])
            index["surface"].update(word for word, position in tokens)
            for word, position in apply_stopwords(tokens, stopwords):
                index[field][word][doc_id].append(position)
    return index


# هشتگ: #اشتراک_مکانی
def positional_intersection(first, second, distance=1, exact=False):
    matches = []
    for left in first:
        for right in second:
            gap = right - left
            if (gap == distance) if exact else (0 < abs(gap) <= distance):
                matches.append((left, right))
    return matches


# هشتگ: #جست‌وجوی_عبارت
def phrase_matches(index, words, doc_id, field):
    if not words:
        return False
    first_positions = index[field].get(words[0], {}).get(doc_id, [])
    for start in first_positions:
        good = True
        for offset, word in enumerate(words[1:], 1):
            if word in index.get("stopwords", set()):
                continue
            positions = index[field].get(word, {}).get(doc_id, [])
            if start + offset not in positions:
                good = False
                break
        if good:
            return True
    return False


# هشتگ: #تجزیه_پرس‌وجو
TOKEN_PATTERN = re.compile(r'"[^"]*"|title:|abstract:|/\d+|\(|\)|\bAND\b|\bOR\b|\bNOT\b|[A-Za-z0-9*]+', re.I)


def query_tokens(query):
    return TOKEN_PATTERN.findall(query)


class QueryParser:
    def __init__(self, query):
        self.tokens = query_tokens(query)
        self.position = 0

    def peek(self):
        if self.position >= len(self.tokens):
            return ""
        return self.tokens[self.position]

    def take(self):
        token = self.peek()
        self.position += 1
        return token

    def parse(self):
        if not self.tokens:
            return ("EMPTY",)
        result = self.parse_or()
        if self.peek():
            raise ValueError("بخش اضافی در پرس‌وجو: " + self.peek())
        return result

    def parse_or(self):
        node = self.parse_and()
        while self.peek().upper() == "OR":
            self.take()
            node = ("OR", node, self.parse_and())
        return node

    def parse_and(self):
        node = self.parse_near()
        while self.peek() and self.peek().upper() not in ("OR", ")"):
            if self.peek().upper() == "AND":
                self.take()
            node = ("AND", node, self.parse_near())
        return node

    def parse_near(self):
        node = self.parse_not()
        while re.fullmatch(r"/\d+", self.peek() or ""):
            distance = int(self.take()[1:])
            right = self.parse_not()
            node = ("NEAR", node, right, distance)
        return node

    def parse_not(self):
        if self.peek().upper() == "NOT":
            self.take()
            return ("NOT", self.parse_not())
        return self.parse_primary()

    def parse_primary(self):
        token = self.peek()
        if not token:
            raise ValueError("پرس‌وجوی ناقص")
        if token == "(":
            self.take()
            node = self.parse_or()
            if self.take() != ")":
                raise ValueError("پرانتز بسته وجود ندارد")
            return node
        if token.lower() in ("title:", "abstract:"):
            field = self.take()[:-1].lower()
            if self.peek() == "(":
                return ("FIELD_GROUP", field, self.parse_primary())
            child = self.parse_primary()
            return ("FIELD", field, child)
        self.take()
        if token.startswith('"') and token.endswith('"'):
            return ("PHRASE", tokenize(token[1:-1]))
        if "*" in token:
            return ("WILDCARD", normalize(token))
        return ("TERM", tokenize(token))


# هشتگ: #ارزیابی_عبارات_منطقی
def evaluate_ast(node, index, all_docs, field_override=None, wildcard_expander=None):
    kind = node[0]
    if kind == "EMPTY":
        return set()
    if kind == "FIELD_GROUP":
        return evaluate_ast(node[2], index, all_docs, node[1], wildcard_expander)
    if kind == "FIELD":
        return evaluate_ast(node[2], index, all_docs, node[1], wildcard_expander)
    if kind == "TERM":
        words = node[1]
        if not words:
            return set()
        result = set()
        fields = [field_override] if field_override else ["title", "abstract"]
        for word in words:
            found = set()
            for field in fields:
                found.update(index[field].get(word, {}).keys())
            result = found if not result else result.intersection(found)
        return result
    if kind == "PHRASE":
        words = node[1]
        fields = [field_override] if field_override else ["title", "abstract"]
        result = set()
        for field in fields:
            candidates = set(index[field].get(words[0], {}).keys()) if words else set()
            for doc_id in candidates:
                if phrase_matches(index, words, doc_id, field):
                    result.add(doc_id)
        return result
    if kind == "WILDCARD":
        if wildcard_expander is None:
            raise ValueError("برای wildcard باید گسترش‌دهنده معرفی شود")
        words = wildcard_expander(node[1])
        result = set()
        fields = [field_override] if field_override else ["title", "abstract"]
        for word in words:
            for field in fields:
                result.update(index[field].get(word, {}).keys())
        return result
    if kind == "NOT":
        return all_docs - evaluate_ast(node[1], index, all_docs, field_override, wildcard_expander)
    if kind == "AND":
        left = evaluate_ast(node[1], index, all_docs, field_override, wildcard_expander)
        right = evaluate_ast(node[2], index, all_docs, field_override, wildcard_expander)
        return left.intersection(right)
    if kind == "OR":
        left = evaluate_ast(node[1], index, all_docs, field_override, wildcard_expander)
        right = evaluate_ast(node[2], index, all_docs, field_override, wildcard_expander)
        return left.union(right)
    if kind == "NEAR":
        left = evaluate_ast(node[1], index, all_docs, field_override, wildcard_expander)
        right = evaluate_ast(node[2], index, all_docs, field_override, wildcard_expander)
        result = set()
        fields = [field_override] if field_override else ["title", "abstract"]
        for doc_id in left.intersection(right):
            for field in fields:
                left_words = node_terms(node[1])
                right_words = node_terms(node[2])
                if not left_words or not right_words:
                    continue
                lp = index[field].get(left_words[0], {}).get(doc_id, [])
                rp = index[field].get(right_words[0], {}).get(doc_id, [])
                if positional_intersection(lp, rp, node[3]):
                    result.add(doc_id)
        return result
    raise ValueError("نوع عبارت ناشناخته است: " + kind)


def node_terms(node):
    if node[0] == "TERM":
        return node[1]
    if node[0] == "PHRASE":
        return node[1]
    return []


def boolean_search(index, query):
    parser = QueryParser(query)
    ast = parser.parse()
    all_docs = set(index["paper_ids"])
    result = evaluate_ast(ast, index, all_docs)
    return [index["paper_ids"][doc_id] for doc_id in sorted(result)]


# هشتگ: #جست‌وجوی_کلمه_کلیدی
def search_and(index, query, field="both"):
    words = tokenize(query)
    if not words:
        return []
    fields = ["title", "abstract"] if field == "both" else [field]
    answer = None
    for word in words:
        found = set()
        for name in fields:
            found.update(index[name].get(word, {}).keys())
        answer = found if answer is None else answer.intersection(found)
    return [index["paper_ids"][doc_id] for doc_id in sorted(answer)]


# هشتگ: #شاخص_پرموتِرم
def build_permuterm(vocabulary):
    rotations = []
    for word in vocabulary:
        marked = word + "$"
        for position in range(len(marked)):
            rotations.append((marked[position:] + marked[:position], word))
    rotations.sort()
    return rotations


def wildcard_brute_force(vocabulary, pattern):
    expression = "^" + re.escape(pattern).replace(r"\\*", ".*") + "$"
    return sorted(word for word in vocabulary if re.match(expression, word))


def expand_permuterm(vocabulary, pattern, rotations=None):
    if rotations is None:
        rotations = build_permuterm(vocabulary)
    if "*" not in pattern:
        return [pattern] if pattern in vocabulary else []
    prefix, suffix = pattern.split("*", 1)
    search_prefix = suffix + "$" + prefix
    keys = [item[0] for item in rotations]
    import bisect
    start = bisect.bisect_left(keys, search_prefix)
    candidates = set()
    for key, word in rotations[start:]:
        if not key.startswith(search_prefix):
            break
        candidates.add(word)
    return sorted(word for word in candidates if re.fullmatch(re.escape(pattern).replace(r"\\*", ".*"), word))


# هشتگ: #شاخص_سه_گرمی
def make_grams(word, k=3):
    marked = "$" + word + "$"
    return set(marked[i:i + k] for i in range(max(0, len(marked) - k + 1)))


def build_kgram(vocabulary, k=3):
    index = defaultdict(set)
    for word in vocabulary:
        for gram in make_grams(word, k):
            index[gram].add(word)
    return dict(index)


def expand_kgram(vocabulary, pattern, index=None, k=3):
    if index is None:
        index = build_kgram(vocabulary, k)
    pieces = [piece for piece in pattern.split("*") if piece]
    grams = set()
    for piece in pieces:
        grams.update(make_grams(piece, k))
    if not grams:
        candidates = set(vocabulary)
    else:
        lists = [index.get(gram, set()) for gram in grams]
        candidates = set.intersection(*map(set, lists)) if lists else set(vocabulary)
    return wildcard_brute_force(candidates, pattern)


# هشتگ: #فاصله_ویرایشی
def damerau_levenshtein(first, second):
    rows, cols = len(first) + 1, len(second) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if first[i - 1] == second[j - 1] else 1
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + cost
            )
            if i > 1 and j > 1 and first[i - 1] == second[j - 2] and first[i - 2] == second[j - 1]:
                table[i][j] = min(table[i][j], table[i - 2][j - 2] + 1)
    return table[-1][-1]


def levenshtein(first, second):
    previous = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        current = [i]
        for j, b in enumerate(second, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


# هشتگ: #مدل_کانال_نویز
def generate_training_pairs(vocabulary, number=500, seed=42):
    random.seed(seed)
    pairs = []
    words = [word for word in vocabulary if len(word) >= 4]
    while len(pairs) < number and words:
        word = random.choice(words)
        position = random.randrange(len(word))
        operation = random.choice(["delete", "insert", "substitute", "transpose"])
        if operation == "delete":
            typo = word[:position] + word[position + 1:]
        elif operation == "insert":
            typo = word[:position] + random.choice("abcdefghijklmnopqrstuvwxyz") + word[position:]
        elif operation == "substitute":
            typo = word[:position] + random.choice("abcdefghijklmnopqrstuvwxyz") + word[position + 1:]
        else:
            if position == len(word) - 1:
                position -= 1
            typo = word[:position] + word[position + 1] + word[position] + word[position + 2:]
        if typo and typo != word:
            pairs.append((typo, word, operation))
    return pairs


def train_confusion_matrices(pairs):
    counts = {name: Counter() for name in ("delete", "insert", "substitute", "transpose")}
    totals = Counter()
    for typo, word, operation in pairs:
        counts[operation][(word, typo)] += 1
        totals[operation] += 1
    return counts, totals


def correct_word(vocabulary, frequencies, word, tau=0.2, prior_weight=1.0):
    if word in vocabulary:
        return word
    grams = make_grams(word)
    candidates = []
    for candidate in vocabulary:
        other = make_grams(candidate)
        score = len(grams & other) / len(grams | other) if grams | other else 0
        distance = damerau_levenshtein(word, candidate)
        if score >= tau and distance <= 2:
            prior = (frequencies.get(candidate, 0) + 1)
            channel = math.exp(-distance)
            total = prior_weight * math.log(prior) + math.log(channel)
            candidates.append((total, distance, candidate))
    if not candidates:
        return word
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    return candidates[0][2]


def correct_query(vocabulary, query, frequencies=None, tau=0.2, prior_weight=1.0):
    frequencies = frequencies or Counter()
    fixed = []
    for word in tokenize(query):
        fixed.append(correct_word(vocabulary, frequencies, word, tau, prior_weight))
    return " ".join(fixed)


# هشتگ: #ارزیابی_نتایج
def evaluate_set(results, relevant):
    results = set(results)
    relevant = set(relevant)
    correct = len(results.intersection(relevant))
    precision = correct / len(results) if results else 0.0
    recall = correct / len(relevant) if relevant else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "F1": f1}


# هشتگ: #قانون_زیف_و_هیپس
def heaps_points(documents):
    seen = set()
    points = []
    total = 0
    for document in documents:
        for word in tokenize(document["title"] + " " + document["abstract"]):
            total += 1
            seen.add(word)
            if total % 10000 == 0:
                points.append((total, len(seen)))
    if total:
        points.append((total, len(seen)))
    return points


def fit_heaps(points):
    valid = [(math.log(tokens), math.log(vocab)) for tokens, vocab in points if tokens > 0 and vocab > 0]
    count = len(valid)
    mean_x = sum(x for x, y in valid) / count
    mean_y = sum(y for x, y in valid) / count
    slope = sum((x - mean_x) * (y - mean_y) for x, y in valid) / sum((x - mean_x) ** 2 for x, y in valid)
    intercept = mean_y - slope * mean_x
    return math.exp(intercept), slope


# هشتگ: #ذخیره_نتایج
def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
