# -*- coding: utf-8 -*-
"""# جست‌وجوی علمی
هسته ساده پروژه ScholarSearch. الگوریتم‌ها با پایتون پایه نوشته شده‌اند.
"""
import csv
import json
import math
import os
import re
import struct
import time
import unicodedata
import heapq
from collections import Counter, defaultdict

# # پیش‌پردازش متن
def normalize(text):
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return text.replace("’", "'").replace("–", "-").replace("—", "-")

def tokenize(text):
    # خط تیره جداکننده است و بخش‌های واژه در موقعیت‌های متوالی قرار می‌گیرند.
    return re.findall(r"[a-z0-9]+", normalize(text))

def preprocess(text):
    return [(word, position) for position, word in enumerate(tokenize(text))]

# # خواندن و پاک‌سازی داده‌ها
def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)

def load_collection(csv_path, validation_path=None):
    rows = []
    malformed = []
    with open(csv_path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row_number, row in enumerate(reader, 2):
            title = (row.get("title") or "").strip()
            paper_id = (row.get("paperId") or "").strip()
            abstract = (row.get("abstract") or "").strip()
            extra = [(key, value) for key, value in row.items()
                     if key and key.lower().startswith("unnamed") and value and value.strip()]
            if extra:
                malformed.append({"row": row_number, "extra": extra})
            if paper_id and title:
                rows.append({"paperId": paper_id, "title": title, "abstract": abstract,
                             "source_row": row_number})
    relevant_ids = set()
    if validation_path and os.path.exists(validation_path):
        validation = load_json(validation_path)
        for ids in validation.values():
            relevant_ids.update(ids)

    kept = []
    by_id = {}
    duplicate_same = []
    duplicate_conflict = []
    for doc in rows:
        paper_id = doc["paperId"]
        if paper_id not in by_id:
            by_id[paper_id] = len(kept)
            kept.append(doc)
            continue
        old_index = by_id[paper_id]
        old = kept[old_index]
        if old["title"].casefold() == doc["title"].casefold():
            duplicate_same.append(paper_id)
            if len(doc["abstract"]) > len(old["abstract"]):
                old["abstract"] = doc["abstract"]
        else:
            duplicate_conflict.append(paper_id)
            # هر دو مقاله با شناسه داخلی مستقل می‌مانند؛ paperId اصلی حفظ می‌شود.
            kept.append(doc)

    # اطمینان از اینکه هر paperId موردنیاز اعتبارسنجی حداقل یک‌بار باقی مانده است.
    present = {doc["paperId"] for doc in kept}
    missing = relevant_ids - present
    if missing:
        raise ValueError("شناسه‌های اعتبارسنجی در CSV پیدا نشدند: " + ", ".join(sorted(missing)))

    for doc_id, doc in enumerate(kept):
        doc["docID"] = doc_id
    load_collection.audit = {
        "input_rows": len(rows), "kept_documents": len(kept),
        "malformed_rows_with_extra_data": malformed,
        "same_paper_duplicates": duplicate_same,
        "conflicting_duplicate_ids": duplicate_conflict,
        "missing_abstracts": sum(not d["abstract"] for d in kept),
        "validation_ids_missing": sorted(missing)
    }
    return kept

# # آمار واژگان و سیاست‌های حذف واژه
def count_words(documents):
    counts = Counter()
    for doc in documents:
        counts.update(tokenize(doc["title"]))
        counts.update(tokenize(doc["abstract"]))
    return counts

def make_stopword_sets(documents, english_stopwords=None):
    counts = count_words(documents)
    s1 = set(word for word, count in counts.most_common(30))
    s2 = {word for word, count in counts.items() if count > 1000}
    s3 = set(english_stopwords or [])
    return {"S0": set(), "S1": s1, "S2": s2, "S3": s3}, counts

# # ساخت ایندکس مکانی در حافظه
def build_memory_index(documents, stopwords=None, stemmer=None):
    stopwords = stopwords or set()
    index = {"title": defaultdict(dict), "abstract": defaultdict(dict),
             "paper_ids": {}, "surface": set(), "documents": documents}
    for doc in documents:
        doc_id = doc["docID"]
        index["paper_ids"][doc_id] = doc["paperId"]
        for field in ("title", "abstract"):
            tokens = preprocess(doc[field])
            for word, position in tokens:
                index["surface"].add(word)
                if word in stopwords:
                    continue
                term = stemmer.stem(word) if stemmer else word
                index[field].setdefault(term, {}).setdefault(doc_id, []).append(position)
    return index

def build_index(documents, out_dir=None, memory_budget=100000, stopwords=None, stemmer=None):
    # SPIMI: هر بار تعداد محدودی posting در حافظه نگه داشته می‌شود.
    out_dir = out_dir or "index"
    os.makedirs(out_dir, exist_ok=True)
    all_files = []
    stats = {}
    for field in ("title", "abstract"):
        block = defaultdict(lambda: defaultdict(list))
        block_count = 0
        block_number = 0
        files = []
        def save_block():
            nonlocal block, block_count, block_number
            if not block_count:
                return
            path = os.path.join(out_dir, field + "_" + str(block_number) + ".jsonl")
            with open(path, "w", encoding="utf-8") as output:
                for term in sorted(block):
                    posting = {str(doc): positions for doc, positions in sorted(block[term].items())}
                    output.write(json.dumps([term, posting]) + "\n")
            files.append(path)
            block = defaultdict(lambda: defaultdict(list))
            block_count = 0
            block_number += 1
        for doc in documents:
            for word, position in preprocess(doc[field]):
                if word in (stopwords or set()):
                    continue
                term = stemmer.stem(word) if stemmer else word
                block[term][doc["docID"]].append(position)
                block_count += 1
                if block_count >= memory_budget:
                    save_block()
        save_block()
        stats[field] = {"blocks": len(files), "bytes": sum(os.path.getsize(p) for p in files)}
        all_files.extend(files)

    # ادغام مرتب‌شده فایل‌ها با heapq و خواندن خط‌به‌خط
    merged = {"title": {}, "abstract": {}, "paper_ids": {}, "surface": set()}
    for doc in documents:
        merged["paper_ids"][doc["docID"]] = doc["paperId"]
        for field in ("title", "abstract"):
            merged["surface"].update(tokenize(doc[field]))
    for field in ("title", "abstract"):
        paths = [p for p in all_files if os.path.basename(p).startswith(field + "_")]
        handles = [open(path, encoding="utf-8") for path in paths]
        heap = []
        for number, handle in enumerate(handles):
            line = handle.readline()
            if line:
                term, posting = json.loads(line)
                heapq.heappush(heap, (term, number, posting))
        result = {}
        while heap:
            term, number, posting = heapq.heappop(heap)
            target = result.setdefault(term, {})
            for doc_id, positions in posting.items():
                target.setdefault(int(doc_id), []).extend(positions)
            line = handles[number].readline()
            if line:
                next_term, next_posting = json.loads(line)
                heapq.heappush(heap, (next_term, number, next_posting))
        for handle in handles:
            handle.close()
        for term in result:
            for doc_id in result[term]:
                result[term][doc_id] = sorted(set(result[term][doc_id]))
        merged[field] = result
    merged["spimi_stats"] = stats
    merged["term_frequency"] = dict(count_words(documents))
    merged["documents"] = documents
    save_index(merged, out_dir)
    return merged

# # کدگذاری اعداد
def vb_encode_number(number):
    if number < 0:
        raise ValueError("عدد منفی قابل کدگذاری نیست")
    parts = [number % 128]
    number //= 128
    while number:
        parts.insert(0, number % 128)
        number //= 128
    parts[-1] += 128
    return bytes(parts)

def vb_decode(data):
    numbers, current = [], 0
    for byte in data:
        current = current * 128 + (byte & 127)
        if byte & 128:
            numbers.append(current)
            current = 0
    if current:
        raise ValueError("داده VB ناقص است")
    return numbers

def gamma_encode_number(number):
    if number < 1:
        raise ValueError("کد گاما فقط برای عدد مثبت است")
    binary = bin(number)[2:]
    return "1" * (len(binary) - 1) + "0" + binary[1:]

def gamma_decode(bits):
    result, pos = [], 0
    while pos < len(bits):
        ones = 0
        while pos < len(bits) and bits[pos] == "1":
            ones += 1
            pos += 1
        if pos >= len(bits):
            raise ValueError("داده گاما ناقص است")
        pos += 1
        tail = bits[pos:pos + ones]
        if len(tail) != ones:
            raise ValueError("داده گاما ناقص است")
        pos += ones
        result.append(int("1" + tail, 2))
    return result

def to_gaps(numbers):
    gaps, previous = [], 0
    for number in numbers:
        gaps.append(number - previous)
        previous = number
    return gaps

# # ذخیره‌سازی باینری و بارگذاری تنبل
class LazyField:
    """دیکشنری postingها را فقط هنگام درخواست هر واژه از فایل می‌خواند."""
    def __init__(self, path, dictionary):
        self.path = path
        self.dictionary = dictionary

    def keys(self):
        return self.dictionary.keys()

    def get(self, term, default=None):
        if term not in self.dictionary:
            return default
        info = self.dictionary[term]
        with open(self.path, "rb") as file:
            file.seek(info["offset"])
            data = file.read(info["length"])
        numbers = vb_decode(data)
        if not numbers:
            return {}
        count = numbers[0]
        position = 1
        previous_doc = 0
        answer = {}
        for _ in range(count):
            doc_id = previous_doc + numbers[position]
            position += 1
            previous_doc = doc_id
            number_of_positions = numbers[position]
            position += 1
            positions = []
            previous_position = 0
            for _ in range(number_of_positions):
                previous_position += numbers[position]
                positions.append(previous_position)
                position += 1
            answer[doc_id] = positions
        return answer

    def __getitem__(self, term):
        value = self.get(term)
        if value is None:
            raise KeyError(term)
        return value

def save_index(index, directory):
    os.makedirs(directory, exist_ok=True)
    metadata = {
        "paper_ids": {str(k): v for k, v in index["paper_ids"].items()},
        "surface": sorted(index.get("surface", [])),
        "spimi_stats": index.get("spimi_stats", {}),
        "term_frequency": index.get("term_frequency", {})
    }
    dictionaries = {}
    for field in ("title", "abstract"):
        path = os.path.join(directory, field + ".postings")
        dictionary = {}
        with open(path, "wb") as file:
            for term in sorted(index[field]):
                values = []
                posting = index[field][term]
                values.append(len(posting))
                previous_doc = 0
                for doc_id in sorted(posting):
                    values.append(doc_id - previous_doc)
                    previous_doc = doc_id
                    positions = sorted(posting[doc_id])
                    values.append(len(positions))
                    previous_position = 0
                    for position in positions:
                        values.append(position - previous_position)
                        previous_position = position
                encoded = b"".join(vb_encode_number(number) for number in values)
                offset = file.tell()
                file.write(encoded)
                dictionary[term] = {"offset": offset, "length": len(encoded),
                                    "document_frequency": len(posting)}
        dictionaries[field] = dictionary
    metadata["dictionaries"] = dictionaries
    with open(os.path.join(directory, "metadata.json"), "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False)

def load_index(index_dir):
    """فقط واژه‌نامه و مسیر فایل‌ها را می‌خواند؛ postingها تنبل decode می‌شوند."""
    with open(os.path.join(index_dir, "metadata.json"), encoding="utf-8") as file:
        metadata = json.load(file)
    index = {
        "paper_ids": {int(k): v for k, v in metadata["paper_ids"].items()},
        "surface": set(metadata["surface"]),
        "spimi_stats": metadata.get("spimi_stats", {}),
        "term_frequency": metadata.get("term_frequency", {})
    }
    for field in ("title", "abstract"):
        path = os.path.join(index_dir, field + ".postings")
        index[field] = LazyField(path, metadata["dictionaries"][field])
    return index

# # جست‌وجوی عبارتی و مجاورت
def _term_docs(index, term, field):
    fields = ("title", "abstract") if field == "both" else (field,)
    found = set()
    for name in fields:
        found.update(index[name].get(term, {}).keys())
    return found

def _phrase_in_posting(index, terms, doc_id, field):
    for name in (("title", "abstract") if field == "both" else (field,)):
        if not all(doc_id in index[name].get(term, {}) for term in terms):
            continue
        positions = set(index[name][terms[0]][doc_id])
        for offset, term in enumerate(terms[1:], 1):
            positions = {p for p in positions if p + offset in index[name][term][doc_id]}
        if positions:
            return True
    return False

def phrase_search(index, phrase, field="both"):
    terms = [term for term, _ in preprocess(phrase)]
    if not terms:
        return []
    docs = set.intersection(*[_term_docs(index, term, field) for term in terms])
    return [index["paper_ids"][doc] for doc in sorted(d for d in docs if _phrase_in_posting(index, terms, d, field))]

def proximity_search(index, first, second, distance, field="both"):
    docs = _term_docs(index, first, field) & _term_docs(index, second, field)
    answer = []
    for doc in sorted(docs):
        matched = False
        for name in (("title", "abstract") if field == "both" else (field,)):
            a = index[name].get(first, {}).get(doc, [])
            b = index[name].get(second, {}).get(doc, [])
            if any(abs(x-y) <= distance for x in a for y in b):
                matched = True
        if matched:
            answer.append(index["paper_ids"][doc])
    return answer

# # موتور جست‌وجوی بولی
_TOKEN = re.compile(r'"[^"]*"|\(|\)|/\d+|\bAND\b|\bOR\b|\bNOT\b|title:|abstract:|[a-zA-Z0-9*.-]+', re.I)

def _query_tokens(query):
    return _TOKEN.findall(normalize(query))

def boolean_search(index, query):
    tokens = _query_tokens(query)
    position = 0
    last_term = None

    def parse_or(field="both"):
        nonlocal position
        result = parse_and(field)
        while position < len(tokens) and tokens[position].upper() == "OR":
            position += 1
            result |= parse_and(field)
        return result

    def parse_and(field="both"):
        nonlocal position, last_term
        result = parse_not(field)
        left_term = last_term
        while position < len(tokens):
            token = tokens[position].upper()
            if token == "OR" or token == ")":
                break
            if re.fullmatch(r"/\d+", token):
                distance = int(token[1:])
                position += 1
                right_result = parse_not(field)
                right_term = last_term
                if left_term and right_term:
                    papers = proximity_search(index, left_term, right_term, distance, field)
                    result &= set(_ids_from_papers(index, papers))
                else:
                    result &= right_result
                left_term = right_term
                continue
            if token == "AND":
                position += 1
            right_result = parse_not(field)
            result &= right_result
            left_term = last_term
        return result

    def parse_not(field="both"):
        nonlocal position, last_term
        if position < len(tokens) and tokens[position].upper() == "NOT":
            position += 1
            last_term = None
            return set(index["paper_ids"]) - parse_atom(field)
        return parse_atom(field)

    def parse_atom(field="both"):
        nonlocal position, last_term
        last_term = None
        if position >= len(tokens):
            return set()
        token = tokens[position]
        if token.lower() == "title:":
            position += 1
            return parse_atom("title")
        if token.lower() == "abstract:":
            position += 1
            return parse_atom("abstract")
        if token == "(":
            position += 1
            value = parse_or(field)
            if position < len(tokens) and tokens[position] == ")":
                position += 1
            last_term = None
            return value
        if token.startswith('"') and token.endswith('"'):
            position += 1
            papers = phrase_search(index, token[1:-1], field)
            return set(_ids_from_papers(index, papers))
        if token.startswith("/"):
            position += 1
            return set()
        position += 1
        if "*" in token and "-" in token:
            parts = token.split("-")
            if len(parts) == 2:
                left_words = expand_wildcard(index, parts[0], "kgram")
                right_words = expand_wildcard(index, parts[1], "kgram")
                papers = set()
                for left_word in left_words:
                    for right_word in right_words:
                        papers.update(phrase_search(index, left_word + " " + right_word, field))
                return set(_ids_from_papers(index, papers))
        if "*" in token:
            papers = expand_wildcard(index, token, "kgram")
            return set(_ids_from_papers(index, papers))
        words = tokenize(token)
        if not words:
            return set()
        last_term = words[0]
        return _term_docs(index, words[0], field)

    found = parse_or()
    return [index["paper_ids"][doc] for doc in sorted(found)]

def _ids_from_papers(index, papers):
    wanted = set(papers)
    return [doc for doc, paper_id in index["paper_ids"].items() if paper_id in wanted]

# # ارزیابی نتایج
def evaluate_set(results, relevant):
    results, relevant = set(results), set(relevant)
    correct = len(results & relevant)
    precision = correct / len(results) if results else 0
    recall = correct / len(relevant) if relevant else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"precision": precision, "recall": recall, "F1": f1}

# # جست‌وجوی تقریبی
def build_permuterm(vocabulary):
    rotations = []
    for word in vocabulary:
        marked = word + "$"
        for i in range(len(marked)):
            rotations.append((marked[i:] + marked[:i], word))
    return sorted(rotations)

def build_kgram(vocabulary, k=3):
    index = defaultdict(set)
    for word in vocabulary:
        marked = "$" + word + "$"
        for i in range(max(0, len(marked) - k + 1)):
            index[marked[i:i+k]].add(word)
    return dict(index)

def _wildcard_match(word, pattern):
    expression = "^" + re.escape(pattern).replace(r"\*", ".*") + "$"
    return re.match(expression, word) is not None

def expand_wildcard(index, pattern, method="permuterm"):
    vocabulary = sorted(index["surface"])
    pattern = normalize(pattern)
    if method == "permuterm":
        rotations = build_permuterm(vocabulary)
        candidates = set(word for rotation, word in rotations)
    else:
        grams = set()
        marked_parts = pattern.split("*")
        for part_number, part in enumerate(marked_parts):
            if not part:
                continue
            # فقط ابتدای الگو و انتهای الگو مرز واقعی واژه هستند.
            padded = ("$" if part_number == 0 else "") + part
            if part_number == len(marked_parts) - 1:
                padded += "$"
            grams.update(padded[i:i+3] for i in range(max(0, len(padded)-2)))
        gram_index = build_kgram(vocabulary)
        if grams:
            sets = [gram_index.get(gram, set()) for gram in grams]
            candidates = set.intersection(*map(set, sets)) if sets else set(vocabulary)
        else:
            candidates = set(vocabulary)
    return sorted(word for word in candidates if _wildcard_match(word, pattern))

def damerau_levenshtein(first, second):
    rows, cols = len(first)+1, len(second)+1
    table = [[0]*cols for _ in range(rows)]
    for i in range(rows): table[i][0] = i
    for j in range(cols): table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if first[i-1] == second[j-1] else 1
            table[i][j] = min(table[i-1][j]+1, table[i][j-1]+1, table[i-1][j-1]+cost)
            if i > 1 and j > 1 and first[i-1] == second[j-2] and first[i-2] == second[j-1]:
                table[i][j] = min(table[i][j], table[i-2][j-2]+1)
    return table[-1][-1]

def _ngrams(word, k=3):
    word = "$" + word + "$"
    return set(word[i:i+k] for i in range(max(0, len(word)-k+1)))

def _jaccard(first, second):
    a, b = _ngrams(first), _ngrams(second)
    return len(a & b) / len(a | b) if a | b else 1.0

def correct_query(index, query, threshold=0.2):
    vocabulary = index["surface"]
    fixed = []
    for word in tokenize(query):
        if word in vocabulary:
            fixed.append(word)
            continue
        candidates = [candidate for candidate in vocabulary
                      if _jaccard(word, candidate) >= threshold
                      and damerau_levenshtein(word, candidate) <= 2]
        if candidates:
            candidates.sort(key=lambda item: (damerau_levenshtein(word, item),
                                               -_jaccard(word, item), item))
            fixed.append(candidates[0])
        else:
            fixed.append(word)
    return " ".join(fixed)

# # آمار ارزیابی و نمودارها
def zipf_data(counts):
    return sorted(counts.values(), reverse=True)

def heaps_data(documents, step=100):
    seen, tokens, output = set(), 0, []
    for doc in documents:
        for field in ("title", "abstract"):
            for word in tokenize(doc[field]):
                tokens += 1
                seen.add(word)
                if tokens % step == 0:
                    output.append((tokens, len(seen)))
    if tokens and (not output or output[-1][0] != tokens):
        output.append((tokens, len(seen)))
    return output

def fit_heaps(points):
    valid = [(math.log(t), math.log(m)) for t, m in points if t > 0 and m > 0]
    n = len(valid)
    if n < 2:
        return 0.0, 0.0
    sx = sum(x for x, y in valid); sy = sum(y for x, y in valid)
    sxx = sum(x*x for x, y in valid); sxy = sum(x*y for x, y in valid)
    b = (n*sxy-sx*sy)/(n*sxx-sx*sx)
    a = (sy-b*sx)/n
    return math.exp(a), b
