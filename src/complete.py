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

# #پیش‌پردازش_متن
def normalize(text):
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return text.replace("’", "'").replace("–", "-").replace("—", "-")

def tokenize(text):
    # خط تیره جداکننده است و بخش‌های واژه در موقعیت‌های متوالی قرار می‌گیرند.
    return re.findall(r"[a-z0-9]+", normalize(text))

def preprocess(text):
    return [(word, position) for position, word in enumerate(tokenize(text))]

# #خواندن_و_پاک‌سازی_داده‌ها
def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)

def load_collection(csv_path, validation_path=None):
    rows = []
    malformed = []
    extra_data = []
    raw_row_count = 0
    with open(csv_path, encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        for row_number, row in enumerate(reader, 2):
            raw_row_count += 1
            if len(row) < 3:
                malformed.append({"row": row_number, "reason": "fewer than three columns"})
                continue
            paper_id = (row[0] or "").strip()
            title = (row[1] or "").strip()
            # دو ستون انتهایی فایل، ستون‌های بدون نام استاد هستند.
            if len(row) >= 5:
                extra = [value.strip() for value in row[-2:]]
                abstract = ",".join(row[2:-2]).strip()
            else:
                extra = [""] * (5 - len(row))
                abstract = (row[2] or "").strip()
            if any(extra):
                extra_data.append({"row": row_number, "values": extra})
            if len(row) > 5:
                malformed.append({
                    "row": row_number,
                    "reason": "extra columns detected; abstract reconstructed from middle columns",
                    "column_count": len(row)
                })
            if paper_id and title:
                rows.append({"paperId": paper_id, "title": title, "abstract": abstract,
                             "source_row": row_number})
            else:
                malformed.append({"row": row_number, "reason": "missing paperId or title"})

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
        old = kept[by_id[paper_id]]
        if old["title"].casefold() == doc["title"].casefold():
            duplicate_same.append(paper_id)
            if len(doc["abstract"]) > len(old["abstract"]):
                old["abstract"] = doc["abstract"]
        else:
            duplicate_conflict.append(paper_id)
            kept.append(doc)

    present = {doc["paperId"] for doc in kept}
    missing = relevant_ids - present
    if missing:
        raise ValueError("شناسه‌های اعتبارسنجی در CSV پیدا نشدند: " + ", ".join(sorted(missing)))

    for doc_id, doc in enumerate(kept):
        doc["docID"] = doc_id
    load_collection.audit = {
        "input_rows": raw_row_count,
        "kept_documents": len(kept),
        "malformed_rows": malformed,
        "rows_with_extra_data": extra_data,
        "same_paper_duplicates": duplicate_same,
        "conflicting_duplicate_ids": duplicate_conflict,
        "missing_abstracts": sum(not d["abstract"] for d in kept),
        "validation_ids_missing": sorted(missing)
    }
    return kept

# #آمار_واژگان_و_سیاست‌های_حذف_واژه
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

# #ساخت_ایندکس_مکانی_در_حافظه
def build_memory_index(documents, stopwords=None, stemmer=None):
    stopwords = stopwords or set()
    index = {"title": defaultdict(dict), "abstract": defaultdict(dict),
             "paper_ids": {}, "surface": set(), "documents": documents,
             "term_frequency": dict(count_words(documents))}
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
        field_start = time.time()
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
        build_seconds = time.time() - field_start
        stats[field] = {"blocks": len(files), "bytes": sum(os.path.getsize(p) for p in files),
                        "build_seconds": build_seconds}
        all_files.extend(files)

    # ادغام مرتب‌شده فایل‌ها با heapq و خواندن خط‌به‌خط
    merged = {"title": {}, "abstract": {}, "paper_ids": {}, "surface": set()}
    for doc in documents:
        merged["paper_ids"][doc["docID"]] = doc["paperId"]
        for field in ("title", "abstract"):
            merged["surface"].update(tokenize(doc[field]))
    for field in ("title", "abstract"):
        merge_start = time.time()
        paths = [p for p in all_files if os.path.basename(p).startswith(field + "_")]
        handles = [open(path, "r", encoding="utf-8", buffering=65536) for path in paths]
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
        stats[field]["merge_seconds"] = time.time() - merge_start
    merged["spimi_stats"] = stats
    merged["term_frequency"] = dict(count_words(documents))
    merged["documents"] = documents
    save_index(merged, out_dir)
    return merged

# #کدگذاری_اعداد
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

# #ذخیره‌سازی_باینری_و_بارگذاری_تنبل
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

# #جست‌وجوی_عبارتی_و_مجاورت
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

# #موتور_جست‌وجوی_بولی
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
                left_words = expand_wildcard_terms(index, parts[0], "kgram")
                right_words = expand_wildcard_terms(index, parts[1], "kgram")
                papers = set()
                for left_word in left_words:
                    for right_word in right_words:
                        papers.update(phrase_search(index, left_word + " " + right_word, field))
                return set(_ids_from_papers(index, papers))
        if "*" in token:
            papers = expand_wildcard(index, token, "kgram")
            return set(papers)
        words = tokenize(token)
        if not words:
            return set()
        if len(words) > 1:
            papers = phrase_search(index, " ".join(words), field)
            return set(_ids_from_papers(index, papers))
        last_term = words[0]
        return _term_docs(index, words[0], field)

    found = parse_or()
    return [index["paper_ids"][doc] for doc in sorted(found)]

def _ids_from_papers(index, papers):
    wanted = set(papers)
    return [doc for doc, paper_id in index["paper_ids"].items() if paper_id in wanted]

# #ارزیابی_نتایج
def evaluate_set(results, relevant):
    results, relevant = set(results), set(relevant)
    correct = len(results & relevant)
    precision = correct / len(results) if results else 0
    recall = correct / len(relevant) if relevant else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"precision": precision, "recall": recall, "F1": f1}

# #جست‌وجوی_تقریبی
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

def expand_wildcard_terms(index, pattern, method="permuterm"):
    vocabulary = sorted(index["surface"])
    pattern = normalize(pattern)
    if method == "permuterm":
        rotations = build_permuterm(vocabulary)
        if pattern.count("*") == 1:
            before, after = pattern.split("*")
            prefix = after + "$" + before
            keys = [rotation for rotation, word in rotations]
            start = __import__("bisect").bisect_left(keys, prefix)
            candidates = set()
            while start < len(rotations) and rotations[start][0].startswith(prefix):
                candidates.add(rotations[start][1])
                start += 1
        else:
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

def expand_wildcard(index, pattern, method="permuterm"):
    """شناسه مقاله‌هایی را برمی‌گرداند که دست‌کم یک واژه منطبق دارند."""
    terms = expand_wildcard_terms(index, pattern, method)
    found = set()
    for term in terms:
        found.update(_term_docs(index, term, "both"))
    return [index["paper_ids"][doc_id] for doc_id in sorted(found)]

# #مدل_احتمالاتی_اصلاح_غلط_املایی
def _edit_signature(correct, typo):
    if len(correct) == len(typo) + 1:
        for i in range(len(correct)):
            if correct[:i] + correct[i+1:] == typo:
                return "deletion", correct[i]
    if len(typo) == len(correct) + 1:
        for i in range(len(typo)):
            if typo[:i] + typo[i+1:] == correct:
                return "insertion", typo[i]
    if len(correct) == len(typo):
        differences = [i for i in range(len(correct)) if correct[i] != typo[i]]
        if len(differences) == 1:
            i = differences[0]
            return "substitution", correct[i] + ">" + typo[i]
        if len(differences) == 2:
            i, j = differences
            if j == i + 1 and correct[i] == typo[j] and correct[j] == typo[i]:
                return "transposition", correct[i:j+1]
    return None, None

def generate_synthetic_typos(vocabulary, number=300, seed=42):
    import random
    random.seed(seed)
    words = [word for word in vocabulary if len(word) >= 3]
    words.sort()
    pairs = []
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    if not words:
        return pairs
    operations = ("deletion", "insertion", "substitution", "transposition")
    while len(pairs) < number:
        word = random.choice(words)
        operation = random.choice(operations)
        position = random.randrange(len(word))
        if operation == "deletion":
            typo = word[:position] + word[position+1:]
        elif operation == "insertion":
            typo = word[:position] + random.choice(alphabet) + word[position:]
        elif operation == "substitution":
            typo = word[:position] + random.choice(alphabet.replace(word[position], "")) + word[position+1:]
        else:
            if len(word) < 2:
                continue
            position = min(position, len(word)-2)
            typo = (word[:position] + word[position+1] + word[position]
                    + word[position+2:])
        if typo and typo != word:
            pairs.append((typo, word))
    return pairs

def train_noisy_channel(vocabulary, number=300, seed=42):
    matrices = {name: Counter() for name in
                ("deletion", "insertion", "substitution", "transposition")}
    pairs = generate_synthetic_typos(vocabulary, number, seed)
    for typo, correct in pairs:
        kind, key = _edit_signature(correct, typo)
        if kind:
            matrices[kind][key] += 1
    return {"matrices": matrices, "pairs": pairs}

def _channel_probability(correct, typo, model):
    kind, key = _edit_signature(correct, typo)
    if not kind:
        return 1e-12
    counts = model["matrices"][kind]
    total = sum(counts.values())
    # هموارسازی add-one برای جلوگیری از احتمال صفر
    return (counts[key] + 1) / (total + 1000)

def correct_query(index, query, threshold=0.2, lambda_weight=1.0, model=None):
    vocabulary = index["surface"]
    frequencies = index.get("term_frequency", {})
    if model is None:
        model = train_noisy_channel(vocabulary, 300, 42)
    gram_index = index.get("_kgram")
    if gram_index is None:
        gram_index = build_kgram(vocabulary)
        index["_kgram"] = gram_index
    total_frequency = sum(frequencies.values()) + max(1, len(vocabulary))
    fixed = []
    for word in tokenize(query):
        if word in vocabulary:
            fixed.append(word)
            continue
        query_grams = _ngrams(word)
        possible = set()
        for gram in query_grams:
            possible.update(gram_index.get(gram, set()))
        candidates = [candidate for candidate in possible
                      if _jaccard(word, candidate) >= threshold
                      and damerau_levenshtein(word, candidate) <= 2]
        if not candidates:
            fixed.append(word)
            continue
        def score(candidate):
            prior = (frequencies.get(candidate, 0) + 1) / total_frequency
            channel = _channel_probability(candidate, word, model)
            return lambda_weight * math.log(prior) + math.log(channel)
        candidates.sort(key=lambda candidate: (-score(candidate), candidate))
        fixed.append(candidates[0])
    return " ".join(fixed)

# #اندازه_واژه‌نامه_و_فشرده‌سازی_postingها
def dictionary_size_report(vocabulary, document_frequencies=None, block_sizes=(4, 8, 16)):
    words = sorted(vocabulary)
    count = len(words)
    frequencies = document_frequencies or {}
    fixed_width = count * (20 + 4 + 4)
    dictionary_string = "".join(words).encode("utf-8")
    string_length = len(dictionary_string)
    pointer_width = max(1, math.ceil(math.log2(max(2, string_length)) / 8))
    plain_string_size = string_length + count * (pointer_width + 8)
    report = {"fixed_width": fixed_width, "dictionary_string": plain_string_size}
    for block_size in block_sizes:
        blocks = [words[i:i+block_size] for i in range(0, count, block_size)]
        block_text = []
        front_text = []
        for block in blocks:
            block_text.append("".join(block))
            previous = ""
            encoded_block = ""
            for word in block:
                common = 0
                while common < min(len(previous), len(word)) and previous[common] == word[common]:
                    common += 1
                encoded_block += word[common:]
                previous = word
            front_text.append(encoded_block)
        blocked_bytes = sum(len(x.encode("utf-8")) for x in block_text)
        front_bytes = sum(len(x.encode("utf-8")) for x in front_text)
        block_pointer_width = max(1, math.ceil(math.log2(max(2, blocked_bytes)) / 8))
        report["blocking_k_" + str(block_size)] = (
            blocked_bytes + len(blocks) * block_pointer_width + count * (pointer_width + 8)
        )
        report["front_coding_k_" + str(block_size)] = (
            front_bytes + len(blocks) * block_pointer_width + count * (pointer_width + 8)
        )
    return report

def _bits_to_bytes(bits):
    padding = (-len(bits)) % 8
    padded = bits + ("0" * padding)
    return bytes(int(padded[i:i+8], 2) for i in range(0, len(padded), 8)), padding

def measure_postings_compression(index):
    report = {}
    for field in ("title", "abstract"):
        raw_bytes = 0
        all_values, doc_gaps, position_gaps = [], [], []
        for term in index[field].keys():
            posting = index[field].get(term, {})
            values = [len(posting)]
            previous_doc = 0
            for doc_id in sorted(posting):
                doc_gap = doc_id - previous_doc
                previous_doc = doc_id
                doc_gaps.append(doc_gap)
                positions = sorted(posting[doc_id])
                values.extend([doc_gap, len(positions)])
                previous_position = 0
                for position in positions:
                    gap = position - previous_position
                    previous_position = position
                    position_gaps.append(gap)
                    values.append(gap)
            all_values.extend(values)
            raw_bytes += len(values) * 4

        vb_data = b"".join(vb_encode_number(value) for value in all_values)
        start = time.perf_counter()
        vb_decoded = vb_decode(vb_data)
        vb_seconds = time.perf_counter() - start

        gamma_bits = "".join(gamma_encode_number(value + 1) for value in all_values)
        gamma_data, padding = _bits_to_bytes(gamma_bits)
        start = time.perf_counter()
        gamma_decoded = gamma_decode(gamma_bits)
        gamma_seconds = time.perf_counter() - start

        doc_vb_bits = sum(len(vb_encode_number(value)) * 8 for value in doc_gaps)
        pos_vb_bits = sum(len(vb_encode_number(value)) * 8 for value in position_gaps)
        doc_gamma_bits = sum(len(gamma_encode_number(value + 1)) for value in doc_gaps)
        pos_gamma_bits = sum(len(gamma_encode_number(value + 1)) for value in position_gaps)
        report[field] = {
            "raw_bytes": raw_bytes,
            "vb_bytes": len(vb_data),
            "gamma_bytes": len(gamma_data),
            "gamma_bits": len(gamma_bits),
            "vb_decode_seconds": vb_seconds,
            "gamma_decode_seconds": gamma_seconds,
            "vb_round_trip": vb_decoded == all_values,
            "gamma_round_trip": gamma_decoded == [value + 1 for value in all_values],
            "average_vb_bits_per_doc_gap": doc_vb_bits / len(doc_gaps) if doc_gaps else 0,
            "average_vb_bits_per_position_gap": pos_vb_bits / len(position_gaps) if position_gaps else 0,
            "average_gamma_bits_per_doc_gap": doc_gamma_bits / len(doc_gaps) if doc_gaps else 0,
            "average_gamma_bits_per_position_gap": pos_gamma_bits / len(position_gaps) if position_gaps else 0,
            "integer_count": len(all_values)
        }
    return report

# #آمار_ارزیابی_و_نمودارها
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
