"""اجرای کامل و آموزشی پروژه بازیابی اطلاعات ScholarSearch."""
import csv
import json
import math
import os
import re
import time
import random
import pickle
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from src.compression import vb_encode_number, vb_decode, gamma_encode_number, gamma_decode, to_gaps
from src.evaluation import evaluate_set
from src.tolerant import expand_permuterm, expand_kgram, correct_query, damerau_levenshtein, jaccard
from src.storage import save_compressed_index
from src.spimi import write_blocks, merge_blocks

STOPWORDS = set("""
a an the and or but if while with to of in on for from by as at is are was were be been being
this that these those it its we they he she you i our their your not no do does did have has had
can could should would may might will shall about above after again against all am any because
before between both during each few further here how into more most other some such than then
there through under until up very what when where which who whom why
""".split())

def normalize(text):
    return unicodedata.normalize("NFKC", str(text or "")).casefold().replace("’", "'").replace("–", "-").replace("—", "-")

def tokenize(text):
    return re.findall(r"[a-z0-9]+", normalize(text))

def preprocess(text):
    return [(word, pos) for pos, word in enumerate(tokenize(text))]

def load_collection(path):
    docs, seen = [], {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = (row.get("paperId") or "").strip()
            title = (row.get("title") or "").strip()
            abstract = (row.get("abstract") or "").strip()
            if not pid or not title:
                continue
            if pid in seen:
                old = seen[pid]
                if len(abstract) > len(old["abstract"]):
                    old["abstract"] = abstract
                continue
            doc = {"docID": len(docs), "paperId": pid, "title": title, "abstract": abstract}
            docs.append(doc)
            seen[pid] = doc
    return docs

def word_counts(docs):
    counts = Counter()
    for d in docs:
        counts.update(tokenize(d["title"]))
        counts.update(tokenize(d["abstract"]))
    return counts

def stopword_policies(counts):
    return {
        "S0_none": set(),
        "S1_top30": {w for w, n in counts.most_common(30)},
        "S2_frequency_gt_1000": {w for w, n in counts.items() if n > 1000},
        "S3_standard_english": set(STOPWORDS),
    }

def stem_word(word):
    """پسوندزدایی آموزشی و سبک، بدون وابستگی خارجی."""
    for suffix in ("ization", "ational", "fulness", "ousness", "iveness", "ingly", "edly",
                   "ments", "ment", "ness", "ing", "ies", "ied", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            if suffix in ("ies", "ied"):
                return word[:-len(suffix)] + "y"
            return word[:-len(suffix)]
    return word

def lemma_word(word):
    """قاعده‌های ساده برای شکل رایج جمع و فعل."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("ves"):
        return word[:-3] + "f"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    if len(word) > 4 and word.endswith("ing"):
        base = word[:-3]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(word) > 3 and word.endswith("ed"):
        return word[:-2]
    return word

def build_index(docs, stopwords=None):
    index = {"title": defaultdict(lambda: defaultdict(list)),
             "abstract": defaultdict(lambda: defaultdict(list)), "paper_ids": {}}
    stopwords = stopwords or set()
    for d in docs:
        did = d["docID"]
        index["paper_ids"][did] = d["paperId"]
        for field in ("title", "abstract"):
            for word, pos in preprocess(d[field]):
                if word not in stopwords:
                    index[field][word][did].append(pos)
    return index

def simple_and(index, query, field="both"):
    terms = tokenize(query)
    if not terms:
        return set()
    fields = ("title", "abstract") if field == "both" else (field,)
    answer = None
    for term in terms:
        found = set()
        for f in fields:
            found.update(index[f].get(term, {}).keys())
        answer = found if answer is None else answer & found
    return answer or set()

def phrase_search(index, phrase, field="both", distance=1):
    terms = tokenize(phrase)
    if not terms:
        return set()
    fields = ("title", "abstract") if field == "both" else (field,)
    result = set()
    for f in fields:
        first = index[f].get(terms[0], {})
        for did, positions in first.items():
            for start in positions:
                ok = True
                for offset, term in enumerate(terms[1:], 1):
                    next_positions = index[f].get(term, {}).get(did, [])
                    if not any(start + offset <= p <= start + offset + distance - 1 for p in next_positions):
                        ok = False
                        break
                if ok:
                    result.add(did)
                    break
    return result

def proximity_search(index, first, second, window=5, field="both"):
    fields = ("title", "abstract") if field == "both" else (field,)
    answer = set()
    for f in fields:
        a, b = index[f].get(first, {}), index[f].get(second, {})
        for did in set(a) & set(b):
            if any(abs(x-y) <= window for x in a[did] for y in b[did]):
                answer.add(did)
    return answer

class QueryParser:
    """Parser بازگشتی ساده برای AND، OR، NOT، پرانتز، phrase و field."""
    def __init__(self, index, paper_ids):
        self.index, self.paper_ids = index, paper_ids
        self.all_docs = set(paper_ids)
        self.tokens = re.findall(r'"[^"]+"|\(|\)|\bAND\b|\bOR\b|\bNOT\b|[^\s()]+', "", re.I)

    def search(self, query):
        self.tokens = re.findall(r'"[^"]+"|\(|\)|\bAND\b|\bOR\b|\bNOT\b|[^\s()]+', query, re.I)
        self.position = 0
        if not self.tokens:
            return set()
        answer = self.parse_or()
        return answer

    def peek(self):
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self):
        token = self.peek()
        if token is not None:
            self.position += 1
        return token

    def parse_or(self):
        answer = self.parse_and()
        while (self.peek() or "").upper() == "OR":
            self.take()
            answer |= self.parse_and()
        return answer

    def parse_and(self):
        answer = self.parse_not()
        while self.peek() is not None and (self.peek() or "").upper() not in ("OR", ")"):
            if (self.peek() or "").upper() == "AND":
                self.take()
            answer &= self.parse_not()
        return answer

    def parse_not(self):
        if (self.peek() or "").upper() == "NOT":
            self.take()
            return self.all_docs - self.parse_not()
        return self.parse_atom()

    def parse_atom(self):
        token = self.take()
        if token is None:
            return set()
        if token == "(":
            result = self.parse_or()
            if self.peek() == ")":
                self.take()
            return result
        field = "both"
        if ":" in token and not token.startswith('"'):
            field, token = token.split(":", 1)
            if field not in ("title", "abstract"):
                field = "both"
        if token.startswith('"') and token.endswith('"'):
            return phrase_search(self.index, token[1:-1], field)
        return simple_and(self.index, token, field)

def zipf_heaps(counts, docs):
    frequencies = sorted(counts.values(), reverse=True)
    total = sum(frequencies)
    zipf = [{"rank": i+1, "frequency": n} for i, n in enumerate(frequencies[:100])]
    tokens_seen, vocabulary = 0, set()
    heaps = []
    for i, d in enumerate(docs, 1):
        words = tokenize(d["title"]) + tokenize(d["abstract"])
        tokens_seen += len(words)
        vocabulary.update(words)
        if i == 1 or i % max(1, len(docs)//20) == 0 or i == len(docs):
            heaps.append({"documents": i, "tokens": tokens_seen, "vocabulary": len(vocabulary)})
    return {"zipf_top100": zipf, "total_tokens": total, "unique_terms": len(counts), "heaps": heaps}

def spimi_build(docs, field, max_terms, stopwords=None):
    """SPIMI ساده با محدودیت تعداد رخداد واژه در هر بلوک."""
    blocks, block = [], defaultdict(lambda: defaultdict(list))
    used = 0
    for d in docs:
        for word, pos in preprocess(d[field]):
            if word in (stopwords or set()):
                continue
            block[word][d["docID"]].append(pos)
            used += 1
            if used >= max_terms:
                blocks.append({w: dict(v) for w, v in block.items()})
                block, used = defaultdict(lambda: defaultdict(list)), 0
    if block:
        blocks.append({w: dict(v) for w, v in block.items()})
    merged = defaultdict(lambda: defaultdict(list))
    for part in blocks:
        for word, postings in part.items():
            for did, positions in postings.items():
                merged[word][did].extend(positions)
    return {w: {did: sorted(pos) for did, pos in posting.items()} for w, posting in merged.items()}, len(blocks)

def vb_encode_list(numbers):
    return b"".join(vb_encode_number(int(n)) for n in numbers)

def gamma_encode_list(numbers):
    return "".join(gamma_encode_number(int(n)) for n in numbers)

def front_code(words, group_size=4):
    result = []
    for start in range(0, len(words), group_size):
        group = words[start:start+group_size]
        prefix = os.path.commonprefix(group)
        result.append({"prefix": prefix, "suffixes": [w[len(prefix):] for w in group]})
    return result

def dictionary_layouts(vocabulary):
    words = sorted(vocabulary)
    return {
        "sorted_array": words,
        "hash_table": {w: i for i, w in enumerate(words)},
        "blocked_dictionary": [{"block": words[i:i+4]} for i in range(0, len(words), 4)],
        "front_coding": front_code(words),
    }

def encode_postings(index):
    encoded = {}
    for field in ("title", "abstract"):
        encoded[field] = {}
        for term, posting in index[field].items():
            rows = []
            for did, positions in sorted(posting.items()):
                rows.append({"doc_gap": did, "tf": len(positions), "position_gaps": to_gaps(positions)})
            encoded[field][term] = rows
    return encoded

def noisy_channel_suggest(vocabulary, observed, counts):
    """مدل ساده کانال نویز: احتمال پیشین واژه و هزینه خطاهای ویرایشی."""
    if observed in vocabulary:
        return observed
    best_word, best_score = observed, float("-inf")
    ranked = []
    for candidate in vocabulary:
        if abs(len(candidate) - len(observed)) > 2:
            continue
        similarity = jaccard(observed, candidate)
        if similarity >= 0.15:
            ranked.append((similarity, candidate))
    ranked.sort(reverse=True)
    for similarity, candidate in ranked[:50]:
        distance = damerau_levenshtein(observed, candidate)
        if distance > 2:
            continue
        score = math.log(counts.get(candidate, 1) + 1) - 2.5 * distance + similarity
        if score > best_score or (score == best_score and candidate < best_word):
            best_word, best_score = candidate, score
    return best_word

def noisy_channel_experiment(vocabulary, samples=300, counts=None):
    """۳۰۰ نمونه مصنوعی با خطاهای حذف، درج، جانشینی و جابه‌جایی."""
    rng = random.Random(42)
    words = sorted(w for w in vocabulary if len(w) >= 5)
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    counts = counts or Counter()
    records, correct = [], 0
    if not words:
        return {"samples": 0, "accuracy": 0.0, "examples": []}
    for _ in range(samples):
        original = rng.choice(words)
        chars = list(original)
        operation = rng.choice(("delete", "insert", "replace", "transpose"))
        if operation == "delete" and len(chars) > 2:
            del chars[rng.randrange(len(chars))]
        elif operation == "insert":
            chars.insert(rng.randrange(len(chars)+1), rng.choice(alphabet))
        elif operation == "replace":
            pos = rng.randrange(len(chars))
            chars[pos] = rng.choice(alphabet)
        elif operation == "transpose" and len(chars) > 2:
            pos = rng.randrange(len(chars)-1)
            chars[pos], chars[pos+1] = chars[pos+1], chars[pos]
        noisy = "".join(chars)
        nearby = {word for word in vocabulary if abs(len(word) - len(noisy)) <= 2}
        guess = noisy_channel_suggest(nearby or vocabulary, noisy, counts)
        ok = guess == original
        correct += int(ok)
        if len(records) < 20:
            records.append({"original": original, "noisy": noisy, "predicted": guess, "correct": ok})
    return {"samples": samples, "correct": correct, "accuracy": correct/samples, "examples": records}

def run_all(data_dir="data", output_dir="outputs"):
    started = time.time()
    os.makedirs(output_dir, exist_ok=True)
    docs = load_collection(os.path.join(data_dir, "data.csv"))
    counts = word_counts(docs)
    policies = stopword_policies(counts)
    index = build_index(docs)
    vocab = set(counts)
    results = {
        "collection": {"documents": len(docs), "unique_terms": len(vocab),
                       "empty_abstracts": sum(not d["abstract"] for d in docs),
                       "duplicate_paper_ids_removed": None},
        "preprocessing": {
            "policies": {k: len(v) for k, v in policies.items()},
            "remaining_terms": {k: len(vocab - v) for k, v in policies.items()},
            "stemmed_unique_terms": len({stem_word(w) for w in vocab}),
            "lemmatized_unique_terms": len({lemma_word(w) for w in vocab}),
            "stemming_examples": {w: stem_word(w) for w in list(sorted(vocab))[:20]},
            "lemmatization_examples": {w: lemma_word(w) for w in list(sorted(vocab))[:20]}
        },
        "distribution": zipf_heaps(counts, docs),
        "spimi": {}, "dictionary": {}, "compression": {}, "evaluation": {},
        "tolerant": {}, "noisy_channel": {}
    }
    # تعداد اسناد با شناسه یکتای خام را از فایل اصلی نیز ثبت می‌کنیم.
    with open(os.path.join(data_dir, "data.csv"), encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    results["collection"]["raw_rows"] = len(raw_rows)
    results["collection"]["duplicate_paper_ids_removed"] = len(raw_rows) - len(docs)

    for budget in (1000, 5000, 20000):
        folder = os.path.join(output_dir, "spimi_" + str(budget))
        block_files = write_blocks(docs, folder, max_postings=budget)
        merged = merge_blocks(block_files)
        field_stats = {}
        for field in ("title", "abstract"):
            built = merged[field]
            direct = {w: {did: pos for did, pos in p.items()} for w, p in index[field].items()}
            blocks = sum(1 for path in block_files if os.path.basename(path).startswith(field + "_"))
            field_stats[field] = {"blocks": blocks, "terms": len(built), "matches_direct_index": built == direct}
        results["spimi"][str(budget)] = field_stats

    results["dictionary"] = {name: len(value) for name, value in dictionary_layouts(vocab).items()}
    encoded = encode_postings(index)
    vb_values, gamma_values = [], []
    for field in ("title", "abstract"):
        for posting in index[field].values():
            for did, positions in posting.items():
                vb_values.extend([did + 1, len(positions)])
                vb_values.extend([x + 1 for x in to_gaps(positions)])
                gamma_values.extend([did + 1, len(positions)])
                gamma_values.extend([x + 1 for x in to_gaps(positions)])
    vb_bytes = vb_encode_list(vb_values)
    gamma_bits = gamma_encode_list(gamma_values)
    results["compression"] = {
        "numbers": len(vb_values), "variable_byte_bytes": len(vb_bytes),
        "gamma_bits": len(gamma_bits), "gamma_bytes_estimate": math.ceil(len(gamma_bits)/8),
        "vb_round_trip": vb_decode(vb_bytes) == vb_values,
        "gamma_round_trip": gamma_decode(gamma_bits) == gamma_values,
        "dictionary_layouts": dictionary_layouts(vocab),
    }
    with open(os.path.join(output_dir, "index.bin"), "wb") as f:
        pickle.dump(encoded, f, protocol=pickle.HIGHEST_PROTOCOL)
    lazy_index = save_compressed_index(index, os.path.join(output_dir, "index.jsonl"))
    lazy_ok = all(lazy_index.get(field, term) == dict(index[field][term])
                  for field in ("title", "abstract") for term in list(index[field])[:20])
    results["compression"]["lazy_decode_verified"] = lazy_ok

    validation_path = os.path.join(data_dir, "validation.json")
    with open(validation_path, encoding="utf-8") as f:
        validation = json.load(f)
    parser = QueryParser(index, index["paper_ids"])
    by_id = {d["paperId"]: d for d in docs}
    for query, relevant_ids in validation.items():
        found_ids = {index["paper_ids"][did] for did in parser.search(query)}
        metrics = evaluate_set(found_ids, relevant_ids)
        results["evaluation"][query.strip()] = {"retrieved": len(found_ids), "relevant": len(relevant_ids), **metrics}

    tolerant_path = os.path.join(data_dir, "tolerant_queries.json")
    with open(tolerant_path, encoding="utf-8") as f:
        tolerant = json.load(f)
    results["tolerant"] = {"misspelled": [], "wildcard": [], "single_term_wildcards": []}
    for row in tolerant.get("misspelled", []):
        fixed = correct_query(vocab, row["noisy_query"])
        results["tolerant"]["misspelled"].append({"query_id": row["query_id"], "expected": row["original"], "input": row["noisy_query"], "corrected": fixed})
    for row in tolerant.get("wildcard", []):
        pattern = row["wildcard_query"]
        kgram_terms, permuterm_terms = [], []
        for term in re.findall(r"[a-z0-9*]+", normalize(pattern)):
            if "*" in term:
                kgram_terms.extend(expand_kgram(vocab, term))
                permuterm_terms.extend(expand_permuterm(vocab, term))
            else:
                kgram_terms.append(term)
                permuterm_terms.append(term)
        results["tolerant"]["wildcard"].append({
            "query_id": row["query_id"], "query": pattern,
            "kgram_terms": sorted(set(kgram_terms))[:100],
            "permuterm_terms": sorted(set(permuterm_terms))[:100],
            "methods_agree": set(kgram_terms) == set(permuterm_terms)
        })
    for pattern in tolerant.get("single_term_wildcards", []):
        results["tolerant"]["single_term_wildcards"].append({"query": pattern, "matches": expand_kgram(vocab, pattern)[:100]})
    results["noisy_channel"] = noisy_channel_experiment(vocab, 300, counts)
    results["runtime_seconds"] = round(time.time()-started, 2)

    with open(os.path.join(output_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return results

if __name__ == "__main__":
    data = run_all()
    print(json.dumps({"collection": data["collection"], "runtime_seconds": data["runtime_seconds"],
                      "spimi": data["spimi"], "compression": data["compression"],
                      "noisy_channel": data["noisy_channel"]}, ensure_ascii=False, indent=2))
