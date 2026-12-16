"""اجرای همه‌ی آزمایش‌های تکلیف و ساخت جدول‌ها، نمودارها، results.json و گزارش."""
import json
import math
import os
import random
import shutil
import time
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import src.storage as storage
from src.scholarsearch import (SEED, AUDIT, load_collection, load_validation, preprocess, tokenize,
                               make_stopword_sets, apply_stopwords, stem_word, lemma_word, index_term)
from src.spimi import write_blocks, merge_blocks, reference_index, same_index
from src.compression import (encode_postings, decode_postings, to_gaps, vb_encode_number, gamma_encode_number,
                             FixedWidthDictionary, StringDictionary, BlockedDictionary, FrontCodedDictionary)
from src.query import search, boolean_search, query_tokens
from src.evaluation import evaluate_set
from src.tolerant import (build_permuterm, build_kgram, expand_permuterm, expand_kgram, wildcard_brute_force,
                          Speller, correct_query_with, damerau_levenshtein, levenshtein)
from src import expand_wildcard, correct_query

random.seed(SEED)
np.random.seed(SEED)

RESULTS = {}


def table(rows, headers):
    """یک جدول را به شکل متن ساده چاپ می‌کند."""
    widths = []
    for i, h in enumerate(headers):
        w = len(str(h))
        for r in rows:
            w = max(w, len(str(r[i])))
        widths.append(w)
    line = " | ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("-" * len(line))
    for r in rows:
        print(" | ".join(str(x).ljust(widths[i]) for i, x in enumerate(r)))


def fmt(x):
    return f"{x:.3f}"


# ==================== بخش صفر ====================
def part0(data_dir):
    print("=" * 25, "بخش صفر: بررسی و تمیز کردن داده", "=" * 25)
    docs = load_collection(os.path.join(data_dir, "data.csv"))
    validation = load_validation(os.path.join(data_dir, "validation.json"))
    print("تعداد ردیف‌های فایل:", AUDIT["raw_rows"])
    print("ردیف‌هایی که در ستون چهارم یا پنجم مقدار دارند:", AUDIT["rows_with_extra_columns"])
    print("عنوان‌های خراب که تعمیر شدند:", len(AUDIT["repaired_titles"]))
    for old, new in AUDIT["repaired_titles"]:
        print("   ", old, " ==> ", new)
    print("ردیف‌هایی که ستون اضافه‌شان داده‌ی جانبی بود و نادیده گرفته شد:", AUDIT["extra_columns_ignored"])
    print("چکیده‌هایی که وسط کار بریده شده‌اند:", len(AUDIT["truncated_abstracts"]))
    print("مقاله‌ای که دو بار آمده:", AUDIT["same_paper_twice"])
    print("شناسه‌ای که بین دو مقاله‌ی متفاوت مشترک است:", AUDIT["shared_id_different_papers"])
    print("تعداد مقاله‌ها بعد از تمیز کردن:", len(docs))
    print("مقاله‌های بدون چکیده:", AUDIT["empty_abstracts"])
    relevant = set()
    for query in validation:
        relevant.update(validation[query])
    kept = set(d["paperId"] for d in docs)
    print("تعداد مقاله‌های مرتبط در validation:", len(relevant), "- همه در مجموعه هستند:", relevant <= kept)
    RESULTS["part0"] = dict(AUDIT)
    RESULTS["part0"]["relevant_kept"] = relevant <= kept
    return docs, validation


# ==================== بخش یک ====================
def part1(docs, validation, out_dir):
    print("=" * 25, "بخش یک: پیش‌پردازش و آمار واژه‌ها", "=" * 25)
    policies, counts = make_stopword_sets(docs)

    # stopword های S1 و S2 با فراوانی
    for name in ["S1", "S2"]:
        words = sorted(policies[name], key=lambda w: (-counts[w], w))
        print("\nstopword های سیاست", name, ":", len(words))
        print(", ".join(w + "(" + str(counts[w]) + ")" for w in words))

    # واژه‌هایی از هر پرس‌وجو که بعد از هر سیاست باقی می‌مانند
    print("\nواژه‌های باقی‌مانده از پرس‌وجوهای validation:")
    rows = []
    survival = {}
    for query in validation:
        words = tokenize(query)
        row = [query]
        survival[query] = {}
        for name in ["S0", "S1", "S2", "S3"]:
            kept = [w for w in words if w not in policies[name]]
            survival[query][name] = kept
            row.append(" ".join(kept))
        rows.append(row)
    table(rows, ["query", "S0", "S1", "S2", "S3"])

    # انتخاب سیاست: S3 چون کلمه‌های مهم پرس‌وجوها مثل model و detection و network را حذف نمی‌کند
    chosen = "S3"
    print("\nسیاست انتخاب شده:", chosen)

    # مقایسه stemming و lemmatization
    vocabulary = set(counts)
    sizes = {
        "none": len(vocabulary),
        "porter": len(set(stem_word(w) for w in vocabulary)),
        "wordnet": len(set(lemma_word(w) for w in vocabulary)),
    }
    print("\nاندازه واژگان:")
    table([[k, v] for k, v in sizes.items()], ["method", "vocabulary"])
    examples = []
    for w in ["networks", "network", "probes", "detection", "learning", "dynamics", "applications"]:
        examples.append([w, stem_word(w), lemma_word(w)])
    table(examples, ["word", "porter", "wordnet"])

    titles_networks = [d["docID"] for d in docs if "networks" in tokenize(d["title"])]
    titles_network = [d["docID"] for d in docs if "network" in tokenize(d["title"])]
    porter_match = [d["docID"] for d in docs if stem_word("network") in [stem_word(w) for w in tokenize(d["title"])]]
    lemma_match = [d["docID"] for d in docs if lemma_word("network") in [lemma_word(w) for w in tokenize(d["title"])]]
    print("عنوان‌هایی که networks دارند:", len(titles_networks))
    print("عنوان‌هایی که network دارند:", len(titles_network))
    print("با Porter، عنوان‌هایی که با network یکی می‌شوند:", len(porter_match))
    print("با WordNet، عنوان‌هایی که با network یکی می‌شوند:", len(lemma_match))
    print("همه‌ی عنوان‌های دارای networks با Porter پیدا می‌شوند:", set(titles_networks) <= set(porter_match))

    # قانون Zipf
    frequencies = sorted(counts.values(), reverse=True)
    ranks = list(range(1, len(frequencies) + 1))
    plt.figure()
    plt.loglog(ranks, frequencies, marker=".", linestyle="none", markersize=3)
    plt.xlabel("rank")
    plt.ylabel("collection frequency")
    plt.title("Zipf's law")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "zipf.png"), dpi=120)
    plt.close()

    # قانون Heaps: اندازه واژگان با خواندن مجموعه
    tokens_seen = 0
    seen = set()
    T_list, M_list = [], []
    for d in docs:
        words = tokenize(d["title"]) + tokenize(d["abstract"])
        tokens_seen += len(words)
        seen.update(words)
        T_list.append(tokens_seen)
        M_list.append(len(seen))
    logT = np.log10(T_list)
    logM = np.log10(M_list)
    b, logk = np.polyfit(logT, logM, 1)
    k = 10 ** logk
    print("\nHeaps: k =", round(k, 3), ", b =", round(b, 4))
    print("کل توکن‌ها T =", tokens_seen, "، اندازه واژگان M =", len(seen))
    plt.figure()
    plt.loglog(T_list, M_list, label="actual")
    plt.loglog(T_list, [k * t ** b for t in T_list], "--", label="fit")
    plt.xlabel("tokens T")
    plt.ylabel("vocabulary M")
    plt.title("Heaps' law")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "heaps.png"), dpi=120)
    plt.close()

    RESULTS["part1"] = {
        "S1": [(w, counts[w]) for w in sorted(policies["S1"], key=lambda w: (-counts[w], w))],
        "S2": [(w, counts[w]) for w in sorted(policies["S2"], key=lambda w: (-counts[w], w))],
        "S3_size": len(policies["S3"]),
        "survival": survival,
        "chosen": chosen,
        "vocab_sizes": sizes,
        "examples": examples,
        "titles_networks": len(titles_networks),
        "titles_network": len(titles_network),
        "porter_match": len(porter_match),
        "lemma_match": len(lemma_match),
        "heaps_k": float(k),
        "heaps_b": float(b),
        "tokens": tokens_seen,
        "surface_vocab": len(seen),
    }
    return policies, counts


# ==================== بخش دو ====================
def part2(docs, policies, out_dir):
    print("=" * 25, "بخش دو: ساخت ایندکس با SPIMI", "=" * 25)
    stopwords = policies[RESULTS["part1"]["chosen"]]
    use_stemming = True
    storage.SETTINGS["stopwords"] = stopwords
    storage.SETTINGS["use_stemming"] = use_stemming

    reference = reference_index(docs, stopwords, use_stemming)
    rows = []
    sweep = {}
    for budget in [20000, 100000, 500000]:
        folder = os.path.join(out_dir, "blocks_" + str(budget))
        if os.path.exists(folder):
            shutil.rmtree(folder)
        start = time.time()
        files = write_blocks(docs, folder, budget, stopwords, use_stemming)
        build_time = time.time() - start
        start = time.time()
        merged = {"title": merge_blocks(files["title"]), "abstract": merge_blocks(files["abstract"])}
        merge_time = time.time() - start
        total_bytes = 0
        for field in ["title", "abstract"]:
            for path in files[field]:
                total_bytes += os.path.getsize(path)
        blocks = len(files["title"]) + len(files["abstract"])
        ok = same_index(merged["title"], reference["title"]) and same_index(merged["abstract"], reference["abstract"])
        sweep[budget] = {"title_blocks": len(files["title"]), "abstract_blocks": len(files["abstract"]),
                         "blocks": blocks, "bytes": total_bytes, "build_time": build_time,
                         "merge_time": merge_time, "same_as_reference": ok}
        rows.append([budget, len(files["title"]), len(files["abstract"]), blocks, total_bytes,
                     round(build_time, 2), round(merge_time, 2), ok])
        shutil.rmtree(folder)
    table(rows, ["budget", "title blocks", "abstract blocks", "blocks", "bytes written", "build s", "merge s", "equal"])

    # مقایسه‌ی اندازه دیکشنری با پیش‌بینی Heaps
    k = RESULTS["part1"]["heaps_k"]
    b = RESULTS["part1"]["heaps_b"]
    tokens = 0
    indexed_terms = set()
    for d in docs:
        for field in ["title", "abstract"]:
            for word, position in apply_stopwords(preprocess(d[field]), stopwords):
                tokens += 1
                indexed_terms.add(stem_word(word))
    predicted_surface = k * RESULTS["part1"]["tokens"] ** b
    predicted_indexed = k * tokens ** b
    observed_union = len(set(reference["title"]) | set(reference["abstract"]))
    print("\nواژگان سطحی واقعی:", RESULTS["part1"]["surface_vocab"], "، پیش‌بینی Heaps:", round(predicted_surface))
    print("توکن‌های ایندکس شده (بعد از حذف stopword):", tokens)
    print("واژه‌های یکتای ایندکس (اجتماع دو فیلد، بعد از stemming):", observed_union,
          "، پیش‌بینی Heaps:", round(predicted_indexed))
    print("تعداد واژه‌های دیکشنری عنوان:", len(reference["title"]), "، چکیده:", len(reference["abstract"]))
    RESULTS["part2"] = {"sweep": sweep, "tokens_indexed": tokens, "observed_index_terms": observed_union,
                        "predicted_surface": predicted_surface, "predicted_indexed": predicted_indexed,
                        "title_terms": len(reference["title"]), "abstract_terms": len(reference["abstract"])}
    return reference


# ==================== بخش سه ====================
def part3(docs, reference, validation, out_dir, index_dir):
    print("=" * 25, "بخش سه: فشرده‌سازی و ذخیره‌سازی", "=" * 25)
    terms = sorted(set(reference["title"]) | set(reference["abstract"]))
    layouts = [FixedWidthDictionary(terms), StringDictionary(terms), BlockedDictionary(terms, 4),
               FrontCodedDictionary(terms, 4)]
    rows = []
    sizes = {}
    for layout in layouts:
        sizes[layout.name] = layout.size_bytes()
        rows.append([layout.name, layout.size_bytes()])
    table(rows, ["dictionary layout", "bytes"])
    long_terms = [t for t in terms if len(t.encode("utf-8")) > 20]
    print("واژه‌هایی که بیشتر از ۲۰ بایت هستند:", len(long_terms))

    # بررسی درستی lookup
    lookup_ok = True
    for layout in layouts:
        for term in terms[::50]:
            if layout.terms[layout.lookup(term)] != term:
                lookup_ok = False
        if layout.lookup("zzzznotaword") != -1:
            lookup_ok = False
    print("lookup همه‌ی چیدمان‌ها درست است:", lookup_ok)

    # اثر k روی اندازه و سرعت
    queries = terms[::10] + ["zzzznotaword"]
    rows = []
    k_sweep = {}
    for k in [4, 8, 16]:
        for layout in [BlockedDictionary(terms, k), FrontCodedDictionary(terms, k)]:
            start = time.time()
            for repeat in range(20):
                for q in queries:
                    layout.lookup(q)
            elapsed = time.time() - start
            k_sweep[layout.name] = {"bytes": layout.size_bytes(), "lookup_seconds": elapsed, "lookups": len(queries) * 20}
            rows.append([layout.name, layout.size_bytes(), len(queries) * 20, round(elapsed, 4)])
    table(rows, ["layout", "bytes", "lookups", "seconds"])

    # شمردن تعداد مقایسه‌ها در lookup چون زمان‌ها خیلی نزدیک به هم هستند
    rows = []
    for k in [4, 8, 16]:
        comparisons = 0
        decoded_chars = 0
        blocks = (len(terms) + k - 1) // k
        for q in terms:
            # جست‌وجوی دودویی روی بلوک‌ها
            low, high = 0, blocks - 1
            block = -1
            while low <= high:
                middle = (low + high) // 2
                comparisons += 1
                first = terms[middle * k]
                if first <= q:
                    block = middle
                    low = middle + 1
                else:
                    high = middle - 1
            start = block * k
            group = terms[start:start + k]
            # پیمایش خطی داخل بلوک
            for word in group:
                comparisons += 1
                if word == q:
                    break
            # در front coding باید نویسه‌های بلوک بازسازی شوند
            decoded_chars += len(group[0])
            for word in group[1:]:
                prefix = 0
                while prefix < len(group[0]) and prefix < len(word) and group[0][prefix] == word[prefix]:
                    prefix += 1
                decoded_chars += len(word) - prefix
                if word == q:
                    break
        rows.append([k, comparisons, decoded_chars])
        k_sweep["k" + str(k) + "_work"] = {"comparisons": comparisons, "front_decoded_chars": decoded_chars}
    print("\nکار انجام شده برای lookup همه‌ی واژه‌ها:")
    table(rows, ["k", "comparisons", "front coding decoded chars"])

    # فشرده‌سازی posting ها
    rows = []
    postings_stats = {}
    for codec in ["raw", "vb", "gamma"]:
        all_ok = True
        checked = 0
        for field in ["title", "abstract"]:
            size = 0
            start = time.time()
            encoded = []
            for term in reference[field]:
                data = encode_postings(reference[field][term], codec)
                encoded.append((data, len(reference[field][term]), reference[field][term]))
                size += len(data)
            encode_time = time.time() - start
            start = time.time()
            for data, df, original in encoded:
                decoded = decode_postings(data, df, codec)
            decode_time = time.time() - start
            for data, df, original in encoded:
                checked += 1
                if decode_postings(data, df, codec) != original:
                    all_ok = False
            postings_stats[(codec, field)] = {"bytes": size, "decode_time": decode_time}
        postings_stats[codec] = {"round_trip": all_ok, "lists_checked": checked}

    # میانگین بیت برای هر doc gap و position gap
    bits = {}
    for field in ["title", "abstract"]:
        doc_gaps, pos_gaps = [], []
        for term in reference[field]:
            postings = reference[field][term]
            doc_gaps.extend(to_gaps(sorted(postings)))
            for doc_id in postings:
                pos_gaps.extend(to_gaps(postings[doc_id]))
        for codec in ["raw", "vb", "gamma"]:
            doc_bits = 0
            pos_bits = 0
            for gap in doc_gaps:
                if codec == "raw":
                    doc_bits += 32
                elif codec == "vb":
                    doc_bits += 8 * len(vb_encode_number(gap))
                else:
                    doc_bits += len(gamma_encode_number(gap + 1))
            for gap in pos_gaps:
                if codec == "raw":
                    pos_bits += 32
                elif codec == "vb":
                    pos_bits += 8 * len(vb_encode_number(gap))
                else:
                    pos_bits += len(gamma_encode_number(gap + 1))
            bits[(codec, field)] = (doc_bits / len(doc_gaps), pos_bits / len(pos_gaps))

    for field in ["title", "abstract"]:
        for codec in ["raw", "vb", "gamma"]:
            rows = rows
    rows = []
    for field in ["title", "abstract"]:
        for codec in ["raw", "vb", "gamma"]:
            s = postings_stats[(codec, field)]
            rows.append([field, codec, s["bytes"], round(s["decode_time"], 3),
                         round(bits[(codec, field)][0], 2), round(bits[(codec, field)][1], 2)])
    table(rows, ["field", "codec", "bytes", "decode s", "bits/doc gap", "bits/position gap"])
    for codec in ["raw", "vb", "gamma"]:
        print(codec, "round trip برای همه‌ی", postings_stats[codec]["lists_checked"], "لیست:",
              postings_stats[codec]["round_trip"])

    # ذخیره و بارگذاری
    # گاما کوچک‌تر است ولی VB سریع‌تر decode می‌شود؛ برای ذخیره VB را انتخاب می‌کنیم
    storage.SETTINGS["codec"] = "vb"
    if os.path.exists(index_dir):
        shutil.rmtree(index_dir)
    storage.build_index(docs, index_dir, 100000)
    index = storage.load_index(index_dir)
    same = True
    for query in validation:
        # پرس‌وجو به شکل AND واژه‌ها اجرا می‌شود
        and_query = " AND ".join(query_terms(index, query))
        memory_result = search(MemoryIndex(reference, docs, storage.SETTINGS["stopwords"], True), and_query)
        loaded_result = search(index, and_query)
        if memory_result != loaded_result:
            same = False
        print("  ", query, "->", len(loaded_result), "نتیجه، برابر با ایندکس حافظه:", memory_result == loaded_result)
    print("ایندکس بارگذاری شده روی همه‌ی پرس‌وجوها همان نتیجه را می‌دهد:", same)
    print("تعداد posting list هایی که decode شدند:", index.decoded_count,
          "از", len(index.dictionary["title"]) + len(index.dictionary["abstract"]))

    RESULTS["part3"] = {"dictionary_sizes": sizes, "long_terms": len(long_terms), "lookup_ok": lookup_ok,
                        "k_sweep": k_sweep,
                        "postings": {f + "_" + c: postings_stats[(c, f)] for f in ["title", "abstract"] for c in ["raw", "vb", "gamma"]},
                        "bits": {f + "_" + c: bits[(c, f)] for f in ["title", "abstract"] for c in ["raw", "vb", "gamma"]},
                        "round_trip": {c: postings_stats[c] for c in ["raw", "vb", "gamma"]},
                        "loaded_same": same}
    return index


class MemoryIndex:
    """نسخه‌ی داخل حافظه از ایندکس که همان شکل ایندکس بارگذاری شده را دارد (برای مقایسه)."""
    def __init__(self, reference, docs, stopwords, use_stemming):
        self.reference = reference
        self.paper_ids = [d["paperId"] for d in docs]
        self.stopwords = set(stopwords)
        self.use_stemming = use_stemming

    def get_postings(self, field, term):
        return self.reference[field].get(term, {})


# ==================== بخش چهار ====================
def query_terms(index, query):
    """واژه‌های پرس‌وجو بدون stopword ها (برای ساختن AND و OR)."""
    words = []
    for word, position in preprocess(query):
        if word not in index.stopwords:
            words.append(word)
    return words


def run_query(index, query, field):
    """پرس‌وجو را در یک فیلد اجرا می‌کند و paperId ها را برمی‌گرداند."""
    if field == "title":
        query = "title:(" + query + ")"
    elif field == "abstract":
        query = "abstract:(" + query + ")"
    return boolean_search(index, query)


def part4(index, validation):
    print("=" * 25, "بخش چهار: موتور جست‌وجوی Boolean", "=" * 25)
    runs = {}
    tables = {}
    for field in ["title", "abstract", "both"]:
        rows = []
        for query in validation:
            terms = query_terms(index, query)
            forms = {
                "and": " AND ".join(terms),
                "or": " OR ".join(terms),
                "phrase": '"' + query + '"',
            }
            for form in ["and", "or", "phrase"]:
                found = run_query(index, forms[form], field)
                m = evaluate_set(found, validation[query])
                rows.append([query, form, len(found), fmt(m["precision"]), fmt(m["recall"]), fmt(m["F1"])])
                runs.setdefault(form + "_" + field, {})[query] = found
        print("\nفیلد:", field)
        table(rows, ["query", "form", "results", "P", "R", "F1"])
        tables[field] = rows

    custom = [
        'title:(object AND detection) AND NOT abstract:"remote sensing"',
        "deep AND (neural OR convolutional) AND NOT segmentation",
        "deep neural /3 network",
        '("machine learning" OR "deep learning") AND NOT survey AND title:image',
        "(graph /2 neural) AND (network OR networks) AND NOT (social OR citation)",
    ]
    print("\nپرس‌وجوهای دلخواه:")
    rows = []
    for query in custom:
        found = boolean_search(index, query)
        rows.append([query, len(found), ", ".join(p[:8] for p in found[:5])])
        runs.setdefault("custom", {})[query] = found
    table(rows, ["query", "results", "first paperIds (8 chars)"])

    # چند نمونه برای نشان دادن parser
    print("\nتوکن‌های یک پرس‌وجو:", query_tokens(custom[0]))
    RESULTS["part4"] = {"tables": tables, "custom": rows}
    return runs


# ==================== بخش پنج ====================
def wildcard_slots(index, query):
    """پرس‌وجوی wildcard را به اسلات‌ها تقسیم می‌کند؛ خط تیره هم جداکننده است."""
    import re
    from src.scholarsearch import normalize
    tokens = re.findall(r"[a-z0-9*]+", normalize(query))
    return tokens


def expand_slot(index, slot, method):
    if "*" in slot:
        return expand_wildcard(index, slot, method)
    return [slot]


def wildcard_query_docs(index, query, method):
    """هر الگو به OR واژه‌هایش باز می‌شود و اسلات‌ها با AND به هم وصل می‌شوند."""
    slots = wildcard_slots(index, query)
    docs = None
    expansions = []
    for slot in slots:
        words = expand_slot(index, slot, method)
        if "*" not in slot and slot in index.stopwords:
            # stopword ایندکس نشده، پس این اسلات را کنار می‌گذاریم
            expansions.append((slot, 0, "stopword"))
            continue
        expansions.append((slot, len(words), ""))
        found = set()
        for word in words:
            # واژه‌ی سطحی به واژه‌ی ایندکس تبدیل می‌شود و در هر دو فیلد جست‌وجو می‌شود
            found.update(search(index, word))
        docs = found if docs is None else docs & found
    if docs is None:
        docs = set()
    return sorted(docs), expansions


def docs_to_papers(index, doc_ids):
    result = []
    for doc_id in doc_ids:
        paper = index.paper_ids[doc_id]
        if paper not in result:
            result.append(paper)
    return result


def part5(index, validation, data_dir, out_dir, runs):
    print("=" * 25, "بخش پنج: جست‌وجوی مقاوم", "=" * 25)
    tolerant = json.load(open(os.path.join(data_dir, "tolerant_queries.json"), encoding="utf-8"))

    # ---------- 5.1 wildcard ----------
    print("الگوهای تک‌واژه‌ای:")
    rows = []
    single = {}
    for pattern in tolerant["single_term_wildcards"]:
        a = expand_wildcard(index, pattern, "permuterm")
        b = expand_wildcard(index, pattern, "kgram")
        c = wildcard_brute_force(index.surface_vocabulary, pattern)
        single[pattern] = a
        rows.append([pattern, len(a), len(b), len(c), a == b == c, ", ".join(a[:5])])
    table(rows, ["pattern", "permuterm", "kgram", "brute", "identical", "examples"])

    # اندازه‌ی دو ایندکس
    rot = index.permuterm
    kg = index.kgram
    permuterm_size = sum(len(r) + len(w) for r, w in rot)
    kgram_size = sum(len(g) + sum(len(w) for w in words) for g, words in kg.items())
    print("اندازه‌ی تقریبی permuterm (تعداد نویسه‌ها):", permuterm_size, "، تعداد چرخش‌ها:", len(rot))
    print("اندازه‌ی تقریبی k-gram (تعداد نویسه‌ها):", kgram_size, "، تعداد سه‌حرفی‌ها:", len(kg))

    print("\nپرس‌وجوهای wildcard چندواژه‌ای:")
    rows = []
    wildcard_runs = {}
    wildcard_info = []
    for row in tolerant["wildcard"]:
        query = row["wildcard_query"]
        docs, expansions = wildcard_query_docs(index, query, "permuterm")
        docs2, expansions2 = wildcard_query_docs(index, query, "kgram")
        papers = docs_to_papers(index, docs)
        original = [t["original"] for t in tolerant["misspelled"] if t["query_id"] == row["query_id"]][0].strip()
        m = evaluate_set(papers, validation[original])
        slot_text = ", ".join(s + ":" + str(n) for s, n, note in expansions)
        rows.append([row["query_id"], query, slot_text, len(papers), fmt(m["precision"]), fmt(m["recall"]),
                     fmt(m["F1"]), docs == docs2])
        wildcard_runs[original] = papers
        wildcard_info.append({"query_id": row["query_id"], "query": query, "slots": expansions,
                              "results": len(papers), **m})
    table(rows, ["id", "wildcard query", "slot expansions", "results", "P", "R", "F1", "methods agree"])

    # ---------- 5.2 اصلاح املا ----------
    speller = Speller(index.surface_counts)
    index.speller = speller
    print("\nتعداد جفت‌های آموزشی مصنوعی:", len(speller.training_pairs))
    print("نمونه‌هایی از جفت‌های آموزشی (غلط، درست، نوع خطا):", speller.training_pairs[:8])
    counts_by_op = Counter(op for typo, correct, op in speller.training_pairs)
    print("تعداد هر نوع خطا:", dict(counts_by_op))

    print("\nاصلاح پرس‌وجوهای غلط:")
    rows = []
    total_wrong = 0
    total_fixed = 0
    miscorrections = []
    corrected_queries = {}
    for row in tolerant["misspelled"]:
        corrected = correct_query(index, row["noisy_query"])
        noisy_words = [w for w, p in preprocess(row["noisy_query"])]
        original_words = [w for w, p in preprocess(row["original"])]
        corrected_words = corrected.split()
        for i in range(len(noisy_words)):
            if noisy_words[i] != original_words[i]:
                total_wrong += 1
                if corrected_words[i] == original_words[i]:
                    total_fixed += 1
                else:
                    miscorrections.append((noisy_words[i], corrected_words[i], original_words[i]))
        corrected_queries[row["query_id"]] = corrected
        rows.append([row["query_id"], row["noisy_query"], corrected, row["original"]])
    table(rows, ["id", "noisy", "corrected", "original"])
    accuracy = total_fixed / total_wrong if total_wrong else 0
    print("تعداد واژه‌های غلط:", total_wrong, "، اصلاح درست:", total_fixed, "، دقت واژه‌ای:", fmt(accuracy))
    print("اصلاح‌های اشتباه:", miscorrections)

    # مقایسه‌ی Levenshtein و Damerau برای خطاهای جابه‌جایی
    print("\nمقایسه Levenshtein و Damerau برای جابه‌جایی حروف:")
    rows = []
    for typo, correct in [("nueral", "neural"), ("netwrok", "network")]:
        rows.append([typo, correct, levenshtein(typo, correct), damerau_levenshtein(typo, correct)])
    # برای netwrok اگر کاندیدای دیگری با فاصله‌ی Levenshtein کمتر یا مساوی باشد
    table(rows, ["typo", "correct", "levenshtein", "damerau"])
    lev_compare = []
    for typo, correct in [("nueral", "neural"), ("netwrok", "network")]:
        better_or_equal = []
        for word in speller.vocabulary:
            if word != correct and levenshtein(typo, word) <= levenshtein(typo, correct):
                better_or_equal.append((word, levenshtein(typo, word)))
        lev_compare.append((typo, correct, better_or_equal[:10], len(better_or_equal)))
        print(typo, ": واژه‌هایی که Levenshtein آن‌ها با", correct, "مساوی یا کمتر است:", len(better_or_equal),
              better_or_equal[:10])

    # نمودار دقت بر حسب tau و lambda روی جفت‌های آموزشی مصنوعی
    taus = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    lambdas = [0.0, 0.5, 1.0, 1.5, 2.0]
    grid = []
    for lam in lambdas:
        line = []
        for tau in taus:
            good = 0
            for typo, correct, op in speller.training_pairs:
                if speller.correct_word(typo, tau, lam) == correct:
                    good += 1
            line.append(good / len(speller.training_pairs))
        grid.append(line)
    plt.figure()
    for i, lam in enumerate(lambdas):
        plt.plot(taus, grid[i], marker="o", label="lambda=" + str(lam))
    plt.xlabel("tau (Jaccard threshold)")
    plt.ylabel("accuracy on synthetic pairs")
    plt.title("Correction accuracy vs tau and lambda")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "correction_tau_lambda.png"), dpi=120)
    plt.close()
    print("\nدقت روی جفت‌های مصنوعی:")
    table([[lambdas[i]] + [fmt(x) for x in grid[i]] for i in range(len(lambdas))], ["lambda"] + ["tau=" + str(t) for t in taus])

    # ---------- 5.3 مقاومت جست‌وجوی Boolean ----------
    print("\nمقاومت جست‌وجوی Boolean (AND روی هر دو فیلد):")
    rows = []
    robust = {"clean_and_both": {}, "noisy_and_both": {}, "corrected_and_both": {}, "wildcard_and_both": {}}
    for row in tolerant["misspelled"]:
        original = row["original"].strip()
        relevant = validation[original]
        clean = boolean_search(index, " AND ".join(query_terms(index, original)))
        noisy = boolean_search(index, " AND ".join(query_terms(index, row["noisy_query"])))
        corrected_text = corrected_queries[row["query_id"]]
        corrected = boolean_search(index, " AND ".join(query_terms(index, corrected_text)))
        wild = wildcard_runs[original]
        robust["clean_and_both"][original] = clean
        robust["noisy_and_both"][original] = noisy
        robust["corrected_and_both"][original] = corrected
        robust["wildcard_and_both"][original] = wild
        for name, found in [("clean", clean), ("noisy", noisy), ("corrected", corrected), ("wildcard", wild)]:
            m = evaluate_set(found, relevant)
            rows.append([original, name, len(found), fmt(m["precision"]), fmt(m["recall"]), fmt(m["F1"])])
    table(rows, ["query", "version", "results", "P", "R", "F1"])

    RESULTS["part5"] = {"single": rows_single(rows=single), "permuterm_size": permuterm_size, "kgram_size": kgram_size,
                        "permuterm_rotations": len(rot), "kgrams": len(kg), "wildcard": wildcard_info,
                        "accuracy": accuracy, "wrong_words": total_wrong, "fixed_words": total_fixed,
                        "miscorrections": miscorrections, "lev_compare": lev_compare,
                        "grid": grid, "taus": taus, "lambdas": lambdas,
                        "training_ops": dict(counts_by_op), "robust": rows}
    runs.update(robust)
    return runs


def rows_single(rows):
    return {p: len(v) for p, v in rows.items()}


# ==================== اجرای کل پروژه ====================
def run_all(data_dir="data", out_dir="outputs", index_dir="index"):
    start = time.time()
    os.makedirs(out_dir, exist_ok=True)
    docs, validation = part0(data_dir)
    policies, counts = part1(docs, validation, out_dir)
    reference = part2(docs, policies, out_dir)
    index = part3(docs, reference, validation, out_dir, index_dir)
    runs = part4(index, validation)
    runs = part5(index, validation, data_dir, out_dir, runs)
    with open("results.json", "w", encoding="utf-8") as file:
        json.dump(runs, file, indent=1)
    RESULTS["runtime"] = time.time() - start
    print("\nزمان کل اجرا (ثانیه):", round(RESULTS["runtime"], 1))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as file:
        json.dump(RESULTS, file, ensure_ascii=False, indent=1, default=str)
    from src.report import build_report
    build_report(out_dir, "report.pdf")
    print("گزارش ساخته شد: report.pdf")
    return RESULTS
