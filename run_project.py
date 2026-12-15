# # اجرای پروژه ScholarSearch
import json, os, time
from src.complete import load_collection, load_json, tokenize, count_words, make_stopword_sets, build_index, build_memory_index, load_index, boolean_search, expand_wildcard, correct_query, evaluate_set, heaps_data, fit_heaps, dictionary_size_report, measure_postings_compression

# # مسیر فایل‌های استاد
DATA = "data"
CSV_PATH = os.path.join(DATA, "data.csv")
VALIDATION_PATH = os.path.join(DATA, "validation.json")
TOLERANT_PATH = os.path.join(DATA, "tolerant_queries.json")

# # خواندن داده و ممیزی
documents = load_collection(CSV_PATH, VALIDATION_PATH)
audit = load_collection.audit
print("تعداد مقاله‌های نگه‌داشته‌شده:", len(documents))
print("تعداد چکیده‌های خالی:", audit["missing_abstracts"])
print("تعداد ردیف‌های دارای ستون اضافی:", len(audit["malformed_rows_with_extra_data"]))
print("تعداد تکرارهای یک مقاله:", len(audit["same_paper_duplicates"]))
print("تعداد شناسه‌های مشترک بین مقاله‌های متفاوت:", len(audit["conflicting_duplicate_ids"]))

# # آمار واژگان و سیاست‌های توقف
counts = count_words(documents)
stopword_sets, _ = make_stopword_sets(documents)
print("تعداد واژه‌های یکتا:", len(counts))
print("واژه‌های پرتکرار S1:", list(counts.most_common(30)))
print("واژه‌های S2:", [(w, counts[w]) for w in sorted(stopword_sets["S2"])])

# # بررسی باقی‌ماندن واژه‌های پرس‌وجو در چهار سیاست
validation = load_json(VALIDATION_PATH)
survival = {}
for policy, stopwords in stopword_sets.items():
    survival[policy] = {}
    for query in validation:
        terms = tokenize(query.strip())
        survival[policy][query.strip()] = [term for term in terms if term not in stopwords]
with open("outputs/stopword_survival.json", "w", encoding="utf-8") as file:
    json.dump(survival, file, ensure_ascii=False, indent=2)

# # مقایسه ریشه‌یابی و Lemmatization
normalization_report = {}
try:
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    all_words = list(counts.keys())
    normalization_report["no_normalization_vocabulary"] = len(set(all_words))
    normalization_report["porter_vocabulary"] = len(set(stemmer.stem(word) for word in all_words))
    try:
        normalization_report["wordnet_vocabulary"] = len(set(lemmatizer.lemmatize(word) for word in all_words))
        normalization_report["wordnet_status"] = "success"
    except LookupError:
        normalization_report["wordnet_status"] = "WordNet corpus is not installed"
except ImportError:
    normalization_report["nltk_status"] = "Install nltk to run this comparison"
with open("outputs/normalization_report.json", "w", encoding="utf-8") as file:
    json.dump(normalization_report, file, ensure_ascii=False, indent=2)


# # ساخت نمودار Zipf و Heaps
os.makedirs("outputs", exist_ok=True)
heaps = heaps_data(documents)
heaps_k, heaps_b = fit_heaps(heaps)
with open("outputs/statistics.json", "w", encoding="utf-8") as file:
    json.dump({"vocabulary_size": len(counts), "heaps_k": heaps_k, "heaps_b": heaps_b,
               "zipf_frequencies": sorted(counts.values(), reverse=True), "heaps_points": heaps},
              file, ensure_ascii=False, indent=2)

# # آزمایش بودجه‌های مختلف SPIMI
spimi_results = {}
for budget in (20000, 100000, 500000):
    folder = "outputs/spimi_" + str(budget)
    start = time.time()
    built = build_index(documents, folder, memory_budget=budget, stopwords=set())
    elapsed = time.time() - start
    reference = build_memory_index(documents)
    equal = True
    for field in ("title", "abstract"):
        if dict(built[field]) != dict(reference[field]):
            equal = False
    spimi_results[str(budget)] = {
        "seconds": round(elapsed, 3),
        "blocks": built["spimi_stats"],
        "equal_to_reference": equal
    }
    print("بودجه:", budget, "زمان:", round(elapsed, 2), "برابری:", equal)
    if not equal:
        raise AssertionError("خروجی SPIMI با ایندکس مرجع برابر نیست.")

# # بارگذاری تنبل ایندکس نهایی
loaded = load_index("outputs/spimi_100000")
with open("outputs/spimi_budget_report.json", "w", encoding="utf-8") as file:
    json.dump(spimi_results, file, ensure_ascii=False, indent=2)

# # گزارش فشرده‌سازی
compression = measure_postings_compression(built)
dictionary_sizes = dictionary_size_report(built["surface"])
with open("outputs/compression_report.json", "w", encoding="utf-8") as file:
    json.dump({"postings": compression, "dictionary": dictionary_sizes},
              file, ensure_ascii=False, indent=2)

# # اجرای پرس‌وجوهای اعتبارسنجی
validation = load_json(VALIDATION_PATH)
tolerant = load_json(TOLERANT_PATH)
results, metrics = {}, {}
for query, relevant in validation.items():
    clean_query = query.strip()
    for field in ("title", "abstract", "both"):
        prefix = "" if field == "both" else field + ":"
        for kind in ("and", "or", "phrase"):
            if kind == "phrase":
                expression = prefix + '"' + clean_query + '"'
            else:
                joiner = " AND " if kind == "and" else " OR "
                expression = prefix + "(" + joiner.join(clean_query.split()) + ")"
            run_name = kind + "_" + field
            found = boolean_search(loaded, expression)
            results.setdefault(run_name, {})[clean_query] = found
            metrics.setdefault(run_name, {})[clean_query] = {"count": len(found), **evaluate_set(found, relevant)}

# # اجرای پرس‌وجوهای غلط املایی
for item in tolerant.get("misspelled", []):
    noisy = item["noisy_query"].strip()
    fixed = correct_query(loaded, noisy)
    results.setdefault("noisy_and_both", {})[noisy] = boolean_search(loaded, " AND ".join(noisy.split()))
    results.setdefault("corrected_and_both", {})[noisy] = boolean_search(loaded, " AND ".join(fixed.split()))

# # اجرای پرس‌وجوهای Wildcard
for item in tolerant.get("wildcard", []):
    query = item["wildcard_query"].strip()
    slots = []
    for pattern in query.split():
        if "*" in pattern:
            matches = expand_wildcard(loaded, pattern, "kgram")
            slots.append("(" + " OR ".join(matches) + ")" if matches else "(notfound)")
        else:
            slots.append(pattern)
    results.setdefault("wildcard_and_both", {})[query] = boolean_search(loaded, " AND ".join(slots))

# # ذخیره نتایج
with open("results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, ensure_ascii=False, indent=2)
with open("outputs/metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, ensure_ascii=False, indent=2)
print("نتایج در results.json ذخیره شد.")
