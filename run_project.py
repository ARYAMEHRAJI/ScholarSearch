# #اجرای_پروژه_ScholarSearch
import json, os, time
os.makedirs("outputs", exist_ok=True)

from src.complete import load_collection, load_json, tokenize, count_words, make_stopword_sets, build_index, build_memory_index, load_index, boolean_search, expand_wildcard, expand_wildcard_terms, correct_query, evaluate_set, heaps_data, fit_heaps, dictionary_size_report, measure_postings_compression, train_noisy_channel

# #مسیر_فایل‌های_استاد
DATA = "data"
CSV_PATH = os.path.join(DATA, "data.csv")
VALIDATION_PATH = os.path.join(DATA, "validation.json")
TOLERANT_PATH = os.path.join(DATA, "tolerant_queries.json")

# #خواندن_داده_و_ممیزی
documents = load_collection(CSV_PATH, VALIDATION_PATH)
audit = load_collection.audit
print("تعداد مقاله‌های نگه‌داشته‌شده:", len(documents))
print("تعداد چکیده‌های خالی:", audit["missing_abstracts"])
print("تعداد ردیف‌های دارای داده در ستون‌های بدون نام:", len(audit["rows_with_extra_data"]))
print("تعداد ردیف‌های خراب یا اصلاح‌شده:", len(audit["malformed_rows"]))
print("نمونه داده‌های ستون‌های بدون نام:", audit["rows_with_extra_data"][:30])
with open("outputs/data_audit.json", "w", encoding="utf-8") as file:
    json.dump(audit, file, ensure_ascii=False, indent=2)
print("تعداد تکرارهای یک مقاله:", len(audit["same_paper_duplicates"]))
print("تعداد شناسه‌های مشترک بین مقاله‌های متفاوت:", len(audit["conflicting_duplicate_ids"]))

# #آمار_واژگان_و_سیاست‌های_توقف
counts = count_words(documents)
try:
    from nltk.corpus import stopwords
    english_stopwords = set(stopwords.words("english"))
except Exception:
    english_stopwords = set()
    print("هشدار: فهرست NLTK نصب نیست، سیاست S3 در این اجرا خالی است.")
stopword_sets, _ = make_stopword_sets(documents, english_stopwords)
print("تعداد واژه‌های یکتا:", len(counts))
print("واژه‌های پرتکرار S1:", list(counts.most_common(30)))
print("واژه‌های S2:", [(w, counts[w]) for w in sorted(stopword_sets["S2"])])

# #بررسی_باقی‌ماندن_واژه‌های_پرس‌وجو_در_چهار_سیاست
os.makedirs("outputs", exist_ok=True)
validation = load_json(VALIDATION_PATH)
survival = {}
for policy, stopwords in stopword_sets.items():
    survival[policy] = {}
    for query in validation:
        terms = tokenize(query.strip())
        survival[policy][query.strip()] = [term for term in terms if term not in stopwords]
with open("outputs/stopword_survival.json", "w", encoding="utf-8") as file:
    json.dump(survival, file, ensure_ascii=False, indent=2)

# #مقایسه_ریشه‌یابی_و_Lemmatization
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


# #ساخت_نمودار_Zipf_و_Heaps
os.makedirs("outputs", exist_ok=True)
heaps = heaps_data(documents)
heaps_k, heaps_b = fit_heaps(heaps)
with open("outputs/statistics.json", "w", encoding="utf-8") as file:
    json.dump({"vocabulary_size": len(counts), "heaps_k": heaps_k, "heaps_b": heaps_b,
               "zipf_frequencies": sorted(counts.values(), reverse=True), "heaps_points": heaps},
              file, ensure_ascii=False, indent=2)

# #رسم_نمودارهای_Zipf_و_Heaps
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
frequencies = sorted(counts.values(), reverse=True)
plt.figure()
plt.loglog(range(1, len(frequencies) + 1), frequencies)
plt.xlabel("Rank")
plt.ylabel("Collection frequency")
plt.title("Zipf's law")
plt.savefig("outputs/zipf.png", dpi=160, bbox_inches="tight")
plt.close()

plt.figure()
plt.loglog([point[0] for point in heaps], [point[1] for point in heaps])
plt.xlabel("Number of tokens (T)")
plt.ylabel("Vocabulary size (M)")
plt.title("Heaps' law: k = %.4f, b = %.4f" % (heaps_k, heaps_b))
plt.savefig("outputs/heaps.png", dpi=160, bbox_inches="tight")
plt.close()


# #آزمایش_بودجه‌های_مختلف_SPIMI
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

# #بارگذاری_تنبل_ایندکس_نهایی
loaded = load_index("outputs/spimi_100000")
with open("outputs/spimi_budget_report.json", "w", encoding="utf-8") as file:
    json.dump(spimi_results, file, ensure_ascii=False, indent=2)

# #گزارش_فشرده‌سازی
compression = measure_postings_compression(built)
dictionary_sizes = dictionary_size_report(built["surface"])
with open("outputs/compression_report.json", "w", encoding="utf-8") as file:
    json.dump({"postings": compression, "dictionary": dictionary_sizes},
              file, ensure_ascii=False, indent=2)

# #اجرای_پرس‌وجوهای_اعتبارسنجی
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

# #ارزیابی_اصلاح_غلط_املایی
correction_report = []
noisy_model = train_noisy_channel(loaded['surface'], 300, 42)
validation_by_clean_query = {key.strip(): value for key, value in validation.items()}
for item in tolerant.get("misspelled", []):
    original = item["original"].strip()
    noisy = item["noisy_query"].strip()
    fixed = correct_query(loaded, noisy, model=noisy_model)
    original_words = tokenize(original)
    fixed_words = tokenize(fixed)
    correct_words = sum(1 for a, b in zip(original_words, fixed_words) if a == b)
    accuracy = correct_words / len(original_words) if original_words else 0
    relevant = validation_by_clean_query.get(original, [])
    noisy_results = boolean_search(loaded, " AND ".join(noisy.split()))
    fixed_results = boolean_search(loaded, " AND ".join(fixed.split()))
    results.setdefault("noisy_and_both", {})[noisy] = noisy_results
    results.setdefault("corrected_and_both", {})[noisy] = fixed_results
    correction_report.append({
        "original": original, "noisy": noisy, "corrected": fixed,
        "word_accuracy": accuracy,
        "miscorrections": [b for a, b in zip(original_words, fixed_words) if a != b],
        "noisy_metrics": evaluate_set(noisy_results, relevant),
        "corrected_metrics": evaluate_set(fixed_results, relevant)
    })
with open("outputs/correction_report.json", "w", encoding="utf-8") as file:
    json.dump(correction_report, file, ensure_ascii=False, indent=2)

# #بررسی_دقت_با_آستانه_و_وزن‌های_مختلف
threshold_values = [0.1, 0.2, 0.3]
lambda_values = [0.0, 0.5, 1.0, 2.0]
parameter_report = {}
for threshold in threshold_values:
    for weight in lambda_values:
        correct = 0
        total = 0
        for item in tolerant.get("misspelled", []):
            original_words = tokenize(item["original"])
            fixed_words = tokenize(correct_query(
                loaded, item["noisy_query"], threshold, weight, noisy_model
            ))
            total += len(original_words)
            correct += sum(1 for a, b in zip(original_words, fixed_words) if a == b)
        parameter_report[str(threshold) + "_" + str(weight)] = correct / total if total else 0
with open("outputs/correction_parameters.json", "w", encoding="utf-8") as file:
    json.dump(parameter_report, file, ensure_ascii=False, indent=2)

# #نمودار_حساسیت_اصلاح_غلط_املایی
plt.figure()
for threshold in threshold_values:
    values = [parameter_report[str(threshold) + "_" + str(weight)] for weight in lambda_values]
    plt.plot(lambda_values, values, marker="o", label="tau=" + str(threshold))
plt.xlabel("Lambda")
plt.ylabel("Word correction accuracy")
plt.legend()
plt.title("Spelling correction: threshold and prior weight")
plt.savefig("outputs/correction_sensitivity.png", dpi=160, bbox_inches="tight")
plt.close()

# #آزمون_هشت_الگوی_تک‌واژه‌ای_Wildcard
wildcard_checks = {}
for pattern in tolerant.get("single_term_wildcards", []):
    permuterm_terms = expand_wildcard_terms(loaded, pattern, "permuterm")
    kgram_terms = expand_wildcard_terms(loaded, pattern, "kgram")
    wildcard_checks[pattern] = {
        "permuterm_count": len(permuterm_terms),
        "kgram_count": len(kgram_terms),
        "same_results": permuterm_terms == kgram_terms
    }
    if permuterm_terms != kgram_terms:
        raise AssertionError("خروجی دو روش Wildcard یکسان نیست: " + pattern)
with open("outputs/wildcard_checks.json", "w", encoding="utf-8") as file:
    json.dump(wildcard_checks, file, ensure_ascii=False, indent=2)

# #اجرای_پرس‌وجوهای_چندواژه‌ای_Wildcard
wildcard_report = []
for item in tolerant.get("wildcard", []):
    query = item["wildcard_query"].strip()
    slots, slot_counts = [], []
    for pattern in query.split():
        if "*" in pattern and "-" in pattern:
            subpatterns = pattern.split("-")
            subslots = []
            for subpattern in subpatterns:
                matches = expand_wildcard(loaded, subpattern, "kgram")
                slot_counts.append(len(matches))
                subslots.append("(" + " OR ".join(matches) + ")" if matches else "(notfound)")
            slots.append("(" + " AND ".join(subslots) + ")")
        elif "*" in pattern:
            matches = expand_wildcard(loaded, pattern, "kgram")
            slot_counts.append(len(matches))
            slots.append("(" + " OR ".join(matches) + ")" if matches else "(notfound)")
        else:
            slots.append(pattern)
    expression = " AND ".join(slots)
    found = boolean_search(loaded, expression)
    results.setdefault("wildcard_and_both", {})[query] = found
    relevant = validation_by_clean_query.get(item["original"].strip(), [])
    wildcard_report.append({
        "query": query, "expanded_terms_per_slot": slot_counts,
        "result_count": len(found), "metrics": evaluate_set(found, relevant)
    })
with open("outputs/wildcard_report.json", "w", encoding="utf-8") as file:
    json.dump(wildcard_report, file, ensure_ascii=False, indent=2)

# #پنج_پرس‌وجوی_سفارشی_با_NOT_و_پرانتز_و_مجاورت
custom_queries = [
    'title:(object AND detection)',
    'abstract:(deep AND neural) AND NOT title:"object detection"',
    'title:(deep OR object) AND NOT abstract:microscopy',
    'title:deep /2 title:networks',
    '(title:object OR title:deep) AND NOT abstract:fluorescent'
]
custom_results = {}
for number, query in enumerate(custom_queries, 1):
    custom_results["custom_" + str(number)] = boolean_search(loaded, query)
results["custom_queries"] = custom_results
with open("outputs/custom_queries.json", "w", encoding="utf-8") as file:
    json.dump(custom_results, file, ensure_ascii=False, indent=2)

# #جدول_پایداری_جست‌وجو_در_برابر_غلط_املایی
robustness_report = []
for item in tolerant.get("misspelled", []):
    original = item["original"].strip()
    noisy = item["noisy_query"].strip()
    fixed = correct_query(loaded, noisy, model=noisy_model)
    relevant = validation_by_clean_query.get(original, [])
    wildcard_item = next((x for x in tolerant.get("wildcard", [])
                          if x["original"].strip() == original), None)
    wildcard_found = results.get("wildcard_and_both", {}).get(
        wildcard_item["wildcard_query"].strip(), []) if wildcard_item else []
    clean_found = results.get("and_both", {}).get(original, [])
    noisy_found = results.get("noisy_and_both", {}).get(noisy, [])
    fixed_found = results.get("corrected_and_both", {}).get(noisy, [])
    robustness_report.append({
        "query": original,
        "clean": {"count": len(clean_found), **evaluate_set(clean_found, relevant)},
        "noisy": {"count": len(noisy_found), **evaluate_set(noisy_found, relevant)},
        "corrected": {"count": len(fixed_found), **evaluate_set(fixed_found, relevant)},
        "wildcard": {"count": len(wildcard_found), **evaluate_set(wildcard_found, relevant)}
    })
with open("outputs/robustness_report.json", "w", encoding="utf-8") as file:
    json.dump(robustness_report, file, ensure_ascii=False, indent=2)

# #ذخیره_نتایج
with open("results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, ensure_ascii=False, indent=2)
with open("outputs/metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, ensure_ascii=False, indent=2)

# #ساخت_گزارش_PDF_اولیه
with PdfPages("report.pdf") as pdf:
    page = plt.figure(figsize=(8.27, 11.69))
    page.text(0.08, 0.94, "ScholarSearch - MIR Practical Assignment 1", fontsize=16)
    page.text(0.08, 0.89, "Data audit", fontsize=13)
    audit_lines = [
        "Input rows: " + str(audit["input_rows"]),
        "Kept documents: " + str(audit["kept_documents"]),
        "Missing abstracts: " + str(audit["missing_abstracts"]),
        "Rows with extra columns: " + str(len(audit["rows_with_extra_data"])),
        "Same-paper duplicates: " + str(len(audit["same_paper_duplicates"])),
        "Conflicting IDs: " + str(len(audit["conflicting_duplicate_ids"])),
        "Vocabulary size: " + str(len(counts)),
        "Heaps fit: k = %.4f, b = %.4f" % (heaps_k, heaps_b)
    ]
    page.text(0.08, 0.84, "\n".join(audit_lines), fontsize=10, va="top")
    page.text(0.08, 0.55, "This report is generated from the current run. Verify all tables and limitations before submission.", fontsize=10)
    pdf.savefig(page)
    plt.close(page)

    page = plt.figure(figsize=(8.27, 11.69))
    page.text(0.08, 0.94, "Preprocessing and index construction", fontsize=15)
    page.text(0.08, 0.88, "Stopword survival and vocabulary comparison are saved in outputs/.", fontsize=10)
    page.text(0.08, 0.82, "SPIMI budget sweep", fontsize=12)
    y = 0.78
    for budget, info in spimi_results.items():
        page.text(0.1, y, budget + ": " + str(info), fontsize=8)
        y -= 0.045
    page.text(0.08, 0.40, "Compression report", fontsize=12)
    page.text(0.1, 0.36, json.dumps(compression, ensure_ascii=False), fontsize=7, wrap=True)
    pdf.savefig(page)
    plt.close(page)

    page = plt.figure(figsize=(8.27, 11.69))
    page.text(0.08, 0.94, "Boolean evaluation", fontsize=15)
    y = 0.89
    for run_name, query_values in metrics.items():
        page.text(0.08, y, run_name, fontsize=10)
        y -= 0.025
        for query, values in query_values.items():
            page.text(0.10, y, query[:70] + " | " + str(values), fontsize=7)
            y -= 0.022
            if y < 0.08:
                break
        if y < 0.08:
            break
    pdf.savefig(page)
    plt.close(page)


print("نتایج در results.json ذخیره شد.")
