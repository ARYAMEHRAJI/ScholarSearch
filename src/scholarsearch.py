"""توابع پایه ScholarSearch با دستورهای ساده پایتون."""
import csv, json, re, unicodedata
from collections import Counter, defaultdict

def normalize(text):
    """یکسان‌سازی یونیکد و کوچک‌کردن حروف."""
    return unicodedata.normalize("NFKC", str(text or "")).casefold().replace("’", "'")

def tokenize(text):
    """کلمات و عددها را جدا می‌کند؛ خط تیره جداکننده است."""
    return re.findall(r"[a-z0-9]+", normalize(text))

def preprocess(text):
    """فهرست (واژه، موقعیت) می‌دهد؛ موقعیت قبل از حذف stopword است."""
    return [(word, position) for position, word in enumerate(tokenize(text))]

def load_collection(csv_path):
    """CSV را می‌خواند و docID متراکم می‌سازد."""
    documents, seen = [], {}
    with open(csv_path, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            paper_id = (row.get("paperId") or "").strip()
            title = (row.get("title") or "").strip()
            abstract = (row.get("abstract") or "").strip()
            if not paper_id or not title:
                continue
            if paper_id in seen and seen[paper_id]["title"].casefold() == title.casefold():
                old = seen[paper_id]
                if len(abstract) > len(old["abstract"]):
                    old["abstract"] = abstract
                continue
            document = {"docID": len(documents), "paperId": paper_id, "title": title, "abstract": abstract}
            documents.append(document)
            if paper_id not in seen:
                seen[paper_id] = document
    return documents

def count_words(documents):
    """فراوانی کل واژه‌ها در عنوان و چکیده."""
    counts = Counter()
    for document in documents:
        counts.update(tokenize(document["title"]))
        counts.update(tokenize(document["abstract"]))
    return counts

def make_stopword_sets(documents, english_stopwords=None):
    """چهار سیاست S0 تا S3."""
    counts = count_words(documents)
    s1 = set(word for word, count in counts.most_common(30))
    s2 = set(word for word, count in counts.items() if count > 1000)
    return {"S0": set(), "S1": s1, "S2": s2, "S3": set(english_stopwords or [])}, counts

def apply_stopwords(tokens, stopwords):
    """حذف stopword بدون تغییر موقعیت اصلی واژه‌ها."""
    return [(word, position) for word, position in tokens if word not in stopwords]

def build_index(documents, stopwords=None):
    """ساخت ایندکس مکانی جداگانه برای عنوان و چکیده."""
    stopwords = stopwords or set()
    index = {"title": defaultdict(lambda: defaultdict(list)), "abstract": defaultdict(lambda: defaultdict(list)), "paper_ids": {}, "surface": set()}
    for document in documents:
        doc_id = document["docID"]
        index["paper_ids"][doc_id] = document["paperId"]
        for field in ["title", "abstract"]:
            tokens = preprocess(document[field])
            index["surface"].update(word for word, position in tokens)
            for word, position in apply_stopwords(tokens, stopwords):
                index[field][word][doc_id].append(position)
    return index

def search_and(index, query, field="both"):
    """جست‌وجوی AND پایه در یک فیلد یا هر دو فیلد."""
    words = [word for word, position in preprocess(query)]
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

def save_json(data, path):
    """ذخیره JSON خوانا."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
