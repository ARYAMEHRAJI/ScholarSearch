"""توابع پایه و ساده موتور جست‌وجوی ScholarSearch."""
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict


def load_collection(csv_path):
    """فایل CSV را می‌خواند و برای هر مقاله یک docID می‌سازد."""
    documents = []
    with open(csv_path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            paper_id = (row.get("paperId") or "").strip()
            title = (row.get("title") or "").strip()
            abstract = (row.get("abstract") or "").strip()
            if paper_id == "" or title == "":
                continue
            documents.append({
                "docID": len(documents),
                "paperId": paper_id,
                "title": title,
                "abstract": abstract
            })
    return documents


def normalize(text):
    """حروف را یکدست و کوچک می‌کند."""
    text = unicodedata.normalize("NFKC", str(text or ""))
    return text.casefold()


def tokenize(text):
    """متن را به فهرست کلمات ساده تبدیل می‌کند."""
    return re.findall(r"[a-z0-9]+", normalize(text))


def count_words(documents):
    """تعداد تکرار هر کلمه را در عنوان و چکیده می‌شمارد."""
    counts = Counter()
    for document in documents:
        counts.update(tokenize(document["title"]))
        counts.update(tokenize(document["abstract"]))
    return counts


def build_index(documents):
    """ایندکس مکانی ساده برای عنوان و چکیده می‌سازد."""
    index = {
        "title": defaultdict(lambda: defaultdict(list)),
        "abstract": defaultdict(lambda: defaultdict(list)),
        "paper_ids": {}
    }
    for document in documents:
        doc_id = document["docID"]
        index["paper_ids"][doc_id] = document["paperId"]
        for field in ["title", "abstract"]:
            words = tokenize(document[field])
            for position, word in enumerate(words):
                index[field][word][doc_id].append(position)
    return index


def search_and(index, query):
    """همه کلمات پرس‌وجو باید در عنوان یا چکیده سند باشند."""
    words = tokenize(query)
    if len(words) == 0:
        return []
    answer = None
    for word in words:
        found = set(index["title"].get(word, {}).keys())
        found.update(index["abstract"].get(word, {}).keys())
        if answer is None:
            answer = found
        else:
            answer = answer.intersection(found)
    return [index["paper_ids"][doc_id] for doc_id in sorted(answer)]


def save_json(data, path):
    """ذخیره خروجی با فرمت JSON."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
