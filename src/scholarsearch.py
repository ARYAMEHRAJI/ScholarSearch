# # پیش‌پردازش و جست‌وجوی پایه
# برای سادگی، پیاده‌سازی اصلی در complete.py نگهداری می‌شود.
from .complete import (
    normalize, tokenize, preprocess, load_collection, count_words,
    make_stopword_sets, build_memory_index, build_index as build_spimi_index,
    phrase_search, boolean_search, evaluate_set
)


# # جست‌وجوی AND برای سازگاری با تمرین‌های پایه
def search_and(index, query, field="both"):
    words = [word for word, position in preprocess(query)]
    if not words:
        return []
    fields = ("title", "abstract") if field == "both" else (field,)
    found = None
    for word in words:
        current = set()
        for name in fields:
            current.update(index[name].get(word, {}).keys())
        found = current if found is None else found & current
    return [index["paper_ids"][doc_id] for doc_id in sorted(found)]


# # ساخت ایندکس مرجع یا SPIMI
def build_index(documents, out_dir=None, memory_budget=100000, stopwords=None):
    if out_dir is None:
        return build_memory_index(documents, stopwords)
    return build_spimi_index(documents, out_dir, memory_budget, stopwords)
