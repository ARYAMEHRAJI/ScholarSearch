"""بخش دو: ساخت ایندکس مکانی با SPIMI روی دیسک و ادغام k-way (کتاب IIR شکل 4.4)."""
import heapq
import json
import os
from collections import defaultdict

from src.scholarsearch import preprocess, apply_stopwords, index_term


# ---------- لیست posting که مثل آرایه‌ی دوبرابرشونده بزرگ می‌شود ----------
class DoublingList:
    """لیستی که ظرفیتش هر بار دو برابر می‌شود."""
    def __init__(self):
        self.items = []
        self.capacity = 1

    def append(self, value):
        if len(self.items) == self.capacity:
            self.capacity = self.capacity * 2
        self.items.append(value)


# ---------- نوشتن بلوک‌ها روی دیسک ----------
def write_blocks(documents, folder, memory_budget, stopwords, use_stemming):
    """برای عنوان و چکیده بلوک‌های جدا می‌سازد و وقتی بودجه پر شد بلوک را روی دیسک می‌نویسد."""
    os.makedirs(folder, exist_ok=True)
    all_files = {"title": [], "abstract": []}
    for field in ["title", "abstract"]:
        block = {}
        postings_in_memory = 0
        number = 0
        for document in documents:
            tokens = apply_stopwords(preprocess(document[field]), stopwords)
            for word, position in tokens:
                term = index_term(word, use_stemming)
                if term not in block:
                    block[term] = {}
                doc_id = document["docID"]
                if doc_id not in block[term]:
                    block[term][doc_id] = DoublingList()
                    postings_in_memory += 1
                block[term][doc_id].append(position)
                # وقتی بودجه پر شد بلوک روی دیسک نوشته می‌شود
                if postings_in_memory >= memory_budget:
                    path = save_block(block, folder, field, number)
                    all_files[field].append(path)
                    number += 1
                    block = {}
                    postings_in_memory = 0
        if postings_in_memory > 0:
            path = save_block(block, folder, field, number)
            all_files[field].append(path)
    return all_files


def save_block(block, folder, field, number):
    """یک بلوک را مرتب شده و خط به خط در فایل می‌نویسد."""
    path = os.path.join(folder, field + "_" + str(number) + ".jsonl")
    with open(path, "w", encoding="utf-8") as output:
        for term in sorted(block):
            posting = []
            for doc_id in sorted(block[term]):
                posting.append([doc_id, sorted(block[term][doc_id].items)])
            output.write(json.dumps([term, posting]) + "\n")
    return path


# ---------- خواندن بلوک با بافر ثابت ----------
class BlockReader:
    """فایل بلوک را خط به خط با بافر ثابت می‌خواند و هیچ وقت کل فایل را یکجا نمی‌خواند."""
    def __init__(self, path, buffer_size=4096):
        self.file = open(path, "r", encoding="utf-8", buffering=buffer_size)

    def next_line(self):
        line = self.file.readline()
        if not line:
            self.file.close()
            return None
        term, posting = json.loads(line)
        return term, posting


# ---------- ادغام k-way با heapq ----------
# ادغام چندطرفه با heap (کتاب IIR بخش 4.3)
def merge_blocks(file_names, buffer_size=4096):
    """همه‌ی بلوک‌های یک فیلد را در یک گذر با heap ادغام می‌کند."""
    readers = []
    heap = []
    for number, path in enumerate(file_names):
        reader = BlockReader(path, buffer_size)
        readers.append(reader)
        item = reader.next_line()
        if item is not None:
            heapq.heappush(heap, (item[0], number, item[1]))

    merged = {}
    while heap:
        term, number, posting = heapq.heappop(heap)
        if term not in merged:
            merged[term] = {}
        for doc_id, positions in posting:
            if doc_id not in merged[term]:
                merged[term][doc_id] = []
            merged[term][doc_id].extend(positions)
        item = readers[number].next_line()
        if item is not None:
            heapq.heappush(heap, (item[0], number, item[1]))

    for term in merged:
        for doc_id in merged[term]:
            merged[term][doc_id].sort()
    return merged


# ---------- ایندکس مرجع در حافظه برای کنترل درستی ----------
def reference_index(documents, stopwords, use_stemming):
    """ایندکس ساده در حافظه که فقط برای مقایسه ساخته می‌شود."""
    index = {"title": defaultdict(dict), "abstract": defaultdict(dict)}
    for document in documents:
        for field in ["title", "abstract"]:
            tokens = apply_stopwords(preprocess(document[field]), stopwords)
            for word, position in tokens:
                term = index_term(word, use_stemming)
                posting = index[field][term]
                if document["docID"] not in posting:
                    posting[document["docID"]] = []
                posting[document["docID"]].append(position)
    result = {"title": {}, "abstract": {}}
    for field in ["title", "abstract"]:
        for term in index[field]:
            result[field][term] = dict(index[field][term])
    return result


def same_index(first, second):
    """بررسی می‌کند دو ایندکس واژه به واژه و posting به posting یکی باشند."""
    if set(first) != set(second):
        return False
    for term in first:
        if first[term] != second[term]:
            return False
    return True
