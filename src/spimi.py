"""ساخت بلوک‌های دیسکی و ادغام مرتب‌شده با heapq."""
import json, os, heapq
from collections import defaultdict
from src.scholarsearch import preprocess, apply_stopwords

def write_blocks(documents, folder, max_postings=20000, stopwords=None):
    """برای عنوان و چکیده بلوک‌های جداگانه می‌سازد."""
    os.makedirs(folder, exist_ok=True)
    all_files = []
    for field in ["title", "abstract"]:
        block = defaultdict(lambda: defaultdict(list))
        count, number = 0, 0
        files = []
        def save_block():
            nonlocal block, count, number
            if count == 0:
                return
            path = os.path.join(folder, field + "_" + str(number) + ".jsonl")
            with open(path, "w", encoding="utf-8") as output:
                for word in sorted(block):
                    posting = {str(doc): positions for doc, positions in sorted(block[word].items())}
                    output.write(json.dumps([word, posting]) + "\n")
            files.append(path)
            block = defaultdict(lambda: defaultdict(list))
            count, number = 0, number + 1
        for document in documents:
            tokens = apply_stopwords(preprocess(document[field]), stopwords or set())
            for word, position in tokens:
                block[word][document["docID"]].append(position)
                count += 1
                if count >= max_postings:
                    save_block()
        save_block()
        all_files.extend(files)
    return all_files

def merge_one_field(file_names, buffer_size=65536):
    """ادغام k-way؛ هر فایل خط‌به‌خط و بافر ثابت خوانده می‌شود."""
    files, heap = [], []
    for file_number, path in enumerate(file_names):
        file = open(path, "r", encoding="utf-8", buffering=buffer_size)
        files.append(file)
        line = file.readline()
        if line:
            word, posting = json.loads(line)
            heapq.heappush(heap, (word, file_number, posting))
    merged = {}
    while heap:
        word, file_number, posting = heapq.heappop(heap)
        if word not in merged:
            merged[word] = {}
        for doc_id, positions in posting.items():
            merged[word].setdefault(int(doc_id), []).extend(positions)
        line = files[file_number].readline()
        if line:
            next_word, next_posting = json.loads(line)
            heapq.heappush(heap, (next_word, file_number, next_posting))
    for file in files:
        file.close()
    for word in merged:
        for doc_id in merged[word]:
            merged[word][doc_id].sort()
    return merged

def merge_blocks(file_names):
    """فایل‌های عنوان و چکیده را جداگانه ادغام می‌کند."""
    answer = {"title": {}, "abstract": {}}
    for field in ["title", "abstract"]:
        selected = [path for path in file_names if os.path.basename(path).startswith(field + "_")]
        answer[field] = merge_one_field(selected)
    return answer
