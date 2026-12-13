"""ساخت بلوک‌های ساده شبیه SPIMI و ادغام آن‌ها."""
import json
import os
from collections import defaultdict
from src.scholarsearch import tokenize


def write_blocks(documents, folder, max_postings=10000):
    """بلوک‌های کوچک JSON می‌سازد تا ایندکس یک‌جا در حافظه نماند."""
    os.makedirs(folder, exist_ok=True)
    files = []
    block = defaultdict(lambda: defaultdict(list))
    count = 0
    block_number = 0

    def save_block():
        nonlocal block, count, block_number
        if count == 0:
            return
        path = os.path.join(folder, "block_" + str(block_number) + ".json")
        ready = {}
        for word in sorted(block):
            ready[word] = {str(doc): positions for doc, positions in block[word].items()}
        with open(path, "w", encoding="utf-8") as file:
            json.dump(ready, file)
        files.append(path)
        block = defaultdict(lambda: defaultdict(list))
        count = 0
        block_number += 1

    for document in documents:
        for field in ["title", "abstract"]:
            for position, word in enumerate(tokenize(document[field])):
                block[word][document["docID"]].append(position)
                count += 1
                if count >= max_postings:
                    save_block()
    save_block()
    return files


def merge_blocks(file_names):
    """بلوک‌ها را در یک دیکشنری ادغام می‌کند."""
    index = defaultdict(dict)
    for path in file_names:
        with open(path, encoding="utf-8") as file:
            block = json.load(file)
        for word, posting in block.items():
            for doc_id, positions in posting.items():
                doc_id = int(doc_id)
                if doc_id not in index[word]:
                    index[word][doc_id] = []
                index[word][doc_id].extend(positions)
    for word in index:
        for doc_id in index[word]:
            index[word][doc_id].sort()
    return dict(index)
