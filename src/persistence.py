"""# ذخیره‌سازی و فشرده‌سازی ایندکس
# قالب باینری ساده برای ذخیره gapهای شناسه و موقعیت."""

import json
import os
import struct
import time
from collections import defaultdict
from src.compression import vb_encode_number, vb_decode, gamma_encode_number, gamma_decode, to_gaps
from src.spimi import write_blocks, merge_blocks
from src.scholarsearch import preprocess, apply_stopwords


# هشتگ: #کدگذاری_گاما
def gamma_encode_numbers(numbers):
    bits = "".join(gamma_encode_number(number) for number in numbers)
    padding = (8 - len(bits) % 8) % 8
    bits += "0" * padding
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)), padding


def gamma_decode_numbers(data, padding=0):
    bits = "".join(format(byte, "08b") for byte in data)
    if padding:
        bits = bits[:-padding]
    return gamma_decode(bits)


# هشتگ: #فشرده‌سازی_لیست_وارون
def encode_posting_list(postings, codec="vb"):
    numbers = []
    previous_doc = 0
    for doc_id in sorted(postings):
        numbers.append(doc_id - previous_doc)
        previous_doc = doc_id
        positions = sorted(postings[doc_id])
        position_gaps = to_gaps(positions)
        numbers.extend(gap + 1 for gap in position_gaps)

    if codec == "vb":
        output = b"".join(vb_encode_number(number) for number in numbers)
        return output, {"count": len(numbers), "codec": codec}
    if codec == "gamma":
        output, padding = gamma_encode_numbers(numbers)
        return output, {"count": len(numbers), "padding": padding, "codec": codec}
    raise ValueError("codec باید vb یا gamma باشد")


def decode_posting_list(data, metadata, doc_frequency, codec="vb"):
    if codec == "vb":
        numbers = vb_decode(data)
    else:
        numbers = gamma_decode_numbers(data, metadata.get("padding", 0))
    result = {}
    position = 0
    previous_doc = 0
    for _ in range(doc_frequency):
        doc_id = previous_doc + numbers[position]
        previous_doc = doc_id
        position += 1
        # تعداد موقعیت‌ها در قالب ذخیره‌سازی همراه هر سند می‌آید.
        frequency = numbers[position]
        position += 1
        positions = []
        previous_position = 0
        for _ in range(frequency):
            gap = numbers[position] - 1
            position += 1
            previous_position += gap
            positions.append(previous_position)
        result[doc_id] = positions
    return result


# هشتگ: #ذخیره_باینری_ایندکس
def save_index(index, directory, codec="vb"):
    os.makedirs(directory, exist_ok=True)
    dictionary = {}
    for field in ("title", "abstract"):
        path = os.path.join(directory, field + ".postings")
        offset = 0
        with open(path, "wb") as output:
            for term in sorted(index[field]):
                postings = index[field][term]
                # هر سند: gap شناسه، تعداد موقعیت‌ها، gap موقعیت‌ها
                numbers = []
                previous_doc = 0
                for doc_id in sorted(postings):
                    positions = sorted(postings[doc_id])
                    numbers.append(doc_id - previous_doc)
                    previous_doc = doc_id
                    numbers.append(len(positions))
                    numbers.extend(gap + 1 for gap in to_gaps(positions))
                if codec == "vb":
                    data = b"".join(vb_encode_number(number) for number in numbers)
                    padding = 0
                else:
                    data, padding = gamma_encode_numbers(numbers)
                output.write(data)
                dictionary[field + ":" + term] = {
                    "field": field, "offset": offset, "length": len(data),
                    "df": len(postings), "count": len(numbers),
                    "codec": codec, "padding": padding
                }
                offset += len(data)
    with open(os.path.join(directory, "dictionary.json"), "w", encoding="utf-8") as file:
        json.dump(dictionary, file, ensure_ascii=False)
    with open(os.path.join(directory, "paper_ids.json"), "w", encoding="utf-8") as file:
        json.dump({str(key): value for key, value in index["paper_ids"].items()}, file)


class LazyIndex:
    def __init__(self, directory):
        self.directory = directory
        with open(os.path.join(directory, "dictionary.json"), encoding="utf-8") as file:
            self.dictionary = json.load(file)
        with open(os.path.join(directory, "paper_ids.json"), encoding="utf-8") as file:
            self.paper_ids = {int(key): value for key, value in json.load(file).items()}
        self.files = {
            field: open(os.path.join(directory, field + ".postings"), "rb")
            for field in ("title", "abstract")
        }
        self.cache = {}

    def get_postings(self, field, term):
        key = field + ":" + term
        if key not in self.dictionary:
            return {}
        if key not in self.cache:
            item = self.dictionary[key]
            file = self.files[field]
            file.seek(item["offset"])
            data = file.read(item["length"])
            if item["codec"] == "vb":
                numbers = vb_decode(data)
            else:
                numbers = gamma_decode_numbers(data, item.get("padding", 0))
            postings = {}
            pos = 0
            previous_doc = 0
            for _ in range(item["df"]):
                doc_id = previous_doc + numbers[pos]
                previous_doc = doc_id
                pos += 1
                frequency = numbers[pos]
                pos += 1
                positions = []
                previous_position = 0
                for _ in range(frequency):
                    previous_position += numbers[pos] - 1
                    positions.append(previous_position)
                    pos += 1
                postings[doc_id] = positions
            self.cache[key] = postings
        return self.cache[key]

    def close(self):
        for file in self.files.values():
            file.close()


# هشتگ: #چیدمان_دیکشنری
def dictionary_layout_sizes(vocabulary, block_size=4):
    words = sorted(vocabulary)
    fixed = sum(20 + 4 + 4 for word in words)
    plain = sum(len(word.encode("utf-8")) for word in words) + 4 * len(words)
    blocked = 0
    front = 0
    for start in range(0, len(words), block_size):
        block = words[start:start + block_size]
        blocked += len(block[0].encode("utf-8")) + 4
        previous = block[0]
        front += len(previous.encode("utf-8")) + 4
        for word in block[1:]:
            common = 0
            while common < min(len(previous), len(word)) and previous[common] == word[common]:
                common += 1
            suffix = word[common:]
            blocked += len(word.encode("utf-8")) + 4
            front += 1 + len(suffix.encode("utf-8"))
            previous = word
    return {
        "fixed_width": fixed, "dictionary_string": plain,
        "blocked_k" + str(block_size): blocked,
        "front_coding_k" + str(block_size): front
    }


# هشتگ: #اجرای_الگوریتم_SPIMI
def build_index(documents, output_directory, memory_budget=20000, stopwords=None):
    start = time.perf_counter()
    block_dir = os.path.join(output_directory, "blocks")
    files = write_blocks(documents, block_dir, memory_budget, stopwords)
    built = time.perf_counter()
    merged = merge_blocks(files)
    merged_at = time.perf_counter()
    reference = {
        "title": defaultdict(lambda: defaultdict(list)),
        "abstract": defaultdict(lambda: defaultdict(list))
    }
    for document in documents:
        for field in ("title", "abstract"):
            tokens = apply_stopwords(preprocess(document[field]), stopwords or set())
            for word, position in tokens:
                reference[field][word][document["docID"]].append(position)
    same = True
    for field in ("title", "abstract"):
        simple = {word: {doc: sorted(pos) for doc, pos in posting.items()}
                  for word, posting in reference[field].items()}
        if simple != merged[field]:
            same = False
    merged["paper_ids"] = {document["docID"]: document["paperId"] for document in documents}
    save_index(merged, output_directory)
    return {
        "blocks": len(files), "block_bytes": sum(os.path.getsize(path) for path in files),
        "build_seconds": built - start, "merge_seconds": merged_at - built,
        "matches_reference": same, "index": merged
    }


def load_index(index_directory):
    return LazyIndex(index_directory)
