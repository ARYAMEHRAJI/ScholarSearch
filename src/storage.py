"""بخش دو و سه: ساخت ایندکس با SPIMI، ذخیره‌ی باینری و بارگذاری تنبل."""
import json
import os
import shutil
import time

from src.compression import encode_postings, decode_postings
from src.spimi import write_blocks, merge_blocks
from src.scholarsearch import preprocess, apply_stopwords, index_term, tokenize

# تنظیماتی که موقع ساخت ایندکس انتخاب شده‌اند و موقع جست‌وجو لازم هستند
SETTINGS = {"stopwords": set(), "use_stemming": True, "codec": "vb"}


# ---------- ساخت ایندکس ----------
def build_index(docs: list, out_dir: str, memory_budget: int) -> None:
    """ایندکس را با SPIMI می‌سازد، ادغام می‌کند، فشرده می‌کند و ذخیره می‌کند."""
    blocks_dir = os.path.join(out_dir, "blocks")
    if os.path.exists(blocks_dir):
        shutil.rmtree(blocks_dir)
    files = write_blocks(docs, blocks_dir, memory_budget, SETTINGS["stopwords"], SETTINGS["use_stemming"])
    index = {"title": {}, "abstract": {}}
    for field in ["title", "abstract"]:
        index[field] = merge_blocks(files[field])
    index["paper_ids"] = []
    for document in docs:
        index["paper_ids"].append(document["paperId"])
    # واژگان سطحی (بدون stemming) برای wildcard و اصلاح املا
    surface_counts = {}
    for document in docs:
        for field in ["title", "abstract"]:
            for word in tokenize(document[field]):
                surface_counts[word] = surface_counts.get(word, 0) + 1
    index["surface_counts"] = surface_counts
    save_index(index, out_dir)
    shutil.rmtree(blocks_dir)
    return files


# ---------- ذخیره‌ی باینری ----------
def save_index(index: dict, directory: str) -> None:
    """دیکشنری فشرده و فایل posting هر فیلد را به صورت باینری ذخیره می‌کند."""
    os.makedirs(directory, exist_ok=True)
    codec = SETTINGS["codec"]
    dictionary = {}
    for field in ["title", "abstract"]:
        dictionary[field] = {}
        with open(os.path.join(directory, field + "_postings.bin"), "wb") as file:
            for term in sorted(index[field]):
                postings = index[field][term]
                data = encode_postings(postings, codec)
                offset = file.tell()
                file.write(data)
                dictionary[field][term] = [len(postings), offset, len(data)]

    # فایل دیکشنری: واژه‌ها به صورت رشته‌ای پشت سر هم با طول هر واژه (dictionary-as-a-string)
    with open(os.path.join(directory, "dictionary.bin"), "wb") as file:
        for field in ["title", "abstract"]:
            terms = sorted(dictionary[field])
            file.write(len(terms).to_bytes(4, "big"))
            for term in terms:
                df, offset, length = dictionary[field][term]
                term_bytes = term.encode("utf-8")
                file.write(len(term_bytes).to_bytes(1, "big"))
                file.write(term_bytes)
                file.write(df.to_bytes(4, "big"))
                file.write(offset.to_bytes(4, "big"))
                file.write(length.to_bytes(4, "big"))

    meta = {
        "codec": codec,
        "use_stemming": SETTINGS["use_stemming"],
        "stopwords": sorted(SETTINGS["stopwords"]),
        "paper_ids": index["paper_ids"],
        "surface_counts": index["surface_counts"],
    }
    with open(os.path.join(directory, "meta.json"), "w", encoding="utf-8") as file:
        json.dump(meta, file)
    # واژگان سطحی (بدون stemming) جدا کنار ایندکس ذخیره می‌شود
    with open(os.path.join(directory, "surface_vocabulary.txt"), "w", encoding="utf-8") as file:
        for word in sorted(index["surface_counts"]):
            file.write(word + "\t" + str(index["surface_counts"][word]) + "\n")


# ---------- ایندکس بارگذاری شده با decode تنبل ----------
class Index:
    """ایندکسی که دیکشنری را در حافظه دارد ولی posting ها را فقط موقع نیاز از دیسک decode می‌کند."""
    def __init__(self, directory):
        self.directory = directory
        with open(os.path.join(directory, "meta.json"), encoding="utf-8") as file:
            meta = json.load(file)
        self.codec = meta["codec"]
        self.use_stemming = meta["use_stemming"]
        self.stopwords = set(meta["stopwords"])
        self.paper_ids = meta["paper_ids"]
        self.surface_counts = meta["surface_counts"]
        self.surface_vocabulary = set(self.surface_counts)
        self.dictionary = {"title": {}, "abstract": {}}
        self.cache = {"title": {}, "abstract": {}}
        self.decoded_count = 0
        self.load_dictionary()
        # ساختارهای wildcard بعداً در صورت نیاز ساخته می‌شوند
        self.permuterm = None
        self.kgram = None

    def load_dictionary(self):
        with open(os.path.join(self.directory, "dictionary.bin"), "rb") as file:
            for field in ["title", "abstract"]:
                count = int.from_bytes(file.read(4), "big")
                for _ in range(count):
                    length = int.from_bytes(file.read(1), "big")
                    term = file.read(length).decode("utf-8")
                    df = int.from_bytes(file.read(4), "big")
                    offset = int.from_bytes(file.read(4), "big")
                    size = int.from_bytes(file.read(4), "big")
                    self.dictionary[field][term] = (df, offset, size)

    def get_postings(self, field, term):
        """posting list یک واژه را فقط همان موقع از دیسک می‌خواند و decode می‌کند."""
        if term in self.cache[field]:
            return self.cache[field][term]
        if term not in self.dictionary[field]:
            return {}
        df, offset, size = self.dictionary[field][term]
        with open(os.path.join(self.directory, field + "_postings.bin"), "rb") as file:
            file.seek(offset)
            data = file.read(size)
        postings = decode_postings(data, df, self.codec)
        self.cache[field][term] = postings
        self.decoded_count += 1
        return postings

    def document_frequency(self, field, term):
        if term not in self.dictionary[field]:
            return 0
        return self.dictionary[field][term][0]


def load_index(index_dir: str) -> Index:
    """ایندکس ذخیره شده را بارگذاری می‌کند."""
    return Index(index_dir)
