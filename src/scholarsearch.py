"""بخش صفر و یک: خواندن و تمیز کردن داده، پیش‌پردازش متن و سیاست‌های stopword."""
import csv
import re
import unicodedata
from collections import Counter

# دانه ثابت برای همه کارهای تصادفی پروژه
SEED = 42

# این شش ردیف با چشم بررسی شدند: عنوان آن‌ها ویرگول داشته و بدون گیومه ذخیره شده،
# برای همین ادامه‌ی عنوان به ستون چکیده رفته و چکیده (که خالی بوده) حذف شده است.
MISPARSED_TITLE_IDS = {
    "ec69c4466955858e0a8607b7a58d940f1f77d55d",
    "dfb21953d40b5282c9e47650f8b2aad71a7b921f",
    "a595e1947ee5f4e6c7d37ae05abbb895e47aed9e",
    "a14e549d58d595ef1b85e1e7304047813f319db0",
    "153d2bd362586070be934410628e58dc5696575c",
    "cfc76361cbbb7ff159c2249deea01a3233494518",
}

# اطلاعات مربوط به تمیز کردن داده که در گزارش استفاده می‌شود
AUDIT = {}


# ---------- بخش صفر: خواندن و تمیز کردن داده ----------
def load_collection(csv_path: str) -> list:
    """فایل CSV را می‌خواند، ردیف‌های خراب و تکراری را درست می‌کند و لیست مقاله‌ها را برمی‌گرداند."""
    with open(csv_path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    rows = rows[1:]
    AUDIT.clear()
    AUDIT["raw_rows"] = len(rows)
    AUDIT["rows_with_extra_columns"] = 0
    AUDIT["repaired_titles"] = []
    AUDIT["extra_columns_ignored"] = 0
    AUDIT["truncated_abstracts"] = []

    papers = []
    for row in rows:
        paper_id = row[0].strip()
        title = row[1].strip()
        abstract = row[2].strip()
        extra = [value for value in row[3:] if value.strip()]
        if extra:
            AUDIT["rows_with_extra_columns"] += 1
            if paper_id in MISPARSED_TITLE_IDS:
                # ادامه‌ی عنوان را با ویرگول به اول عنوان می‌چسبانیم
                fixed_title = title + ", " + abstract
                AUDIT["repaired_titles"].append((title, fixed_title))
                title = fixed_title
                abstract = ""
            else:
                # ستون‌های اضافه لیست شناسه‌ی مقاله‌های دیگر هستند و به جست‌وجو ربطی ندارند
                AUDIT["extra_columns_ignored"] += 1
                # اگر چکیده بدون گیومه بوده و ویرگول داشته، از محل ویرگول بریده شده است
                if abstract and not abstract.endswith((".", "!", "?")):
                    AUDIT["truncated_abstracts"].append(paper_id)
        papers.append({"paperId": paper_id, "title": title, "abstract": abstract})

    # ---------- شناسه‌های تکراری ----------
    documents = []
    first_seen = {}
    AUDIT["same_paper_twice"] = []
    AUDIT["shared_id_different_papers"] = []
    for paper in papers:
        pid = paper["paperId"]
        if pid in first_seen:
            old = first_seen[pid]
            same_title = old["title"].casefold() == paper["title"].casefold()
            if same_title:
                # یک مقاله دو بار آمده: فقط نسخه‌ی اول را نگه می‌داریم
                AUDIT["same_paper_twice"].append(pid)
                if len(paper["abstract"]) > len(old["abstract"]):
                    old["abstract"] = paper["abstract"]
                continue
            else:
                # دو مقاله‌ی متفاوت یک شناسه دارند: هر دو را نگه می‌داریم
                AUDIT["shared_id_different_papers"].append(pid)
        else:
            first_seen[pid] = paper
        documents.append(paper)

    # ---------- شماره‌ی داخلی سند ----------
    for number, document in enumerate(documents):
        document["docID"] = number

    AUDIT["documents"] = len(documents)
    AUDIT["empty_abstracts"] = sum(1 for d in documents if not d["abstract"])
    return documents


def load_validation(path):
    """فایل validation را می‌خواند و فاصله‌ی اضافه در کلیدها را حذف می‌کند."""
    import json
    with open(path, encoding="utf-8") as file:
        raw = json.load(file)
    clean = {}
    for query, relevant in raw.items():
        clean[query.strip()] = relevant
    return clean


# ---------- بخش یک: نرمال‌سازی و توکن‌سازی ----------
def normalize(text):
    """یونیکد را یکسان می‌کند، حروف را کوچک می‌کند و آپاستروف را حذف می‌کند."""
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = text.casefold()
    text = text.replace("'", "").replace("’", "")
    return text


def tokenize(text):
    """توکن‌ساز با عبارت منظم؛ خط تیره کلمه‌ها را جدا می‌کند."""
    return re.findall(r"[a-z0-9]+", normalize(text))


def preprocess(text: str) -> list:
    """لیست (واژه، موقعیت) برمی‌گرداند؛ موقعیت از صفر و قبل از حذف stopword شمرده می‌شود."""
    tokens = tokenize(text)
    result = []
    for position, word in enumerate(tokens):
        result.append((word, position))
    return result


def surface_tokens(text):
    """واژه‌های سطحی (بدون stemming) برای wildcard و اصلاح املا."""
    return tokenize(text)


# ---------- فراوانی واژه‌ها در کل مجموعه ----------
def count_words(documents):
    """فراوانی هر واژه در عنوان و چکیده با هم."""
    counts = Counter()
    for document in documents:
        counts.update(tokenize(document["title"]))
        counts.update(tokenize(document["abstract"]))
    return counts


# ---------- چهار سیاست stopword ----------
def download_nltk_data():
    """اگر داده‌های NLTK روی سیستم نباشند آن‌ها را دانلود می‌کند."""
    import nltk
    for name in ["stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find("corpora/" + name)
        except LookupError:
            nltk.download(name, quiet=True)


def make_stopword_sets(documents):
    """چهار سیاست S0 تا S3 را می‌سازد."""
    download_nltk_data()
    from nltk.corpus import stopwords
    counts = count_words(documents)
    s1 = set()
    for word, count in counts.most_common(30):
        s1.add(word)
    s2 = set()
    for word, count in counts.items():
        if count > 1000:
            s2.add(word)
    s3 = set(stopwords.words("english"))
    policies = {"S0": set(), "S1": s1, "S2": s2, "S3": s3}
    return policies, counts


def apply_stopwords(tokens, stopwords):
    """stopword ها را حذف می‌کند ولی موقعیت اصلی واژه‌های باقی‌مانده عوض نمی‌شود."""
    result = []
    for word, position in tokens:
        if word not in stopwords:
            result.append((word, position))
    return result


# ---------- stemming و lemmatization با NLTK ----------
PORTER = None
LEMMATIZER = None


def stem_word(word):
    """ریشه‌یابی با Porter stemmer از NLTK."""
    global PORTER
    if PORTER is None:
        download_nltk_data()
        from nltk.stem import PorterStemmer
        PORTER = PorterStemmer()
    return PORTER.stem(word)


def lemma_word(word):
    """lemmatization با WordNet از NLTK (هم حالت اسم و هم فعل امتحان می‌شود و کوتاه‌تر انتخاب می‌شود)."""
    global LEMMATIZER
    if LEMMATIZER is None:
        download_nltk_data()
        from nltk.stem import WordNetLemmatizer
        LEMMATIZER = WordNetLemmatizer()
    noun = LEMMATIZER.lemmatize(word, "n")
    verb = LEMMATIZER.lemmatize(word, "v")
    if len(verb) < len(noun):
        return verb
    return noun


def index_term(word, use_stemming=True):
    """واژه‌ای که در ایندکس ذخیره می‌شود."""
    if use_stemming:
        return stem_word(word)
    return word
