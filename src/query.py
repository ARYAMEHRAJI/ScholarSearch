"""بخش چهار: parser بازگشتی پرس‌وجو و جست‌وجوی Boolean، عبارتی، نزدیکی و فیلدی."""
import re

from src.scholarsearch import preprocess, index_term


# ---------- عملگرهای ساده روی مجموعه‌ی سندها ----------
def intersect(first, second):
    """اشتراک دو لیست مرتب از docID ها (کتاب IIR شکل 1.6)."""
    result = []
    i, j = 0, 0
    while i < len(first) and j < len(second):
        if first[i] == second[j]:
            result.append(first[i])
            i += 1
            j += 1
        elif first[i] < second[j]:
            i += 1
        else:
            j += 1
    return result


def union(first, second):
    """اجتماع دو لیست مرتب."""
    return sorted(set(first) | set(second))


def difference(first, second):
    """سندهایی که در اولی هستند ولی در دومی نیستند."""
    return sorted(set(first) - set(second))


# ---------- گرفتن posting یک واژه از ایندکس ----------
def term_postings(index, field, word):
    """posting یک واژه (سطحی) را بعد از تبدیل به واژه‌ی ایندکس برمی‌گرداند."""
    term = index_term(word, index.use_stemming)
    return index.get_postings(field, term)


def fields_for(field):
    if field == "both":
        return ["title", "abstract"]
    return [field]


# ---------- جست‌وجوی یک واژه ----------
def term_docs(index, word, field):
    result = set()
    for f in fields_for(field):
        result.update(term_postings(index, f, word).keys())
    return sorted(result)


# ---------- جست‌وجوی عبارتی با الگوریتم اشتراک مکانی (کتاب IIR شکل 2.12) ----------
def phrase_docs_in_field(index, words, field, gaps):
    """سندهایی که واژه‌ها در آن‌ها با فاصله‌ی مشخص آمده‌اند.
    gaps[i] فاصله‌ی لازم بین واژه‌ی i و واژه‌ی i+1 در عبارت است."""
    postings = []
    for word in words:
        postings.append(term_postings(index, field, word))
    # شروع از سندهایی که همه‌ی واژه‌ها را دارند
    docs = set(postings[0])
    for p in postings[1:]:
        docs = docs & set(p)
    result = []
    for doc_id in sorted(docs):
        # موقعیت‌های ممکن برای واژه‌ی اول
        current = postings[0][doc_id]
        for i in range(1, len(words)):
            next_positions = set(postings[i][doc_id])
            matched = []
            for position in current:
                if position + gaps[i - 1] in next_positions:
                    matched.append(position + gaps[i - 1])
            current = matched
            if not current:
                break
        if current:
            result.append(doc_id)
    return result


def phrase_docs(index, words_with_positions, field):
    """عبارت را در فیلد یا فیلدهای خواسته شده جست‌وجو می‌کند؛ عبارت هیچ وقت از مرز عنوان و چکیده رد نمی‌شود."""
    # stopword ها حذف می‌شوند ولی موقعیت اصلی آن‌ها می‌ماند تا فاصله درست حساب شود
    kept = []
    for word, position in words_with_positions:
        if word not in index.stopwords:
            kept.append((word, position))
    if not kept:
        return []
    words = [word for word, position in kept]
    gaps = []
    for i in range(1, len(kept)):
        gaps.append(kept[i][1] - kept[i - 1][1])
    result = set()
    for f in fields_for(field):
        result.update(phrase_docs_in_field(index, words, f, gaps))
    return sorted(result)


# ---------- جست‌وجوی نزدیکی term1 /k term2 ----------
# جست‌وجوی نزدیکی با موقعیت‌ها (کتاب IIR بخش 2.4.2)
def proximity_docs_in_field(index, first, second, k, field):
    p1 = term_postings(index, field, first)
    p2 = term_postings(index, field, second)
    result = []
    for doc_id in sorted(set(p1) & set(p2)):
        found = False
        for x in p1[doc_id]:
            for y in p2[doc_id]:
                # دو واژه حداکثر k موقعیت فاصله دارند، در هر ترتیبی
                if x != y and abs(x - y) <= k:
                    found = True
        if found:
            result.append(doc_id)
    return result


def proximity_docs(index, first, second, k, field):
    result = set()
    for f in fields_for(field):
        result.update(proximity_docs_in_field(index, first, second, k, f))
    return sorted(result)


# ---------- توکن‌ساز پرس‌وجو ----------
def query_tokens(query):
    """پرس‌وجو را به توکن تقسیم می‌کند و عملگرها، گیومه، پرانتز و /k را جدا نگه می‌دارد."""
    pattern = r'"[^"]*"|\(|\)|/[0-9]+|(?:title:|abstract:)?[^\s()"]+'
    return re.findall(pattern, query)


# ---------- parser بازگشتی ----------
# گرامر:
#   or_expr  -> and_expr (OR and_expr)*
#   and_expr -> not_expr ((AND) not_expr)*      با AND ضمنی بین دو عملوند پشت سر هم
#   not_expr -> NOT not_expr | atom
#   atom     -> term | phrase | proximity | ( or_expr ) | field:atom
class Parser:
    def __init__(self, index, tokens):
        self.index = index
        self.tokens = tokens
        self.position = 0
        self.all_docs = list(range(len(index.paper_ids)))

    def peek(self):
        if self.position < len(self.tokens):
            return self.tokens[self.position]
        return None

    def take(self):
        token = self.peek()
        self.position += 1
        return token

    def parse_or(self, field):
        result = self.parse_and(field)
        while self.peek() == "OR":
            self.take()
            right = self.parse_and(field)
            # اگر یک طرف فقط stopword بوده، نادیده گرفته می‌شود
            if result is None:
                result = right
            elif right is not None:
                result = union(result, right)
        return result

    def parse_and(self, field):
        result = self.parse_not(field)
        while self.peek() is not None and self.peek() not in ("OR", ")"):
            if self.peek() == "AND":
                self.take()
            right = self.parse_not(field)
            if result is None:
                result = right
            elif right is not None:
                result = intersect(result, right)
        return result

    def parse_not(self, field):
        if self.peek() == "NOT":
            self.take()
            inner = self.parse_not(field)
            if inner is None:
                return None
            return difference(self.all_docs, inner)
        return self.parse_atom(field)

    def parse_atom(self, field):
        token = self.take()
        if token is None:
            return []
        # پیشوند فیلد به تنهایی، مثل title:( ... ) یا title:"..."
        if token in ("title:", "abstract:"):
            return self.parse_atom(token[:-1])
        # پیشوند فیلد چسبیده به پرانتز، مثل title:( ... )
        if token in ("title:(", "abstract:("):
            field = token.split(":")[0]
            result = self.parse_or(field)
            if self.peek() == ")":
                self.take()
            return result
        if token.startswith("title:"):
            field = "title"
            token = token[6:]
        elif token.startswith("abstract:"):
            field = "abstract"
            token = token[9:]

        if token == "(":
            result = self.parse_or(field)
            if self.peek() == ")":
                self.take()
            return result

        if token.startswith('"'):
            words = preprocess(token[1:-1])
            return phrase_docs(self.index, words, field)

        # نزدیکی: term1 /k term2
        if self.peek() is not None and re.fullmatch(r"/[0-9]+", self.peek()):
            k = int(self.take()[1:])
            second = self.take()
            first_words = [w for w, p in preprocess(token)]
            second_words = [w for w, p in preprocess(second)]
            if not first_words or not second_words:
                return []
            return proximity_docs(self.index, first_words[-1], second_words[0], k, field)

        # یک واژه‌ی ساده؛ اگر خط تیره داشته باشد مثل عبارت در نظر گرفته می‌شود
        words = preprocess(token)
        if len(words) == 0:
            return []
        if len(words) == 1:
            word = words[0][0]
            if word in self.index.stopwords:
                # stopword ایندکس نشده و در AND و OR نادیده گرفته می‌شود
                return None
            return term_docs(self.index, word, field)
        return phrase_docs(self.index, words, field)


def search(index, query):
    """پرس‌وجو را اجرا می‌کند و لیست docID مرتب برمی‌گرداند."""
    tokens = query_tokens(query)
    if not tokens:
        return []
    parser = Parser(index, tokens)
    result = parser.parse_or("both")
    if result is None:
        return []
    return result


def boolean_search(index, query: str) -> list:
    """پرس‌وجو را اجرا می‌کند و paperId ها را به ترتیب docID برمی‌گرداند."""
    doc_ids = search(index, query)
    result = []
    for doc_id in doc_ids:
        paper_id = index.paper_ids[doc_id]
        if paper_id not in result:
            result.append(paper_id)
    return result
