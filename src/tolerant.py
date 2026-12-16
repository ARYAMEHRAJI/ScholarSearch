"""بخش پنج: جست‌وجوی wildcard با permuterm و k-gram و اصلاح غلط املایی با noisy channel."""
import bisect
import math
import random
import re
from collections import defaultdict

from src.scholarsearch import SEED, normalize, preprocess, index_term


# ==================== Permuterm ====================
def build_permuterm(vocabulary):
    """همه‌ی چرخش‌های واژه با $ را می‌سازد و مرتب می‌کند."""
    rotations = []
    for word in vocabulary:
        marked = word + "$"
        for i in range(len(marked)):
            rotations.append((marked[i:] + marked[:i], word))
    rotations.sort()
    return rotations


def permuterm_prefix(rotations, prefix):
    """با جست‌وجوی دودویی چرخش‌هایی را پیدا می‌کند که با prefix شروع می‌شوند."""
    keys = [rotation for rotation, word in rotations]
    start = bisect.bisect_left(keys, prefix)
    words = set()
    i = start
    while i < len(rotations) and rotations[i][0].startswith(prefix):
        words.add(rotations[i][1])
        i += 1
    return words


def expand_permuterm(rotations, pattern):
    """الگوی wildcard را با permuterm باز می‌کند (کتاب IIR بخش 3.2).
    الگو را طوری می‌چرخانیم که آخرین * بیفتد آخر، بعد پیشوند ثابت را با جست‌وجوی دودویی پیدا می‌کنیم."""
    pattern = normalize(pattern)
    if "*" not in pattern:
        return sorted(permuterm_prefix(rotations, pattern + "$") & {pattern})
    marked = pattern + "$"
    last = marked.rfind("*")
    rotated = marked[last + 1:] + marked[:last]
    # فقط قسمت ثابت اول چرخش برای جست‌وجوی پیشوندی استفاده می‌شود
    prefix = rotated.split("*")[0]
    if prefix == "":
        candidates = set(word for rotation, word in rotations)
    else:
        candidates = permuterm_prefix(rotations, prefix)
    # اگر چند * داشته باشیم باید دوباره با خود الگو فیلتر کنیم
    return sorted(post_filter(candidates, pattern))


# ==================== k-gram ====================
def word_kgrams(word, k=3):
    """سه‌حرفی‌های یک واژه با علامت ابتدا و انتها."""
    marked = "$" + word + "$"
    grams = []
    for i in range(len(marked) - k + 1):
        grams.append(marked[i:i + k])
    return grams


# ایندکس k-gram برای wildcard (کتاب IIR بخش 3.2.2)
def build_kgram(vocabulary, k=3):
    """برای هر k-gram لیست واژه‌هایی که آن را دارند."""
    index = defaultdict(set)
    for word in vocabulary:
        for gram in word_kgrams(word, k):
            index[gram].add(word)
    return dict(index)


def pattern_kgrams(pattern, k=3):
    """k-gram هایی که از روی الگوی wildcard به دست می‌آیند."""
    pieces = pattern.split("*")
    grams = []
    for number, piece in enumerate(pieces):
        if number == 0:
            piece = "$" + piece
        if number == len(pieces) - 1:
            piece = piece + "$"
        for i in range(len(piece) - k + 1):
            grams.append(piece[i:i + k])
    return grams


def wildcard_to_regex(pattern):
    """الگو را به عبارت منظم تبدیل می‌کند تا فیلتر نهایی انجام شود."""
    return "^" + ".*".join(re.escape(piece) for piece in pattern.split("*")) + "$"


def post_filter(candidates, pattern):
    """کلمه‌هایی که واقعاً با الگو نمی‌خوانند حذف می‌شوند؛ مثلاً red* نباید required را برگرداند."""
    expression = wildcard_to_regex(pattern)
    result = []
    for word in candidates:
        if re.match(expression, word):
            result.append(word)
    return result


def expand_kgram(vocabulary, kgram_index, pattern, k=3):
    """الگوی wildcard را با ایندکس k-gram باز می‌کند و بعد فیلتر نهایی می‌زند."""
    pattern = normalize(pattern)
    grams = pattern_kgrams(pattern, k)
    if not grams:
        # الگوی خیلی کوتاه مثل b* که هیچ سه‌حرفی ندارد: همه‌ی واژه‌ها بررسی می‌شوند
        candidates = set(vocabulary)
    else:
        candidates = None
        for gram in grams:
            words = kgram_index.get(gram, set())
            if candidates is None:
                candidates = set(words)
            else:
                candidates = candidates & words
    return sorted(post_filter(candidates, pattern))


def wildcard_brute_force(vocabulary, pattern):
    """روش ساده: همه‌ی واژه‌ها را با الگو مقایسه می‌کند (برای کنترل درستی)."""
    pattern = normalize(pattern)
    return sorted(post_filter(vocabulary, pattern))


# ==================== فاصله‌ی ویرایشی ====================
def levenshtein(first, second):
    """فاصله‌ی Levenshtein ساده با حذف، درج و جانشینی."""
    rows, cols = len(first) + 1, len(second) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if first[i - 1] == second[j - 1] else 1
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + cost)
    return table[-1][-1]


# فاصله ویرایشی (کتاب IIR بخش 3.3.3)
def damerau_levenshtein(first, second):
    """فاصله‌ی Damerau-Levenshtein که جابه‌جایی دو حرف کنار هم را هم یک خطا حساب می‌کند."""
    rows, cols = len(first) + 1, len(second) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if first[i - 1] == second[j - 1] else 1
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and first[i - 1] == second[j - 2] and first[i - 2] == second[j - 1]:
                table[i][j] = min(table[i][j], table[i - 2][j - 2] + 1)
    return table[-1][-1]


def jaccard_3gram(first, second):
    """ضریب Jaccard بین مجموعه‌ی سه‌حرفی‌های دو واژه."""
    a = set(word_kgrams(first))
    b = set(word_kgrams(second))
    return len(a & b) / len(a | b)


# ==================== داده‌ی آموزشی برای ماتریس‌های confusion ====================
def make_training_pairs(surface_counts, number=300):
    """با خراب کردن تصادفی واژه‌های پرتکرار، جفت (غلط، درست) مصنوعی می‌سازد."""
    rng = random.Random(SEED)
    frequent = [word for word, count in sorted(surface_counts.items(), key=lambda x: -x[1]) if len(word) >= 4 and word.isalpha()]
    frequent = frequent[:1000]
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    pairs = []
    operations = ["delete", "insert", "substitute", "transpose"]
    while len(pairs) < number:
        correct = rng.choice(frequent)
        operation = rng.choice(operations)
        chars = list(correct)
        if operation == "delete":
            del chars[rng.randrange(len(chars))]
        elif operation == "insert":
            chars.insert(rng.randrange(len(chars) + 1), rng.choice(alphabet))
        elif operation == "substitute":
            position = rng.randrange(len(chars))
            new_char = rng.choice(alphabet)
            if new_char == chars[position]:
                continue
            chars[position] = new_char
        elif operation == "transpose":
            spots = []
            for i in range(len(chars) - 1):
                if chars[i] != chars[i + 1]:
                    spots.append(i)
            if not spots:
                continue
            i = rng.choice(spots)
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        typo = "".join(chars)
        pairs.append((typo, correct, operation))
    return pairs


# ==================== ماتریس‌های confusion ====================
def build_confusion_matrices(pairs, surface_counts):
    """چهار ماتریس حذف، درج، جانشینی و جابه‌جایی را از جفت‌های آموزشی می‌سازد."""
    deletion = defaultdict(int)
    insertion = defaultdict(int)
    substitution = defaultdict(int)
    transposition = defaultdict(int)
    for typo, correct, operation in pairs:
        # پیدا کردن جایی که دو رشته فرق دارند
        i = 0
        while i < len(typo) and i < len(correct) and typo[i] == correct[i]:
            i += 1
        if operation == "delete":
            previous = correct[i - 1] if i > 0 else "#"
            deletion[(previous, correct[i])] += 1
        elif operation == "insert":
            previous = correct[i - 1] if i > 0 else "#"
            insertion[(previous, typo[i])] += 1
        elif operation == "substitute":
            substitution[(correct[i], typo[i])] += 1
        elif operation == "transpose":
            transposition[(correct[i], correct[i + 1])] += 1

    # شمارش حروف و دوحرفی‌ها در مجموعه برای مخرج احتمال
    char_counts = defaultdict(int)
    bigram_counts = defaultdict(int)
    for word, count in surface_counts.items():
        marked = "#" + word
        for ch in word:
            char_counts[ch] += count
        for i in range(len(marked) - 1):
            bigram_counts[(marked[i], marked[i + 1])] += count
    return {"del": deletion, "ins": insertion, "sub": substitution, "trans": transposition,
            "chars": char_counts, "bigrams": bigram_counts}


ALPHABET_SIZE = 27  # ۲۶ حرف و علامت #


# مدل کانال نویزی برای اصلاح املا (کتاب IIR بخش 3.3.5)
def channel_probability(matrices, typo, correct):
    """احتمال P(x|w) با هموارسازی add-1."""
    i = 0
    while i < len(typo) and i < len(correct) and typo[i] == correct[i]:
        i += 1
    if typo == correct:
        return 1.0
    if len(typo) == len(correct):
        # جابه‌جایی
        if i + 1 < len(correct) and typo[i] == correct[i + 1] and typo[i + 1] == correct[i] and typo[i + 2:] == correct[i + 2:]:
            count = matrices["trans"][(correct[i], correct[i + 1])]
            total = matrices["bigrams"][(correct[i], correct[i + 1])]
            return (count + 1) / (total + ALPHABET_SIZE * ALPHABET_SIZE)
        # جانشینی
        if typo[i + 1:] == correct[i + 1:]:
            count = matrices["sub"][(correct[i], typo[i])]
            total = matrices["chars"][correct[i]]
            return (count + 1) / (total + ALPHABET_SIZE)
        return 1 / (ALPHABET_SIZE * ALPHABET_SIZE * 100)
    if len(typo) == len(correct) - 1:
        # یک حرف از واژه‌ی درست حذف شده
        previous = correct[i - 1] if i > 0 else "#"
        count = matrices["del"][(previous, correct[i])]
        total = matrices["bigrams"][(previous, correct[i])]
        return (count + 1) / (total + ALPHABET_SIZE * ALPHABET_SIZE)
    if len(typo) == len(correct) + 1:
        # یک حرف اضافه در تایپ وارد شده
        previous = typo[i - 1] if i > 0 else "#"
        count = matrices["ins"][(previous, typo[i])]
        total = matrices["chars"][previous] if previous != "#" else sum(matrices["chars"].values())
        return (count + 1) / (total + ALPHABET_SIZE * ALPHABET_SIZE)
    return 1 / (ALPHABET_SIZE * ALPHABET_SIZE * 100)


# ==================== اصلاح املا ====================
class Speller:
    """اصلاح‌کننده‌ی املا که واژگان سطحی، شمارش‌ها و ماتریس‌ها را نگه می‌دارد."""
    def __init__(self, surface_counts, tau=0.2, lam=1.0):
        self.surface_counts = surface_counts
        self.vocabulary = sorted(surface_counts)
        self.vocabulary_set = set(surface_counts)
        self.tau = tau
        self.lam = lam
        self.total_tokens = sum(surface_counts.values())
        pairs = make_training_pairs(surface_counts, 300)
        self.training_pairs = pairs
        self.matrices = build_confusion_matrices(pairs, surface_counts)
        # ایندکس k-gram برای پیدا کردن سریع کاندیداها
        self.kgram = build_kgram(self.vocabulary)

    def prior(self, word):
        """احتمال پیشین با هموارسازی add-1."""
        return (self.surface_counts.get(word, 0) + 1) / (self.total_tokens + len(self.vocabulary) + 1)

    def candidates(self, word, tau):
        """کاندیداهایی که Jaccard آن‌ها حداقل tau است و فاصله‌ی Damerau آن‌ها حداکثر ۲ است."""
        grams = set(word_kgrams(word))
        possible = set()
        for gram in grams:
            possible.update(self.kgram.get(gram, set()))
        result = []
        for candidate in possible:
            if jaccard_3gram(word, candidate) >= tau and damerau_levenshtein(word, candidate) <= 2:
                result.append(candidate)
        return sorted(result)

    def correct_word(self, word, tau=None, lam=None):
        """بهترین اصلاح یک واژه را برمی‌گرداند."""
        if tau is None:
            tau = self.tau
        if lam is None:
            lam = self.lam
        if word in self.vocabulary_set:
            return word
        best_word = word
        best_score = None
        for candidate in self.candidates(word, tau):
            channel = channel_probability(self.matrices, word, candidate)
            score = math.log(channel) + lam * math.log(self.prior(candidate))
            if best_score is None or score > best_score or (score == best_score and candidate < best_word):
                best_word = candidate
                best_score = score
        return best_word


def split_query_words(query):
    """واژه‌های پرس‌وجو را جدا می‌کند و خط تیره را هم جداکننده حساب می‌کند."""
    return preprocess(query)


def correct_query_with(speller, query, tau=None, lam=None):
    words = []
    for word, position in preprocess(query):
        words.append(speller.correct_word(word, tau, lam))
    return " ".join(words)
