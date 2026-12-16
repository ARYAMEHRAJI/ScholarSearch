"""بخش سه: فشرده‌سازی دیکشنری و فشرده‌سازی posting ها با VB و Gamma."""
import math


# ---------- Variable Byte (طبق کتاب IIR شکل 5.8) ----------
def vb_encode_number(number):
    """یک عدد را با VB کد می‌کند؛ بیت بالای آخرین بایت ۱ است."""
    parts = [number % 128]
    number = number // 128
    while number > 0:
        parts.insert(0, number % 128)
        number = number // 128
    parts[-1] = parts[-1] + 128
    return bytes(parts)


def vb_encode_list(numbers):
    """لیستی از عددها را با VB کد می‌کند."""
    result = b""
    for number in numbers:
        result += vb_encode_number(number)
    return result


def vb_decode(data):
    """بایت‌های VB را به لیست عددها برمی‌گرداند."""
    numbers = []
    current = 0
    for byte in data:
        current = current * 128 + (byte & 127)
        if byte >= 128:
            numbers.append(current)
            current = 0
    return numbers


# ---------- Elias Gamma ----------
# کد گاما (کتاب IIR بخش 5.3.2)
def gamma_encode_number(number):
    """کد گاما برای یک عدد بزرگ‌تر یا مساوی ۱ به صورت رشته بیت."""
    binary = bin(number)[2:]
    offset = binary[1:]
    return "1" * len(offset) + "0" + offset


def gamma_encode_list(numbers):
    """لیست عددها را به رشته بیت گاما تبدیل می‌کند."""
    bits = ""
    for number in numbers:
        bits += gamma_encode_number(number)
    return bits


def gamma_decode(bits, count):
    """از رشته بیت، count عدد گاما را می‌خواند."""
    numbers = []
    position = 0
    for _ in range(count):
        ones = 0
        while bits[position] == "1":
            ones += 1
            position += 1
        position += 1  # رد شدن از صفر
        offset = bits[position:position + ones]
        position += ones
        numbers.append(int("1" + offset, 2))
    return numbers


def bits_to_bytes(bits):
    """رشته بیت را به بایت تبدیل می‌کند (بیت‌های آخر با صفر پر می‌شوند)."""
    padding = (8 - len(bits) % 8) % 8
    bits = bits + "0" * padding
    result = bytearray()
    for start in range(0, len(bits), 8):
        result.append(int(bits[start:start + 8], 2))
    return bytes(result)


def bytes_to_bits(data):
    """بایت‌ها را به رشته بیت تبدیل می‌کند."""
    bits = ""
    for byte in data:
        bits += format(byte, "08b")
    return bits


# ---------- تبدیل به gap ----------
def to_gaps(numbers):
    """عددهای مرتب را به فاصله تبدیل می‌کند؛ اولین gap همان عدد اول است."""
    gaps = []
    previous = 0
    for number in numbers:
        gaps.append(number - previous)
        previous = number
    return gaps


def from_gaps(gaps):
    """gap ها را دوباره به عددهای اصلی تبدیل می‌کند."""
    numbers = []
    previous = 0
    for gap in gaps:
        previous = previous + gap
        numbers.append(previous)
    return numbers


# ---------- کد کردن یک posting list ----------
# ساختار: برای هر سند: doc gap، تعداد موقعیت‌ها، بعد gap موقعیت‌ها
def postings_to_numbers(postings, plus_one):
    """posting list را به لیست عدد برای کد کردن تبدیل می‌کند.
    postings دیکشنری docID -> لیست موقعیت‌ها است."""
    numbers = []
    previous_doc = 0
    for doc_id in sorted(postings):
        positions = postings[doc_id]
        doc_gap = doc_id - previous_doc
        previous_doc = doc_id
        if plus_one:
            # گاما نمی‌تواند صفر را کد کند، پس یکی اضافه می‌کنیم
            numbers.append(doc_gap + 1)
        else:
            numbers.append(doc_gap)
        numbers.append(len(positions))
        gaps = to_gaps(positions)
        for gap in gaps:
            if plus_one:
                numbers.append(gap + 1)
            else:
                numbers.append(gap)
    return numbers


def numbers_to_postings(numbers, df, plus_one):
    """لیست عددهای decode شده را به دیکشنری docID -> موقعیت‌ها برمی‌گرداند."""
    postings = {}
    index = 0
    previous_doc = 0
    for _ in range(df):
        doc_gap = numbers[index]
        index += 1
        if plus_one:
            doc_gap -= 1
        doc_id = previous_doc + doc_gap
        previous_doc = doc_id
        tf = numbers[index]
        index += 1
        positions = []
        previous_position = 0
        for _ in range(tf):
            gap = numbers[index]
            index += 1
            if plus_one:
                gap -= 1
            previous_position = previous_position + gap
            positions.append(previous_position)
        postings[doc_id] = positions
    return postings


def encode_postings(postings, codec):
    """یک posting list را با روش خواسته شده کد می‌کند و بایت برمی‌گرداند."""
    if codec == "vb":
        return vb_encode_list(postings_to_numbers(postings, False))
    if codec == "gamma":
        return bits_to_bytes(gamma_encode_list(postings_to_numbers(postings, True)))
    # بدون فشرده‌سازی: هر عدد ۴ بایت
    data = b""
    for number in postings_to_numbers(postings, False):
        data += number.to_bytes(4, "big")
    return data


def decode_postings(data, df, codec):
    """بایت‌های یک posting list را decode می‌کند."""
    if codec == "vb":
        numbers = vb_decode(data)
        return numbers_to_postings(numbers, df, False)
    if codec == "gamma":
        # تعداد کل عددها = df تا doc gap + df تا tf + تعداد موقعیت‌ها (که هنوز نمی‌دانیم)
        numbers = []
        bits = bytes_to_bits(data)
        position = 0
        docs_done = 0
        need_positions = 0
        while docs_done < df:
            # doc gap
            value, position = read_gamma(bits, position)
            numbers.append(value)
            value, position = read_gamma(bits, position)
            numbers.append(value)
            tf = value
            for _ in range(tf):
                value, position = read_gamma(bits, position)
                numbers.append(value)
            docs_done += 1
        return numbers_to_postings(numbers, df, True)
    numbers = []
    for start in range(0, len(data), 4):
        numbers.append(int.from_bytes(data[start:start + 4], "big"))
    return numbers_to_postings(numbers, df, False)


def read_gamma(bits, position):
    """یک عدد گاما از موقعیت داده شده می‌خواند و عدد و موقعیت جدید را برمی‌گرداند."""
    ones = 0
    while bits[position] == "1":
        ones += 1
        position += 1
    position += 1
    offset = bits[position:position + ones]
    position += ones
    return int("1" + offset, 2), position


# ---------- چیدمان‌های دیکشنری ----------
def pointer_bytes(length):
    """تعداد بایت لازم برای اشاره‌گر به رشته‌ای به طول length."""
    if length <= 1:
        return 1
    bits = math.ceil(math.log2(length))
    return max(1, math.ceil(bits / 8))


def common_prefix_length(first, second):
    """طول پیشوند مشترک دو واژه."""
    length = 0
    while length < len(first) and length < len(second) and first[length] == second[length]:
        length += 1
    return length


class FixedWidthDictionary:
    """(a) دیکشنری با آرایه‌ی طول ثابت: ۲۰ بایت برای هر واژه."""
    def __init__(self, terms):
        self.terms = sorted(terms)
        self.name = "fixed_width"

    def size_bytes(self):
        return len(self.terms) * (20 + 4 + 4)

    def lookup(self, term):
        low, high = 0, len(self.terms) - 1
        while low <= high:
            middle = (low + high) // 2
            if self.terms[middle] == term:
                return middle
            if self.terms[middle] < term:
                low = middle + 1
            else:
                high = middle - 1
        return -1


# دیکشنری به صورت رشته (کتاب IIR بخش 5.2)
class StringDictionary:
    """(b) دیکشنری به صورت یک رشته‌ی بزرگ و یک اشاره‌گر برای هر واژه."""
    def __init__(self, terms):
        self.terms = sorted(terms)
        self.total_chars = sum(len(t) for t in self.terms)
        self.name = "string"

    def size_bytes(self):
        pointer = pointer_bytes(self.total_chars)
        return self.total_chars + len(self.terms) * (pointer + 4 + 4)

    def lookup(self, term):
        low, high = 0, len(self.terms) - 1
        while low <= high:
            middle = (low + high) // 2
            if self.terms[middle] == term:
                return middle
            if self.terms[middle] < term:
                low = middle + 1
            else:
                high = middle - 1
        return -1


class BlockedDictionary:
    """(c) دیکشنری رشته‌ای با بلوک‌بندی: فقط اول هر بلوک اشاره‌گر دارد و هر واژه یک بایت طول دارد."""
    def __init__(self, terms, k=4):
        self.terms = sorted(terms)
        self.k = k
        self.block_starts = list(range(0, len(self.terms), k))
        self.name = "blocked_k" + str(k)

    def size_bytes(self):
        total_chars = sum(len(t) for t in self.terms)
        string_size = total_chars + len(self.terms)  # یک بایت طول برای هر واژه
        pointer = pointer_bytes(string_size)
        return string_size + len(self.block_starts) * pointer + len(self.terms) * (4 + 4)

    def lookup(self, term):
        # جست‌وجوی دودویی روی اولین واژه‌ی هر بلوک
        low, high = 0, len(self.block_starts) - 1
        block = -1
        while low <= high:
            middle = (low + high) // 2
            first = self.terms[self.block_starts[middle]]
            if first <= term:
                block = middle
                low = middle + 1
            else:
                high = middle - 1
        if block == -1:
            return -1
        start = self.block_starts[block]
        # جست‌وجوی خطی داخل بلوک
        for i in range(start, min(start + self.k, len(self.terms))):
            if self.terms[i] == term:
                return i
        return -1


class FrontCodedDictionary:
    """(d) بلوک‌بندی به همراه front coding: در هر بلوک واژه‌ی اول کامل و بقیه فقط پسوند ذخیره می‌شوند."""
    def __init__(self, terms, k=4):
        self.terms = sorted(terms)
        self.k = k
        self.block_starts = list(range(0, len(self.terms), k))
        self.name = "front_coding_k" + str(k)

    def size_bytes(self):
        string_size = 0
        for start in self.block_starts:
            block = self.terms[start:start + self.k]
            # واژه‌ی اول: یک بایت طول + خود واژه
            string_size += 1 + len(block[0])
            for word in block[1:]:
                prefix = common_prefix_length(block[0], word)
                # یک بایت طول پیشوند + یک بایت طول پسوند + پسوند
                string_size += 2 + len(word) - prefix
        pointer = pointer_bytes(max(string_size, 2))
        return string_size + len(self.block_starts) * pointer + len(self.terms) * (4 + 4)

    def lookup(self, term):
        low, high = 0, len(self.block_starts) - 1
        block = -1
        while low <= high:
            middle = (low + high) // 2
            first = self.terms[self.block_starts[middle]]
            if first <= term:
                block = middle
                low = middle + 1
            else:
                high = middle - 1
        if block == -1:
            return -1
        start = self.block_starts[block]
        for i in range(start, min(start + self.k, len(self.terms))):
            if self.terms[i] == term:
                return i
        return -1
