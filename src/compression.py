"""کدهای بسیار ساده فشرده‌سازی عددها."""


def vb_encode_number(number):
    """یک عدد نامنفی را با Variable Byte کد می‌کند."""
    if number < 0:
        raise ValueError("عدد باید نامنفی باشد")
    parts = [number % 128]
    number = number // 128
    while number > 0:
        parts.insert(0, number % 128)
        number = number // 128
    parts[-1] = parts[-1] + 128
    return bytes(parts)


def vb_decode(data):
    """داده Variable Byte را به فهرست عددها تبدیل می‌کند."""
    numbers = []
    current = 0
    for byte in data:
        current = current * 128 + (byte & 127)
        if byte >= 128:
            numbers.append(current)
            current = 0
    return numbers


def gamma_encode_number(number):
    """کد Gamma برای یک عدد مثبت."""
    if number < 1:
        raise ValueError("عدد باید مثبت باشد")
    binary = bin(number)[2:]
    return "1" * (len(binary) - 1) + "0" + binary[1:]


def gamma_decode(bits):
    """رشته بیت Gamma را به فهرست عددها تبدیل می‌کند."""
    numbers = []
    position = 0
    while position < len(bits):
        ones = 0
        while position < len(bits) and bits[position] == "1":
            ones += 1
            position += 1
        if position >= len(bits):
            break
        position += 1
        tail = bits[position:position + ones]
        position += ones
        numbers.append(int("1" + tail, 2))
    return numbers


def to_gaps(numbers):
    """شناسه‌های مرتب سند را به فاصله (gap) تبدیل می‌کند."""
    gaps = []
    previous = 0
    for number in numbers:
        gaps.append(number - previous)
        previous = number
    return gaps
