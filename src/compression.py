# # فشرده‌سازی عددها
# کدهای Variable Byte و Elias Gamma در این فایل قرار دارند.
from .complete import vb_encode_number, vb_decode, gamma_encode_number, gamma_decode, to_gaps

def vb_encode(numbers):
    return b"".join(vb_encode_number(number) for number in numbers)

def gamma_encode(numbers):
    return "".join(gamma_encode_number(number) for number in numbers)
