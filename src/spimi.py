# # ساخت ایندکس با SPIMI
# ساخت بلوک‌ها و ادغام آن‌ها در پیاده‌سازی اصلی انجام می‌شود.
from .complete import build_index

def write_blocks(documents, folder, max_postings=20000, stopwords=None):
    return build_index(documents, folder, max_postings, stopwords)
