"""پکیج ScholarSearch: توابعی که صورت تکلیف خواسته از اینجا قابل import هستند."""
from src.scholarsearch import load_collection, preprocess
from src.storage import build_index, load_index
from src.evaluation import evaluate_set


def boolean_search(index, query: str) -> list:
    """جست‌وجوی Boolean؛ paperId ها را به ترتیب docID برمی‌گرداند."""
    from src.query import boolean_search as run
    return run(index, query)


def expand_wildcard(index, pattern: str, method: str) -> list:
    """الگوی wildcard را با روش permuterm یا kgram باز می‌کند."""
    from src.tolerant import expand_permuterm, expand_kgram, build_permuterm, build_kgram
    if index.permuterm is None:
        index.permuterm = build_permuterm(index.surface_vocabulary)
        index.kgram = build_kgram(index.surface_vocabulary)
    if method == "permuterm":
        return expand_permuterm(index.permuterm, pattern)
    if method == "kgram":
        return expand_kgram(index.surface_vocabulary, index.kgram, pattern)
    raise ValueError("method must be 'permuterm' or 'kgram'")


def correct_query(index, query: str) -> str:
    """غلط‌های املایی پرس‌وجو را اصلاح می‌کند و رشته‌ی اصلاح شده را برمی‌گرداند."""
    from src.tolerant import Speller, correct_query_with
    if not hasattr(index, "speller"):
        index.speller = Speller(index.surface_counts)
    return correct_query_with(index.speller, query)
