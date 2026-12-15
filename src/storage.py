"""ذخیره‌سازی gap-based و بازیابی تنبل postingها."""
import json
from src.compression import to_gaps

class LazyIndex:
    def __init__(self, data_path, offset_path):
        self.data_path = data_path
        with open(offset_path, encoding="utf-8") as f:
            self.offsets = json.load(f)

    def get(self, field, term):
        offset = self.offsets.get(field, {}).get(term)
        if offset is None:
            return {}
        with open(self.data_path, "rb") as f:
            f.seek(offset)
            row = json.loads(f.readline().decode("utf-8"))
        result, previous_doc = {}, 0
        for doc_gap, positions in row[1]:
            doc_id = previous_doc + doc_gap
            previous_doc = doc_id
            restored, previous_position = [], 0
            for gap in positions:
                previous_position += gap
                restored.append(previous_position)
            result[doc_id] = restored
        return result

def save_compressed_index(index, data_path):
    offsets = {"title": {}, "abstract": {}}
    with open(data_path, "wb") as f:
        for field in ("title", "abstract"):
            for term in sorted(index[field]):
                rows, previous_doc = [], 0
                for doc_id, positions in sorted(index[field][term].items()):
                    rows.append([doc_id - previous_doc, to_gaps(positions)])
                    previous_doc = doc_id
                offsets[field][term] = f.tell()
                line = json.dumps([term, rows], separators=(",", ":")).encode("utf-8") + b"\n"
                f.write(line)
    offset_path = data_path + ".offsets.json"
    with open(offset_path, "w", encoding="utf-8") as f:
        json.dump(offsets, f, ensure_ascii=False)
    return LazyIndex(data_path, offset_path)
