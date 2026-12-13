"""محاسبه معیارهای ساده ارزیابی جست‌وجو."""


def precision_recall_f1(results, relevant):
    """Precision، Recall و F1 را محاسبه می‌کند."""
    results = set(results)
    relevant = set(relevant)
    correct = len(results.intersection(relevant))
    precision = correct / len(results) if results else 0
    recall = correct / len(relevant) if relevant else 0
    if precision + recall == 0:
        f1 = 0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "F1": f1}
