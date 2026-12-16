"""معیارهای ارزیابی مجموعه‌ای: Precision، Recall و F1."""


def evaluate_set(results, relevant) -> dict:
    """Precision، Recall و F1 را برای نتیجه‌ی یک پرس‌وجو حساب می‌کند."""
    results = set(results)
    relevant = set(relevant)
    correct = len(results & relevant)
    if len(results) == 0:
        precision = 0
    else:
        precision = correct / len(results)
    if len(relevant) == 0:
        recall = 0
    else:
        recall = correct / len(relevant)
    if precision + recall == 0:
        f1 = 0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "F1": f1}
