# # ارزیابی نتایج جست‌وجو
from .complete import evaluate_set

def precision_recall_f1(results, relevant):
    return evaluate_set(results, relevant)
