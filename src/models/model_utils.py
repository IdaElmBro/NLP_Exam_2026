from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# function for calculating metrics

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = softmax(logits, axis=1)[:, 1]
    preds = logits.argmax(axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "auroc": roc_auc_score(labels, probs)}