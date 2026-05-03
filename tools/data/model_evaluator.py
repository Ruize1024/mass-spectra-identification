from sklearn.metrics import confusion_matrix, classification_report


def cm_rep_result(pred_label, true_label, n=3):
    cm = confusion_matrix(true_label, pred_label)
    rep = classification_report(true_label, pred_label, target_names=[f'Class {i}' for i in range(1, n)], zero_division=0)

    return cm, rep
