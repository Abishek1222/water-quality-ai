from sklearn.metrics import r2_score, accuracy_score, f1_score

def evaluate_regression(y_true, y_pred):
    return r2_score(y_true, y_pred)

def evaluate_classification(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    return acc, f1
