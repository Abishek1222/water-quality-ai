import numpy as np
from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.regression_model import build_regression_model
from src.classification_model import build_classification_model
from src.evaluation import evaluate_regression, evaluate_classification

df = load_data("data/water_quality.csv")

X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = preprocess_data(df)

# Regression
reg_model = build_regression_model(X_train.shape[1])
reg_model.fit(X_train, y_reg_train, epochs=10, verbose=0)
y_reg_pred = reg_model.predict(X_test)

print("Regression R2:", evaluate_regression(y_reg_test, y_reg_pred))

# Classification
num_classes = len(set(y_clf_train))
clf_model = build_classification_model(X_train.shape[1], num_classes)
clf_model.fit(X_train, y_clf_train, epochs=10, verbose=0)

y_clf_pred = np.argmax(clf_model.predict(X_test), axis=1)

acc, f1 = evaluate_classification(y_clf_test, y_clf_pred)

print("Classification Accuracy:", acc)
print("F1 Score:", f1)
