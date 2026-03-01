# ==============================================================
# 🧠 drift_classifier.py
# ==============================================================

from sklearn.ensemble import RandomForestClassifier

def train_drift_classifier(X_df, y_labels, random_state=42):
    clf = RandomForestClassifier(random_state=random_state)
    clf.fit(X_df, y_labels)
    return clf