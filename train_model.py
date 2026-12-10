import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

df = pd.read_csv("data/data.csv", sep=";", encoding="utf-8-sig")
df.columns = df.columns.str.strip()

print(df.shape)
print(df["Target"].value_counts())

df = df[df["Target"].isin(["Dropout", "Graduate"])].copy()
df["dropout"] = (df["Target"] == "Dropout").astype(int)

print(df.shape)
print(df["dropout"].value_counts())

second_sem = [c for c in df.columns if "2nd sem" in c]
df = df.drop(columns=second_sem)

features = [
    "Age at enrollment", 
    "Admission grade", 
    "Scholarship holder",
    "Debtor", 
    "Tuition fees up to date",
    "Curricular units 1st sem (enrolled)", 
    "Curricular units 1st sem (approved)", 
    "Curricular units 1st sem (grade)",

]

X = df[features]
y = df ["dropout"]

print (X.shape)
print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y 
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),

])

model.fit(X_train, y_train)
pred = model.predict(X_test)

print(classification_report(y_test, pred, target_names= ["Graduate", "Dropout"]))
print(confusion_matrix(y_test, pred))

rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

print("RANDOM FOREST")
print(classification_report(y_test, pred_rf, target_names=["Graduate", "Dropout"]))
print(confusion_matrix(y_test, pred_rf))

print("AUC logistic:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
print("AUC forest: ", roc_auc_score(y_test,rf.predict_proba(X_test)[:, 1]))
