import pandas as pd
from sklearn.model_selection import train_test_split
from validation.quality_model import QualityModel
import joblib

print("Loading data...")
df = pd.read_csv('data/raw/creditcard.csv')
X = df.drop(columns=['Class'])
y = df['Class'].values

X_train, _, _, _ = train_test_split(
    X, y, test_size=0.3,
    random_state=42, stratify=y
)

print("Training quality model...")
qm = QualityModel()
qm.fit(X_train)

joblib.dump(qm, 'models/quality_model.pkl')
print("Saved to models/quality_model.pkl")
print("DONE!")