from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def preprocess_data(df):
    features = [
        "pH","EC","CO3","HCO3","Cl","SO4","NO3",
        "TH","Ca","Mg","Na","K","F","TDS"
    ]

    X = df[features]
    y_reg = df["WQI"]
    y_clf = df["Water Quality Classification"]

    # encode classification
    encoder = LabelEncoder()
    y_clf = encoder.fit_transform(y_clf)

    # scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return train_test_split(X_scaled, y_reg, y_clf, test_size=0.2, random_state=42)
