import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# --- CONFIGURATION ---
DATASET_PATH = r"C:\Users\User\Downloads\Guitar_FYP\dataset"
MODEL_SAVE_PATH = r"C:\Users\User\Downloads\Guitar_FYP\chord_svm_model.pkl"

def extract_features(file_path):
    """Extracts CENS and Tonnetz features (best for cross-instrument chords)."""
    try:
        y, sr = librosa.load(file_path, sr=22050, mono=True)
        y = librosa.util.normalize(y)
        cens = librosa.feature.chroma_cens(y=y, sr=sr)
        cens_mean = np.mean(cens, axis=1)
        tonnetz = librosa.feature.tonnetz(chroma=cens, sr=sr)
        tonnetz_mean = np.mean(tonnetz, axis=1)
        combined = np.concatenate((cens_mean, tonnetz_mean))
        return combined
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def main():
    print("Starting Advanced Feature Extraction (CENS + Tonnetz)...")
    X = []
    y = []
    
    for chord_name in os.listdir(DATASET_PATH):
        chord_folder = os.path.join(DATASET_PATH, chord_name)
        if not os.path.isdir(chord_folder):
            continue
            
        print(f"Processing chord: {chord_name}")
        for file_name in os.listdir(chord_folder):
            if file_name.endswith('.wav'):
                file_path = os.path.join(chord_folder, file_name)
                features = extract_features(file_path)
                if features is not None:
                    X.append(features)
                    y.append(chord_name)
                    
    print(f"\nExtracted features for {len(X)} audio files.")
    
    X = np.array(X)
    y = np.array(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training the Random Forest model (500 trees)...")
    model = RandomForestClassifier(n_estimators=500, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n--- RESULTS ---")
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    joblib.dump(model, MODEL_SAVE_PATH)
    print(f"\nModel saved successfully as '{MODEL_SAVE_PATH}'!")

if __name__ == "__main__":
    main()