import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np

class NameClassifier:
    def __init__(self, dataset_path="name_religion_dataset.xlsx"):
        self.dataset_path = dataset_path
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
        self.model = MultinomialNB()
        self._train_model()

    def _train_model(self):
        # Check if file exists
        if not os.path.exists(self.dataset_path):
             # Fallback or error only if critical. For now, let pandas raise the error if missing.
             pass

        # Load data from Excel
        # Assuming the structure is 'name', 'religion' columns as per user request/notebook
        df = pd.read_excel(self.dataset_path)
        
        # Ensure string type and lowercase
        df_lower = df.astype(str).apply(lambda x: x.str.lower())
        
        X = df_lower['name']
        Y = df_lower['religion']
        
        # Train on full dataset
        x_train_vect = self.vectorizer.fit_transform(X)
        self.model.fit(x_train_vect, Y)

    def cross_validate(self, k=5):
        """
        Performs K-Fold Cross Validation.
        
        Args:
            k (int): Number of folds
            
        Returns:
            dict: Dictionary containing fold scores and mean accuracy
        """
        # Load and prepare data (same logic as training)
        if not os.path.exists(self.dataset_path):
             return {"error": "Dataset file not found"}

        df = pd.read_excel(self.dataset_path)
        # Ensure string type and lowercase
        df_lower = df.astype(str).apply(lambda x: x.str.lower())
        
        X = df_lower['name']
        Y = df_lower['religion']

        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
        accuracies = []
        precisions = []
        recalls = []
        f1_scores = []

        all_y_true = []
        all_y_pred = []

        for train_index, test_index in skf.split(X, Y):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = Y.iloc[train_index], Y.iloc[test_index]
            
            # Initialize fresh vectorizer and model for this fold
            # Using same parameters as the main class
            fold_vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
            fold_model = MultinomialNB()
            
            # Fit vectorizer ONLY on training data
            X_train_vect = fold_vectorizer.fit_transform(X_train)
            fold_model.fit(X_train_vect, y_train)
            
            # Transform test data using the fitted vectorizer
            X_test_vect = fold_vectorizer.transform(X_test)
            
            # Predict
            y_pred = fold_model.predict(X_test_vect)
            
            # Collect for confusion matrix
            all_y_true.extend(y_test)
            all_y_pred.extend(y_pred)
            
            # Calculate accuracy
            accuracies.append(accuracy_score(y_test, y_pred))
            precisions.append(precision_score(y_test, y_pred, average="macro", zero_division=0))
            recalls.append(recall_score(y_test, y_pred, average="macro", zero_division=0))
            f1_scores.append(f1_score(y_test, y_pred, average="macro", zero_division=0))
            
        # Compute confusion matrix over all folds
        classes = sorted(list(set(Y)))
        cm = confusion_matrix(all_y_true, all_y_pred, labels=classes)

        return {
            "accuracy": accuracies,
            "precision": precisions,
            "recall": recalls,
            "f1_score": f1_scores,
            "mean_accuracy": float(np.mean(accuracies)),
            "mean_precision": float(np.mean(precisions)),
            "mean_recall": float(np.mean(recalls)),
            "mean_f1": float(np.mean(f1_scores)),
            "confusion_matrix": cm.tolist(),
            "classes": classes
        }

    def predict(self, name: str) -> str:
        name_lower = name.lower()
        name_vect = self.vectorizer.transform([name_lower])
        prediction = self.model.predict(name_vect)
        return prediction[0]

    def predict_with_threshold(self, name: str, threshold: float = 0.5) -> dict:
        name_lower = name.lower()
        name_vect = self.vectorizer.transform([name_lower])
        
        # Get probabilities
        probs = self.model.predict_proba(name_vect)[0]
        max_prob = float(np.max(probs))
        class_index = np.argmax(probs)
        predicted_class = self.model.classes_[class_index]
        
        if max_prob < threshold:
            return {
                "predicted_religion": "Unknown",
                "confidence": max_prob
            }
        
        return {
            "predicted_religion": predicted_class,
            "confidence": max_prob
        }

# Singleton instance
# We assume the file is in the root directory where main.py runs
classifier = NameClassifier(dataset_path="name_religion_dataset.xlsx")

def get_name_prediction(name: str):
    return classifier.predict(name)
