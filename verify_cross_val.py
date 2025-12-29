import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

try:
    from services.name_prediction_model import NameClassifier
    
    # Check if dataset exists
    if not os.path.exists("name_religion_dataset.xlsx"):
        print("WARNING: name_religion_dataset.xlsx not found in current directory.")
        # Try to find it or mock it
        from services.name_prediction_model import pd
        df = pd.DataFrame({
            'name': ['john', 'mohammed', 'david', 'ali', 'joseph', 'hassan'] * 5,
            'religion': ['christian', 'muslim', 'christian', 'muslim', 'christian', 'muslim'] * 5
        })
        df.to_excel("name_religion_dataset.xlsx", index=False)
        print("Created dummy dataset.")

    classifier = NameClassifier(dataset_path="name_religion_dataset.xlsx")
    print("Classifier initialized.")
    
    print("Running cross validation (k=3)...")
    results = classifier.cross_validate(k=3)
    
    print("Cross Validation Results Keys:", results.keys())
    
    required_keys = [
        "accuracy", "precision", "recall", "f1_score",
        "mean_accuracy", "mean_precision", "mean_recall", "mean_f1",
        "confusion_matrix", "classes"
    ]
    
    missing_keys = [key for key in required_keys if key not in results]
    
    if not missing_keys:
        print("SUCCESS: All required keys are present.")
        
        # Check Confusion Matrix structure
        cm = results["confusion_matrix"]
        classes = results["classes"]
        
        if isinstance(cm, list) and isinstance(classes, list):
            print("SUCCESS: CM and classes are lists.")
            if len(cm) == len(classes) and len(cm[0]) == len(classes):
                print("SUCCESS: CM dimensions match classes length.")
            else:
                 print(f"FAILURE: CM dimensions {len(cm)}x{len(cm[0])} do not match classes length {len(classes)}.")
        else:
            print("FAILURE: CM or classes are not lists.")
    else:
        print(f"FAILURE: Missing keys: {missing_keys}")
        
except Exception as e:
    print(f"FAILURE: Exception occurred: {e}")
    import traceback
    traceback.print_exc()
