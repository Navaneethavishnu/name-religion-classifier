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
    
    # Test cases
    test_cases = [
        ("john", 0.5), # Standard
        ("john", 0.99), # High threshold -> Should be Unknown
        ("xyz123", 0.5) # Low value -> depends on model, but checks structure
    ]
    
    for name, threshold in test_cases:
        print(f"Testing name='{name}' with threshold={threshold}...")
        result = classifier.predict_with_threshold(name, threshold)
        print(f"Result: {result}")
        
        if "predicted_religion" not in result or "confidence" not in result:
             print("FAILURE: Missing keys in result.")
        else:
            if result["confidence"] < threshold and result["predicted_religion"] != "Unknown":
                print(f"FAILURE: Confidence {result['confidence']} < {threshold} but prediction is not Unknown.")
            elif result["confidence"] >= threshold and result["predicted_religion"] == "Unknown":
                 # This case is tricky if confidence is exactly threshold
                 print(f"FAILURE: Confidence {result['confidence']} >= {threshold} but prediction is Unknown.")
            else:
                 print("SUCCESS: Logic appears correct.")
                 
except Exception as e:
    print(f"FAILURE: Exception occurred: {e}")
    import traceback
    traceback.print_exc()
