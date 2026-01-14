"""
Quick script to verify ML model is working
"""

import os
import joblib

def verify_model():
    print("="*60)
    print("ML Model Verification")
    print("="*60)
    
    model_path = "blood_test_ml_model.pkl"
    
    if not os.path.exists(model_path):
        print(f"\n❌ Model file not found: {model_path}")
        print("\nTo train the model, run:")
        print("  python setup_ai_model.py")
        print("  or")
        print("  python train_model.py")
        return False
    
    try:
        print(f"\n✓ Model file found: {model_path}")
        print("Loading model...")
        
        model_data = joblib.load(model_path)
        
        print("\n✓ Model loaded successfully!")
        print("\nModel Components:")
        print(f"  - Deficiency Model: {type(model_data.get('deficiency_model')).__name__}")
        print(f"  - Disease Model: {type(model_data.get('disease_model')).__name__}")
        print(f"  - Features: {len(model_data.get('feature_names', []))} parameters")
        print(f"  - Diseases: {len(model_data.get('disease_names', []))} patterns")
        
        # Test prediction
        import numpy as np
        from sklearn.preprocessing import StandardScaler
        
        scaler = model_data['scaler']
        feature_names = model_data['feature_names']
        
        # Create a test sample (all zeros as placeholder)
        test_vector = np.array([[0.0] * len(feature_names)])
        test_scaled = scaler.transform(test_vector)
        
        deficiency_model = model_data['deficiency_model']
        disease_model = model_data['disease_model']
        
        # Test prediction
        deficiency_pred = deficiency_model.predict(test_scaled)
        disease_pred = disease_model.predict(test_scaled)
        
        print("\n✓ Model prediction test successful!")
        print(f"  - Deficiency prediction: {deficiency_pred[0]}")
        print(f"  - Disease predictions: {sum(disease_pred[0])} diseases matched")
        
        print("\n" + "="*60)
        print("✅ ML Model is ready to use!")
        print("="*60)
        print("\nThe website will automatically use this model for predictions.")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error loading model: {e}")
        print("\nThe model file may be corrupted. Try retraining:")
        print("  python train_model.py")
        return False

if __name__ == "__main__":
    verify_model()



