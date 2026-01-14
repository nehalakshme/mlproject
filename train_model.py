"""
Machine Learning Model Training for Blood Test Analyzer
Creates and trains an AI model to predict deficiencies and diseases
"""

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class BloodTestMLModel:
    """Machine Learning Model for Blood Test Analysis"""
    
    def __init__(self, config_path: str = "blood_test_config.json"):
        """Initialize the ML model"""
        self.config_path = config_path
        self.config = self._load_config()
        self.normal_ranges = self.config.get("normal_ranges", {})
        self.disease_patterns = self.config.get("disease_patterns", {})
        self.scaler = StandardScaler()
        self.model = None
        self.feature_names = []
        self.disease_names = []
        
    def _load_config(self) -> dict:
        """Load configuration"""
        with open(self.config_path, 'r') as f:
            return json.load(f)
    
    def generate_training_data(self, n_samples: int = 5000):
        """
        Generate synthetic training data based on medical patterns
        This simulates real blood test data with known outcomes
        """
        print(f"Generating {n_samples} training samples...")
        
        # Get all parameter names
        param_names = list(self.normal_ranges.keys())
        n_features = len(param_names)
        
        # Initialize data arrays
        X = []
        y_deficiencies = []
        y_diseases = []
        
        # Disease names for multi-label classification
        self.disease_names = list(self.disease_patterns.keys())
        n_diseases = len(self.disease_names)
        
        np.random.seed(42)
        
        for i in range(n_samples):
            # Generate random blood test values
            sample = {}
            deficiency_labels = []
            disease_labels = [0] * n_diseases
            
            # Generate values for each parameter
            for param in param_names:
                normal_range = self.normal_ranges[param]
                min_val = normal_range.get("min", 0)
                max_val = normal_range.get("max", 100)
                
                # 70% normal values, 30% abnormal (for training)
                if np.random.random() < 0.3:
                    # Generate abnormal value
                    if np.random.random() < 0.5:
                        # Low value
                        value = np.random.uniform(min_val * 0.3, min_val * 0.95)
                        deficiency_labels.append(1)  # Deficient
                    else:
                        # High value
                        value = np.random.uniform(max_val * 1.05, max_val * 1.5)
                        deficiency_labels.append(1)  # Deficient
                else:
                    # Normal value
                    value = np.random.uniform(min_val, max_val)
                    deficiency_labels.append(0)  # Normal
                
                sample[param] = value
            
            # Determine diseases based on patterns
            for idx, (disease_name, pattern) in enumerate(self.disease_patterns.items()):
                indicators = pattern.get("indicators", {})
                match_score = 0.0
                total_weight = 0.0
                
                for indicator_param, indicator_data in indicators.items():
                    if indicator_param not in sample:
                        continue
                    
                    weight = indicator_data.get("weight", 1.0)
                    condition = indicator_data.get("condition", "low")
                    threshold = indicator_data.get("threshold", 0)
                    value = sample[indicator_param]
                    
                    matches = False
                    if condition == "low" and value < threshold:
                        matches = True
                    elif condition == "high" and value > threshold:
                        matches = True
                    elif condition == "range":
                        min_thresh = indicator_data.get("min", 0)
                        max_thresh = indicator_data.get("max", float('inf'))
                        matches = min_thresh <= value <= max_thresh
                    
                    if matches:
                        match_score += weight
                    total_weight += weight
                
                if total_weight > 0:
                    match_percentage = (match_score / total_weight) * 100
                    # Label as positive if match > 50%
                    if match_percentage > 50:
                        disease_labels[idx] = 1
            
            # Convert sample to feature vector
            feature_vector = [sample.get(param, 0) for param in param_names]
            X.append(feature_vector)
            y_deficiencies.append(1 if any(deficiency_labels) else 0)
            y_diseases.append(disease_labels)
        
        self.feature_names = param_names
        
        return np.array(X), np.array(y_deficiencies), np.array(y_diseases)
    
    def train(self, X, y_deficiencies, y_diseases, test_size=0.2):
        """Train the ML model"""
        print("\nTraining ML Model...")
        print(f"Training samples: {len(X)}")
        print(f"Features: {len(self.feature_names)}")
        print(f"Diseases to predict: {len(self.disease_names)}")
        
        # Split data
        X_train, X_test, y_def_train, y_def_test, y_dis_train, y_dis_test = train_test_split(
            X, y_deficiencies, y_diseases, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train deficiency classifier
        print("\n[1/2] Training Deficiency Classifier...")
        deficiency_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        deficiency_model.fit(X_train_scaled, y_def_train)
        
        # Evaluate deficiency model
        y_def_pred = deficiency_model.predict(X_test_scaled)
        def_accuracy = accuracy_score(y_def_test, y_def_pred)
        def_precision = precision_score(y_def_test, y_def_pred, zero_division=0)
        def_recall = recall_score(y_def_test, y_def_pred, zero_division=0)
        def_f1 = f1_score(y_def_test, y_def_pred, zero_division=0)
        
        print(f"  Accuracy: {def_accuracy:.3f}")
        print(f"  Precision: {def_precision:.3f}")
        print(f"  Recall: {def_recall:.3f}")
        print(f"  F1-Score: {def_f1:.3f}")
        
        # Train disease classifier (multi-label)
        print("\n[2/2] Training Disease Classifier...")
        disease_model = MultiOutputClassifier(
            GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        )
        disease_model.fit(X_train_scaled, y_dis_train)
        
        # Evaluate disease model
        y_dis_pred = disease_model.predict(X_test_scaled)
        
        # Calculate metrics for each disease
        disease_metrics = {}
        for idx, disease_name in enumerate(self.disease_names):
            disease_accuracy = accuracy_score(y_dis_test[:, idx], y_dis_pred[:, idx])
            disease_precision = precision_score(y_dis_test[:, idx], y_dis_pred[:, idx], zero_division=0)
            disease_recall = recall_score(y_dis_test[:, idx], y_dis_pred[:, idx], zero_division=0)
            disease_f1 = f1_score(y_dis_test[:, idx], y_dis_pred[:, idx], zero_division=0)
            
            disease_metrics[disease_name] = {
                'accuracy': disease_accuracy,
                'precision': disease_precision,
                'recall': disease_recall,
                'f1': disease_f1
            }
        
        # Overall disease metrics
        avg_accuracy = np.mean([m['accuracy'] for m in disease_metrics.values()])
        avg_precision = np.mean([m['precision'] for m in disease_metrics.values()])
        avg_recall = np.mean([m['recall'] for m in disease_metrics.values()])
        avg_f1 = np.mean([m['f1'] for m in disease_metrics.values()])
        
        print(f"  Average Accuracy: {avg_accuracy:.3f}")
        print(f"  Average Precision: {avg_precision:.3f}")
        print(f"  Average Recall: {avg_recall:.3f}")
        print(f"  Average F1-Score: {avg_f1:.3f}")
        
        # Store models
        self.deficiency_model = deficiency_model
        self.disease_model = disease_model
        
        return {
            'deficiency': {
                'accuracy': def_accuracy,
                'precision': def_precision,
                'recall': def_recall,
                'f1': def_f1
            },
            'disease': {
                'average_accuracy': avg_accuracy,
                'average_precision': avg_precision,
                'average_recall': avg_recall,
                'average_f1': avg_f1,
                'per_disease': disease_metrics
            }
        }
    
    def predict(self, test_results: dict):
        """Make predictions using the trained model"""
        if self.deficiency_model is None or self.disease_model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Convert test results to feature vector
        feature_vector = np.array([
            [test_results.get(param, 0) for param in self.feature_names]
        ])
        
        # Scale features
        feature_vector_scaled = self.scaler.transform(feature_vector)
        
        # Predict deficiency
        deficiency_prob = self.deficiency_model.predict_proba(feature_vector_scaled)[0]
        has_deficiency = self.deficiency_model.predict(feature_vector_scaled)[0]
        
        # Predict diseases
        disease_probs = self.disease_model.predict_proba(feature_vector_scaled)
        disease_predictions = self.disease_model.predict(feature_vector_scaled)[0]
        
        # Format results
        disease_matches = []
        for idx, disease_name in enumerate(self.disease_names):
            if disease_predictions[idx] == 1:
                # Get probability (average of both classes)
                prob = np.mean([prob[1] for prob in disease_probs[idx]])
                match_percentage = prob * 100
                
                disease_matches.append({
                    'disease_name': disease_name,
                    'match_percentage': round(match_percentage, 2),
                    'ml_predicted': True
                })
        
        # Sort by match percentage
        disease_matches.sort(key=lambda x: x['match_percentage'], reverse=True)
        
        return {
            'has_deficiency': bool(has_deficiency),
            'deficiency_confidence': float(deficiency_prob[1]),
            'disease_matches': disease_matches
        }
    
    def save_model(self, filepath: str = "blood_test_ml_model.pkl"):
        """Save the trained model"""
        model_data = {
            'deficiency_model': self.deficiency_model,
            'disease_model': self.disease_model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'disease_names': self.disease_names,
            'normal_ranges': self.normal_ranges
        }
        joblib.dump(model_data, filepath)
        print(f"\nModel saved to {filepath}")
    
    def load_model(self, filepath: str = "blood_test_ml_model.pkl"):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        self.deficiency_model = model_data['deficiency_model']
        self.disease_model = model_data['disease_model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.disease_names = model_data['disease_names']
        self.normal_ranges = model_data.get('normal_ranges', self.normal_ranges)
        print(f"Model loaded from {filepath}")


def main():
    """Main training function"""
    print("="*80)
    print("BLOOD TEST ANALYZER - ML MODEL TRAINING")
    print("="*80)
    
    # Initialize model
    ml_model = BloodTestMLModel()
    
    # Generate training data
    X, y_deficiencies, y_diseases = ml_model.generate_training_data(n_samples=5000)
    
    # Train model
    metrics = ml_model.train(X, y_deficiencies, y_diseases)
    
    # Save model
    ml_model.save_model()
    
    # Print summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"\nDeficiency Detection:")
    print(f"  Accuracy: {metrics['deficiency']['accuracy']:.1%}")
    print(f"  Precision: {metrics['deficiency']['precision']:.1%}")
    print(f"  Recall: {metrics['deficiency']['recall']:.1%}")
    print(f"  F1-Score: {metrics['deficiency']['f1']:.1%}")
    
    print(f"\nDisease Matching:")
    print(f"  Average Accuracy: {metrics['disease']['average_accuracy']:.1%}")
    print(f"  Average Precision: {metrics['disease']['average_precision']:.1%}")
    print(f"  Average Recall: {metrics['disease']['average_recall']:.1%}")
    print(f"  Average F1-Score: {metrics['disease']['average_f1']:.1%}")
    
    print("\n" + "="*80)
    print("Model ready for use!")
    print("="*80)


if __name__ == "__main__":
    main()




