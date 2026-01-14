"""
X-Ray Analyzer - Load and use trained model
"""

import numpy as np
from PIL import Image
import json
import os

try:
    import tensorflow as tf
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

try:
    from sklearn.preprocessing import LabelEncoder
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class XRayAnalyzer:
    """X-Ray Image Analyzer using trained CNN model"""
    
    def __init__(self, model_path='xray_model.h5', config_path='xray_model_config.json'):
        self.model_path = model_path
        self.config_path = config_path
        self.model = None
        self.body_part_encoder = None
        self.loaded = False
        
        if TENSORFLOW_AVAILABLE and SKLEARN_AVAILABLE:
            from sklearn.preprocessing import LabelEncoder
            self.body_part_encoder = LabelEncoder()
            self.load_model()
        else:
            if not TENSORFLOW_AVAILABLE:
                print("Warning: TensorFlow not available. Install with: pip install tensorflow")
            if not SKLEARN_AVAILABLE:
                print("Warning: scikit-learn not available. Install with: pip install scikit-learn")
    
    def load_model(self):
        """Load the trained model"""
        try:
            if self.body_part_encoder is None:
                from sklearn.preprocessing import LabelEncoder
                self.body_part_encoder = LabelEncoder()
                
            if os.path.exists(self.model_path) and os.path.exists(self.config_path):
                self.model = keras.models.load_model(self.model_path)
                
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
                
                self.body_part_encoder.fit(config['body_parts'])
                self.loaded = True
                print(f"[X-Ray] Model loaded successfully from {self.model_path}")
            else:
                print(f"[X-Ray] Model files not found. Train the model first with train_xray_model.py")
                self.loaded = False
        except Exception as e:
            print(f"[X-Ray] Error loading model: {e}")
            self.loaded = False
    
    def analyze_image(self, image):
        """
        Analyze an X-Ray image
        Returns: dict with body_part, has_fracture, confidence scores
        """
        if not self.loaded:
            return {
                'error': 'Model not loaded. Please train the model first.',
                'body_part': 'Unknown',
                'body_part_confidence': 0.0,
                'has_fracture': False,
                'fracture_confidence': 0.0,
                'fracture_probability': 0.0
            }
        
        try:
            # Preprocess image
            if isinstance(image, Image.Image):
                image = image.resize((224, 224))
                image_array = np.array(image) / 255.0
            else:
                image_array = image / 255.0
            
            # Ensure RGB
            if len(image_array.shape) == 2:  # Grayscale
                image_array = np.stack([image_array] * 3, axis=-1)
            elif image_array.shape[2] == 4:  # RGBA
                image_array = image_array[:, :, :3]
            
            # Add batch dimension
            if len(image_array.shape) == 3:
                image_array = np.expand_dims(image_array, axis=0)
            
            # Predict
            predictions = self.model.predict(image_array, verbose=0)
            
            body_part_probs = predictions[0][0]
            fracture_prob = predictions[1][0][0]
            
            # Get body part
            body_part_idx = np.argmax(body_part_probs)
            body_part = self.body_part_encoder.inverse_transform([body_part_idx])[0]
            body_part_confidence = float(body_part_probs[body_part_idx])
            
            # Get fracture status
            has_fracture = fracture_prob > 0.5
            fracture_confidence = float(fracture_prob if has_fracture else (1 - fracture_prob))
            
            return {
                'body_part': body_part.title(),
                'body_part_confidence': body_part_confidence,
                'has_fracture': bool(has_fracture),
                'fracture_confidence': fracture_confidence,
                'fracture_probability': float(fracture_prob),
                'error': None
            }
            
        except Exception as e:
            return {
                'error': f'Analysis error: {str(e)}',
                'body_part': 'Unknown',
                'body_part_confidence': 0.0,
                'has_fracture': False,
                'fracture_confidence': 0.0,
                'fracture_probability': 0.0
            }

