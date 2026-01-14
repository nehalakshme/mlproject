"""
X-Ray Analysis Model Training
Trains a CNN to detect body parts and fractures in X-Ray images
"""

import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available. Installing...")
    print("Please run: pip install tensorflow")

class XRayDataGenerator:
    """Generate synthetic X-Ray training data"""
    
    def __init__(self):
        self.body_parts = ['chest', 'arm', 'leg', 'hand', 'foot', 'spine']
        self.conditions = ['normal', 'fracture']
        self.image_size = (224, 224)
        
    def generate_synthetic_xray(self, body_part, has_fracture=False):
        """Generate synthetic X-Ray image"""
        img = Image.new('RGB', self.image_size, color='black')
        draw = ImageDraw.Draw(img)
        
        # Base bone structure (white/gray)
        bone_color = (200, 200, 200)
        fracture_color = (255, 100, 100) if has_fracture else bone_color
        
        if body_part == 'chest':
            # Draw ribcage
            for i in range(12):
                y = 50 + i * 15
                draw.ellipse([80, y-3, 144, y+3], fill=bone_color)
            # Draw spine
            draw.rectangle([110, 40, 114, 180], fill=bone_color)
            if has_fracture:
                # Add fracture line
                draw.line([112, 90, 112, 110], fill=fracture_color, width=3)
                
        elif body_part == 'arm':
            # Draw humerus
            draw.rectangle([100, 30, 108, 180], fill=bone_color)
            # Draw radius and ulna
            draw.rectangle([95, 180, 99, 200], fill=bone_color)
            draw.rectangle([109, 180, 113, 200], fill=bone_color)
            if has_fracture:
                draw.line([104, 100, 104, 120], fill=fracture_color, width=3)
                
        elif body_part == 'leg':
            # Draw femur
            draw.rectangle([105, 20, 111, 140], fill=bone_color)
            # Draw tibia and fibula
            draw.rectangle([103, 140, 107, 200], fill=bone_color)
            draw.rectangle([109, 140, 113, 200], fill=bone_color)
            if has_fracture:
                draw.line([105, 80, 105, 100], fill=fracture_color, width=3)
                
        elif body_part == 'hand':
            # Draw metacarpals
            for i in range(5):
                x = 80 + i * 15
                draw.rectangle([x, 100, x+4, 180], fill=bone_color)
            # Draw phalanges
            for i in range(5):
                x = 80 + i * 15
                draw.rectangle([x, 180, x+4, 200], fill=bone_color)
            if has_fracture:
                draw.line([87, 140, 87, 160], fill=fracture_color, width=2)
                
        elif body_part == 'foot':
            # Draw metatarsals
            for i in range(5):
                x = 80 + i * 15
                draw.rectangle([x, 120, x+4, 200], fill=bone_color)
            if has_fracture:
                draw.line([87, 160, 87, 180], fill=fracture_color, width=2)
                
        elif body_part == 'spine':
            # Draw vertebrae
            for i in range(10):
                y = 30 + i * 18
                draw.rectangle([100, y, 124, y+12], fill=bone_color)
            if has_fracture:
                draw.line([112, 100, 112, 120], fill=fracture_color, width=3)
        
        # Add noise for realism
        img_array = np.array(img)
        noise = np.random.normal(0, 10, img_array.shape).astype(np.uint8)
        img_array = np.clip(img_array.astype(int) + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)
        
        return img
    
    def generate_dataset(self, n_samples=2000):
        """Generate training dataset"""
        print(f"Generating {n_samples} synthetic X-Ray images...")
        
        X_images = []
        y_body_part = []
        y_fracture = []
        
        for i in range(n_samples):
            body_part = np.random.choice(self.body_parts)
            has_fracture = np.random.random() < 0.3  # 30% have fractures
            
            img = self.generate_synthetic_xray(body_part, has_fracture)
            img_array = np.array(img) / 255.0  # Normalize
            
            X_images.append(img_array)
            y_body_part.append(body_part)
            y_fracture.append(1 if has_fracture else 0)
            
            if (i + 1) % 500 == 0:
                print(f"  Generated {i + 1}/{n_samples} images...")
        
        X_images = np.array(X_images)
        y_body_part = np.array(y_body_part)
        y_fracture = np.array(y_fracture)
        
        return X_images, y_body_part, y_fracture


class XRayModel:
    """X-Ray Analysis CNN Model"""
    
    def __init__(self, num_body_parts=6):
        self.num_body_parts = num_body_parts
        self.model = None
        self.body_part_encoder = LabelEncoder()
        
    def build_model(self, input_shape=(224, 224, 3)):
        """Build multi-output CNN model"""
        inputs = keras.Input(shape=input_shape)
        
        # Base CNN layers
        x = layers.Conv2D(32, (3, 3), activation='relu')(inputs)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(64, (3, 3), activation='relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(128, (3, 3), activation='relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(256, (3, 3), activation='relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        
        # Body part classification head
        body_part_output = layers.Dense(self.num_body_parts, activation='softmax', name='body_part')(x)
        
        # Fracture detection head
        fracture_output = layers.Dense(1, activation='sigmoid', name='fracture')(x)
        
        # Create model
        self.model = models.Model(inputs=inputs, outputs=[body_part_output, fracture_output])
        
        return self.model
    
    def compile_model(self):
        """Compile the model"""
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={
                'body_part': 'sparse_categorical_crossentropy',
                'fracture': 'binary_crossentropy'
            },
            metrics={
                'body_part': 'accuracy',
                'fracture': 'accuracy'
            }
        )
    
    def train(self, X_train, y_body_train, y_fracture_train, 
              X_val, y_body_val, y_fracture_val, epochs=50, batch_size=32):
        """Train the model"""
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Epochs: {epochs}, Batch size: {batch_size}")
        
        try:
            # Fit encoder
            self.body_part_encoder.fit(y_body_train)
            y_body_train_encoded = self.body_part_encoder.transform(y_body_train)
            y_body_val_encoded = self.body_part_encoder.transform(y_body_val)
            
            # Data augmentation
            datagen = ImageDataGenerator(
                rotation_range=10,
                width_shift_range=0.1,
                height_shift_range=0.1,
                horizontal_flip=True,
                zoom_range=0.1
            )
            
            # Prepare data
            train_data = datagen.flow(
                X_train, 
                {'body_part': y_body_train_encoded, 'fracture': y_fracture_train}, 
                batch_size=batch_size
            )
            
            val_data = {
                'body_part': y_body_val_encoded,
                'fracture': y_fracture_val
            }
            
            # Training with callbacks
            callbacks = [
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=5,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=3,
                    min_lr=0.0001
                )
            ]
            
            # Training
            history = self.model.fit(
                train_data,
                steps_per_epoch=max(1, len(X_train) // batch_size),
                epochs=epochs,
                validation_data=(X_val, val_data),
                callbacks=callbacks,
                verbose=1
            )
            
            return history
            
        except Exception as e:
            print(f"Error during training: {e}")
            raise
    
    def evaluate(self, X_test, y_body_test, y_fracture_test):
        """Evaluate the model"""
        y_body_test_encoded = self.body_part_encoder.transform(y_body_test)
        
        results = self.model.evaluate(
            X_test, 
            {'body_part': y_body_test_encoded, 'fracture': y_fracture_test},
            verbose=0
        )
        
        return results
    
    def predict(self, image):
        """Make predictions on a single image"""
        if isinstance(image, Image.Image):
            image = image.resize((224, 224))
            image = np.array(image) / 255.0
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        predictions = self.model.predict(image, verbose=0)
        
        body_part_probs = predictions[0][0]
        fracture_prob = predictions[1][0][0]
        
        body_part_idx = np.argmax(body_part_probs)
        body_part = self.body_part_encoder.inverse_transform([body_part_idx])[0]
        body_part_confidence = body_part_probs[body_part_idx]
        
        has_fracture = fracture_prob > 0.5
        fracture_confidence = fracture_prob if has_fracture else (1 - fracture_prob)
        
        return {
            'body_part': body_part,
            'body_part_confidence': float(body_part_confidence),
            'has_fracture': bool(has_fracture),
            'fracture_confidence': float(fracture_confidence),
            'fracture_probability': float(fracture_prob)
        }
    
    def save(self, filepath='xray_model.h5', config_path='xray_model_config.json'):
        """Save model and configuration"""
        self.model.save(filepath)
        
        config = {
            'body_parts': list(self.body_part_encoder.classes_),
            'num_body_parts': self.num_body_parts
        }
        
        with open(config_path, 'w') as f:
            json.dump(config, f)
        
        print(f"Model saved to {filepath}")
        print(f"Config saved to {config_path}")
    
    def load(self, filepath='xray_model.h5', config_path='xray_model_config.json'):
        """Load model and configuration"""
        self.model = keras.models.load_model(filepath)
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.body_part_encoder.fit(config['body_parts'])
        self.num_body_parts = config['num_body_parts']
        
        print(f"Model loaded from {filepath}")


def main():
    """Main training function"""
    if not TENSORFLOW_AVAILABLE:
        print("="*80)
        print("ERROR: TensorFlow is required")
        print("="*80)
        print("\nPlease install TensorFlow:")
        print("  pip install tensorflow")
        print("\nOr install all requirements:")
        print("  pip install tensorflow Pillow scikit-learn numpy")
        return False
    
    try:
        print("="*80)
        print("X-RAY ANALYSIS MODEL TRAINING")
        print("="*80)
        
        # Generate synthetic data
        print("\n[1/5] Generating training data...")
        generator = XRayDataGenerator()
        X, y_body, y_fracture = generator.generate_dataset(n_samples=2000)
        print(f"✓ Generated {len(X)} training images")
        
        # Split data
        print("\n[2/5] Splitting data...")
        X_train, X_temp, y_body_train, y_body_temp, y_fracture_train, y_fracture_temp = train_test_split(
            X, y_body, y_fracture, test_size=0.3, random_state=42
        )
        X_val, X_test, y_body_val, y_body_test, y_fracture_val, y_fracture_test = train_test_split(
            X_temp, y_body_temp, y_fracture_temp, test_size=0.5, random_state=42
        )
        
        print(f"✓ Data split complete:")
        print(f"    Training: {len(X_train)} samples")
        print(f"    Validation: {len(X_val)} samples")
        print(f"    Test: {len(X_test)} samples")
        
        # Build and train model
        print("\n[3/5] Building model...")
        model = XRayModel(num_body_parts=len(generator.body_parts))
        model.build_model()
        model.compile_model()
        print("✓ Model built and compiled")
        
        print("\nModel Architecture:")
        try:
            model.model.summary()
        except:
            print("  (Summary not available)")
        
        # Train
        print("\n[4/5] Training model (this may take 5-10 minutes)...")
        print("="*80)
        history = model.train(
            X_train, y_body_train, y_fracture_train,
            X_val, y_body_val, y_fracture_val,
            epochs=20,  # Reduced for faster training
            batch_size=32
        )
        print("="*80)
        print("✓ Training complete")
        
        # Evaluate
        print("\n[5/5] Evaluating model...")
        test_results = model.evaluate(X_test, y_body_test, y_fracture_test)
        
        print(f"\n✓ Test Results:")
        print(f"    Body Part Accuracy: {test_results[3]:.3f} ({test_results[3]*100:.1f}%)")
        print(f"    Fracture Detection Accuracy: {test_results[4]:.3f} ({test_results[4]*100:.1f}%)")
        
        # Save model
        print("\nSaving model...")
        model.save()
        print("✓ Model saved successfully")
        
        print("\n" + "="*80)
        print("TRAINING COMPLETE!")
        print("="*80)
        print(f"\nModel Performance:")
        print(f"  Body Part Classification: {test_results[3]:.1%} accuracy")
        print(f"  Fracture Detection: {test_results[4]:.1%} accuracy")
        print("\n✓ Model ready for use in X-Ray Analyzer!")
        return True
        
    except ImportError as e:
        print(f"\n❌ Import Error: {e}")
        print("\nPlease install missing dependencies:")
        print("  pip install tensorflow Pillow scikit-learn numpy")
        return False
    except Exception as e:
        print(f"\n❌ Training Error: {e}")
        import traceback
        print("\nFull error details:")
        traceback.print_exc()
        print("\n" + "="*80)
        print("TROUBLESHOOTING")
        print("="*80)
        print("\nCommon issues:")
        print("1. TensorFlow not installed: pip install tensorflow")
        print("2. Out of memory: Reduce n_samples in generate_dataset()")
        print("3. CUDA/GPU issues: TensorFlow will use CPU automatically")
        print("\nTry running with reduced data:")
        print("  Change n_samples=2000 to n_samples=1000 in the code")
        return False


if __name__ == "__main__":
    main()

