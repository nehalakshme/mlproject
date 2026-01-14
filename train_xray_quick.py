"""
Quick X-Ray Model Training - Faster version
Trains with fewer samples and epochs for quicker results
"""

import numpy as np
import os
from PIL import Image, ImageDraw
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Reduce TensorFlow verbosity
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')

class XRayDataGenerator:
    """Generate synthetic X-Ray training data"""
    
    def __init__(self):
        self.body_parts = ['chest', 'arm', 'leg', 'hand', 'foot', 'spine']
        self.image_size = (224, 224)
        
    def generate_synthetic_xray(self, body_part, has_fracture=False):
        """Generate synthetic X-Ray image"""
        img = Image.new('RGB', self.image_size, color='black')
        draw = ImageDraw.Draw(img)
        bone_color = (200, 200, 200)
        fracture_color = (255, 100, 100) if has_fracture else bone_color
        
        if body_part == 'chest':
            for i in range(12):
                y = 50 + i * 15
                draw.ellipse([80, y-3, 144, y+3], fill=bone_color)
            draw.rectangle([110, 40, 114, 180], fill=bone_color)
            if has_fracture:
                draw.line([112, 90, 112, 110], fill=fracture_color, width=3)
        elif body_part == 'arm':
            draw.rectangle([100, 30, 108, 180], fill=bone_color)
            draw.rectangle([95, 180, 99, 200], fill=bone_color)
            draw.rectangle([109, 180, 113, 200], fill=bone_color)
            if has_fracture:
                draw.line([104, 100, 104, 120], fill=fracture_color, width=3)
        elif body_part == 'leg':
            draw.rectangle([105, 20, 111, 140], fill=bone_color)
            draw.rectangle([103, 140, 107, 200], fill=bone_color)
            draw.rectangle([109, 140, 113, 200], fill=bone_color)
            if has_fracture:
                draw.line([105, 80, 105, 100], fill=fracture_color, width=3)
        elif body_part == 'hand':
            for i in range(5):
                x = 80 + i * 15
                draw.rectangle([x, 100, x+4, 180], fill=bone_color)
                draw.rectangle([x, 180, x+4, 200], fill=bone_color)
            if has_fracture:
                draw.line([87, 140, 87, 160], fill=fracture_color, width=2)
        elif body_part == 'foot':
            for i in range(5):
                x = 80 + i * 15
                draw.rectangle([x, 120, x+4, 200], fill=bone_color)
            if has_fracture:
                draw.line([87, 160, 87, 180], fill=fracture_color, width=2)
        elif body_part == 'spine':
            for i in range(10):
                y = 30 + i * 18
                draw.rectangle([100, y, 124, y+12], fill=bone_color)
            if has_fracture:
                draw.line([112, 100, 112, 120], fill=fracture_color, width=3)
        
        img_array = np.array(img)
        noise = np.random.normal(0, 10, img_array.shape).astype(np.uint8)
        img_array = np.clip(img_array.astype(int) + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(img_array)
    
    def generate_dataset(self, n_samples=1000):
        """Generate training dataset - reduced for speed"""
        print(f"Generating {n_samples} synthetic X-Ray images...")
        X_images = []
        y_body_part = []
        y_fracture = []
        
        for i in range(n_samples):
            body_part = np.random.choice(self.body_parts)
            has_fracture = np.random.random() < 0.3
            img = self.generate_synthetic_xray(body_part, has_fracture)
            img_array = np.array(img) / 255.0
            X_images.append(img_array)
            y_body_part.append(body_part)
            y_fracture.append(1 if has_fracture else 0)
            if (i + 1) % 200 == 0:
                print(f"  Generated {i + 1}/{n_samples} images...")
        
        return np.array(X_images), np.array(y_body_part), np.array(y_fracture)

class XRayModel:
    """X-Ray Analysis CNN Model"""
    
    def __init__(self, num_body_parts=6):
        self.num_body_parts = num_body_parts
        self.model = None
        self.body_part_encoder = LabelEncoder()
        
    def build_model(self, input_shape=(224, 224, 3)):
        """Build simplified CNN model for faster training"""
        inputs = keras.Input(shape=input_shape)
        x = layers.Conv2D(32, (3, 3), activation='relu')(inputs)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(64, (3, 3), activation='relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Conv2D(128, (3, 3), activation='relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        
        body_part_output = layers.Dense(self.num_body_parts, activation='softmax', name='body_part')(x)
        fracture_output = layers.Dense(1, activation='sigmoid', name='fracture')(x)
        
        self.model = models.Model(inputs=inputs, outputs=[body_part_output, fracture_output])
        return self.model
    
    def compile_model(self):
        """Compile the model"""
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={'body_part': 'sparse_categorical_crossentropy', 'fracture': 'binary_crossentropy'},
            metrics={'body_part': 'accuracy', 'fracture': 'accuracy'}
        )
    
    def train(self, X_train, y_body_train, y_fracture_train, X_val, y_body_val, y_fracture_val, epochs=15, batch_size=32):
        """Train the model"""
        self.body_part_encoder.fit(y_body_train)
        y_body_train_encoded = self.body_part_encoder.transform(y_body_train)
        y_body_val_encoded = self.body_part_encoder.transform(y_body_val)
        
        datagen = ImageDataGenerator(rotation_range=10, width_shift_range=0.1, height_shift_range=0.1, horizontal_flip=True)
        
        history = self.model.fit(
            datagen.flow(X_train, {'body_part': y_body_train_encoded, 'fracture': y_fracture_train}, batch_size=batch_size),
            steps_per_epoch=max(1, len(X_train) // batch_size),
            epochs=epochs,
            validation_data=(X_val, {'body_part': y_body_val_encoded, 'fracture': y_fracture_val}),
            verbose=1
        )
        return history
    
    def evaluate(self, X_test, y_body_test, y_fracture_test):
        """Evaluate the model"""
        y_body_test_encoded = self.body_part_encoder.transform(y_body_test)
        return self.model.evaluate(X_test, {'body_part': y_body_test_encoded, 'fracture': y_fracture_test}, verbose=0)
    
    def save(self, filepath='xray_model.h5', config_path='xray_model_config.json'):
        """Save model and configuration"""
        self.model.save(filepath)
        config = {'body_parts': list(self.body_part_encoder.classes_), 'num_body_parts': self.num_body_parts}
        with open(config_path, 'w') as f:
            json.dump(config, f)
        print(f"Model saved to {filepath}")

def main():
    print("="*80)
    print("QUICK X-RAY MODEL TRAINING")
    print("="*80)
    print("\nUsing reduced dataset for faster training...")
    
    generator = XRayDataGenerator()
    X, y_body, y_fracture = generator.generate_dataset(n_samples=1000)
    
    X_train, X_temp, y_body_train, y_body_temp, y_fracture_train, y_fracture_temp = train_test_split(
        X, y_body, y_fracture, test_size=0.3, random_state=42
    )
    X_val, X_test, y_body_val, y_body_test, y_fracture_val, y_fracture_test = train_test_split(
        X_temp, y_body_temp, y_fracture_temp, test_size=0.5, random_state=42
    )
    
    print(f"\nTraining: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    model = XRayModel(num_body_parts=len(generator.body_parts))
    model.build_model()
    model.compile_model()
    
    print("\nTraining model (15 epochs, ~3-5 minutes)...")
    model.train(X_train, y_body_train, y_fracture_train, X_val, y_body_val, y_fracture_val, epochs=15)
    
    test_results = model.evaluate(X_test, y_body_test, y_fracture_test)
    print(f"\nBody Part Accuracy: {test_results[3]:.1%}")
    print(f"Fracture Detection Accuracy: {test_results[4]:.1%}")
    
    model.save()
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)

if __name__ == "__main__":
    main()


