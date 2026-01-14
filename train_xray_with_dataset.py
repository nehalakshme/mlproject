"""
X-Ray Model Training with Real Dataset
Supports multiple dataset formats and sources
"""

import numpy as np
import os
from PIL import Image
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
    print("ERROR: TensorFlow required. Install with: pip install tensorflow")

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


class XRayDatasetLoader:
    """Load X-Ray images from various dataset formats"""
    
    def __init__(self, dataset_path='xray_dataset'):
        self.dataset_path = dataset_path
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
    def load_from_folder_structure(self):
        """
        Load dataset from folder structure:
        xray_dataset/
            chest/
                normal/
                fracture/
            arm/
                normal/
                fracture/
            ...
        """
        print(f"Loading dataset from: {self.dataset_path}")
        
        X_images = []
        y_body_part = []
        y_fracture = []
        
        if not os.path.exists(self.dataset_path):
            print(f"ERROR: Dataset folder '{self.dataset_path}' not found!")
            print("\nExpected folder structure:")
            print("xray_dataset/")
            print("  chest/")
            print("    normal/")
            print("    fracture/")
            print("  arm/")
            print("    normal/")
            print("    fracture/")
            print("  ...")
            return None, None, None
        
        body_parts = [d for d in os.listdir(self.dataset_path) 
                     if os.path.isdir(os.path.join(self.dataset_path, d))]
        
        if not body_parts:
            print(f"ERROR: No body part folders found in {self.dataset_path}")
            return None, None, None
        
        print(f"Found body parts: {body_parts}")
        
        for body_part in body_parts:
            body_part_path = os.path.join(self.dataset_path, body_part)
            
            # Check for normal/fracture subfolders
            if os.path.isdir(os.path.join(body_part_path, 'normal')):
                # Structured format: body_part/normal/ and body_part/fracture/
                for condition in ['normal', 'fracture']:
                    condition_path = os.path.join(body_part_path, condition)
                    if not os.path.exists(condition_path):
                        continue
                    
                    has_fracture = (condition == 'fracture')
                    image_paths = self._load_images_from_folder(condition_path)
                    
                    for img_path in image_paths:
                        img = self._load_image(img_path)
                        if img is not None:
                            X_images.append(img)
                            y_body_part.append(body_part)
                            y_fracture.append(1 if has_fracture else 0)
            
            else:
                # Flat format: all images in body_part folder
                # Try to infer fracture from filename
                image_paths = self._load_images_from_folder(body_part_path)
                for img_path in image_paths:
                    filename = os.path.basename(img_path).lower()
                    has_fracture = any(word in filename for word in ['fracture', 'broken', 'break', 'fx'])
                    
                    img = self._load_image(img_path)
                    if img is not None:
                        X_images.append(img)
                        y_body_part.append(body_part)
                        y_fracture.append(1 if has_fracture else 0)
        
        if len(X_images) == 0:
            print("ERROR: No images found in dataset!")
            return None, None, None
        
        print(f"\nLoaded {len(X_images)} images")
        print(f"Body parts: {set(y_body_part)}")
        print(f"Fractures: {sum(y_fracture)}, Normal: {len(y_fracture) - sum(y_fracture)}")
        
        return np.array(X_images), np.array(y_body_part), np.array(y_fracture)
    
    def _load_images_from_folder(self, folder_path):
        """Get list of image file paths from folder"""
        image_paths = []
        for filename in os.listdir(folder_path):
            if any(filename.lower().endswith(ext) for ext in self.supported_formats):
                image_paths.append(os.path.join(folder_path, filename))
        return image_paths
    
    def _load_image(self, image_path, target_size=(224, 224)):
        """Load and preprocess a single image"""
        try:
            img = Image.open(image_path)
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize
            img = img.resize(target_size)
            
            # Normalize to [0, 1]
            img_array = np.array(img) / 255.0
            
            return img_array
        except Exception as e:
            print(f"Warning: Could not load {image_path}: {e}")
            return None
    
    def download_sample_dataset(self):
        """Download a sample dataset (placeholder - user should provide their own)"""
        print("To use a real dataset, please:")
        print("1. Download X-Ray images from a medical dataset")
        print("2. Organize them in the folder structure shown above")
        print("3. Place them in the 'xray_dataset' folder")
        print("\nRecommended datasets:")
        print("- MURA (Musculoskeletal Radiographs)")
        print("- Chest X-Ray datasets")
        print("- Bone fracture datasets")
        return False


class XRayModel:
    """X-Ray Analysis CNN Model"""
    
    def __init__(self, num_body_parts=6):
        self.num_body_parts = num_body_parts
        self.model = None
        self.body_part_encoder = LabelEncoder()
        
    def build_model(self, input_shape=(224, 224, 3)):
        """Build CNN model"""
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
        
        # Multi-output heads
        body_part_output = layers.Dense(self.num_body_parts, activation='softmax', name='body_part')(x)
        fracture_output = layers.Dense(1, activation='sigmoid', name='fracture')(x)
        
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
              X_val, y_body_val, y_fracture_val, epochs=30, batch_size=32):
        """Train the model"""
        print(f"\nTraining samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        
        # Fit encoder
        self.body_part_encoder.fit(y_body_train)
        y_body_train_encoded = self.body_part_encoder.transform(y_body_train)
        y_body_val_encoded = self.body_part_encoder.transform(y_body_val)
        
        # Data augmentation
        datagen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            brightness_range=[0.8, 1.2]
        )
        
        # Callbacks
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
            datagen.flow(X_train, {'body_part': y_body_train_encoded, 'fracture': y_fracture_train}, 
                        batch_size=batch_size),
            steps_per_epoch=max(1, len(X_train) // batch_size),
            epochs=epochs,
            validation_data=(X_val, {'body_part': y_body_val_encoded, 'fracture': y_fracture_val}),
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate(self, X_test, y_body_test, y_fracture_test):
        """Evaluate the model"""
        y_body_test_encoded = self.body_part_encoder.transform(y_body_test)
        return self.model.evaluate(
            X_test, 
            {'body_part': y_body_test_encoded, 'fracture': y_fracture_test},
            verbose=0
        )
    
    def save(self, filepath='xray_model.h5', config_path='xray_model_config.json'):
        """Save model and configuration"""
        self.model.save(filepath)
        
        config = {
            'body_parts': list(self.body_part_encoder.classes_),
            'num_body_parts': self.num_body_parts
        }
        
        with open(config_path, 'w') as f:
            json.dump(config, f)
        
        print(f"\nModel saved to {filepath}")
        print(f"Config saved to {config_path}")


def main():
    """Main training function"""
    if not TENSORFLOW_AVAILABLE:
        print("ERROR: TensorFlow required. Install with: pip install tensorflow")
        return
    
    print("="*80)
    print("X-RAY MODEL TRAINING WITH REAL DATASET")
    print("="*80)
    
    # Load dataset
    dataset_path = 'xray_dataset'
    if len(os.sys.argv) > 1:
        dataset_path = os.sys.argv[1]
    
    loader = XRayDatasetLoader(dataset_path)
    X, y_body, y_fracture = loader.load_from_folder_structure()
    
    if X is None:
        print("\n" + "="*80)
        print("DATASET NOT FOUND")
        print("="*80)
        print("\nPlease organize your X-Ray images in this structure:")
        print(f"\n{dataset_path}/")
        print("  chest/")
        print("    normal/")
        print("      image1.jpg")
        print("      image2.jpg")
        print("    fracture/")
        print("      image1.jpg")
        print("  arm/")
        print("    normal/")
        print("    fracture/")
        print("  leg/")
        print("    normal/")
        print("    fracture/")
        print("  ...")
        print("\nOr use a flat structure where filenames indicate fractures:")
        print(f"{dataset_path}/")
        print("  chest/")
        print("    chest_normal_1.jpg")
        print("    chest_fracture_1.jpg")
        print("  ...")
        return
    
    # Split data
    print("\n" + "="*80)
    print("PREPARING DATA")
    print("="*80)
    
    X_train, X_temp, y_body_train, y_body_temp, y_fracture_train, y_fracture_temp = train_test_split(
        X, y_body, y_fracture, test_size=0.3, random_state=42, stratify=y_fracture
    )
    X_val, X_test, y_body_val, y_body_test, y_fracture_val, y_fracture_test = train_test_split(
        X_temp, y_body_temp, y_fracture_temp, test_size=0.5, random_state=42, stratify=y_fracture_temp
    )
    
    print(f"Training: {len(X_train)} samples")
    print(f"Validation: {len(X_val)} samples")
    print(f"Test: {len(X_test)} samples")
    
    # Build and train model
    print("\n" + "="*80)
    print("BUILDING MODEL")
    print("="*80)
    
    unique_body_parts = len(set(y_body))
    model = XRayModel(num_body_parts=unique_body_parts)
    model.build_model()
    model.compile_model()
    
    print("\nModel Architecture:")
    try:
        model.model.summary()
    except:
        pass
    
    # Train
    print("\n" + "="*80)
    print("TRAINING MODEL")
    print("="*80)
    
    history = model.train(
        X_train, y_body_train, y_fracture_train,
        X_val, y_body_val, y_fracture_val,
        epochs=30,
        batch_size=32
    )
    
    # Evaluate
    print("\n" + "="*80)
    print("EVALUATION")
    print("="*80)
    
    test_results = model.evaluate(X_test, y_body_test, y_fracture_test)
    
    print(f"\nTest Results:")
    print(f"  Body Part Accuracy: {test_results[3]:.3f} ({test_results[3]*100:.1f}%)")
    print(f"  Fracture Detection Accuracy: {test_results[4]:.3f} ({test_results[4]*100:.1f}%)")
    
    # Save model
    model.save()
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"\nModel Performance:")
    print(f"  Body Part Classification: {test_results[3]:.1%} accuracy")
    print(f"  Fracture Detection: {test_results[4]:.1%} accuracy")
    print("\nModel ready for use!")


if __name__ == "__main__":
    main()

