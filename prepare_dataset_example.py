"""
Example script to help prepare your dataset
Shows how to organize X-Ray images for training
"""

import os
import shutil
from pathlib import Path

def create_dataset_structure(base_path='xray_dataset'):
    """Create the recommended folder structure"""
    body_parts = ['chest', 'arm', 'leg', 'hand', 'foot', 'spine']
    conditions = ['normal', 'fracture']
    
    print(f"Creating dataset structure at: {base_path}")
    
    for body_part in body_parts:
        for condition in conditions:
            folder_path = os.path.join(base_path, body_part, condition)
            os.makedirs(folder_path, exist_ok=True)
            print(f"  Created: {folder_path}")
    
    print(f"\n✓ Folder structure created!")
    print(f"\nNow place your X-Ray images in the appropriate folders:")
    print(f"  {base_path}/chest/normal/     - Chest X-Rays without fractures")
    print(f"  {base_path}/chest/fracture/  - Chest X-Rays with fractures")
    print(f"  ... and so on for other body parts")

def check_dataset(base_path='xray_dataset'):
    """Check if dataset is properly organized"""
    print(f"Checking dataset at: {base_path}")
    
    if not os.path.exists(base_path):
        print(f"✗ Dataset folder '{base_path}' not found!")
        print(f"\nRun this script to create the structure:")
        print(f"  python prepare_dataset_example.py")
        return False
    
    body_parts = [d for d in os.listdir(base_path) 
                 if os.path.isdir(os.path.join(base_path, d))]
    
    if not body_parts:
        print(f"✗ No body part folders found!")
        return False
    
    print(f"✓ Found {len(body_parts)} body parts: {body_parts}")
    
    total_images = 0
    for body_part in body_parts:
        body_part_path = os.path.join(base_path, body_part)
        
        if os.path.isdir(os.path.join(body_part_path, 'normal')):
            # Structured format
            normal_path = os.path.join(body_part_path, 'normal')
            fracture_path = os.path.join(body_part_path, 'fracture')
            
            normal_count = len([f for f in os.listdir(normal_path) 
                               if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            fracture_count = len([f for f in os.listdir(fracture_path) 
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) if os.path.exists(fracture_path) else 0
            
            print(f"  {body_part}: {normal_count} normal, {fracture_count} fracture")
            total_images += normal_count + fracture_count
        else:
            # Flat format
            images = [f for f in os.listdir(body_part_path) 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            print(f"  {body_part}: {len(images)} images")
            total_images += len(images)
    
    print(f"\n✓ Total images found: {total_images}")
    
    if total_images < 50:
        print(f"\n⚠ Warning: Very few images ({total_images}). For better results, aim for 200+ images.")
    elif total_images < 200:
        print(f"\n✓ Good start ({total_images} images). More images will improve accuracy.")
    else:
        print(f"\n✓ Excellent! ({total_images} images) - Good for training.")
    
    return True

def main():
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'create':
        create_dataset_structure()
    else:
        if check_dataset():
            print("\n" + "="*60)
            print("Dataset is ready for training!")
            print("="*60)
            print("\nRun training with:")
            print("  python train_xray_with_dataset.py")
        else:
            print("\n" + "="*60)
            print("Create dataset structure?")
            print("="*60)
            print("\nRun:")
            print("  python prepare_dataset_example.py create")

if __name__ == "__main__":
    main()

