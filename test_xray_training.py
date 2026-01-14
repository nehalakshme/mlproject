"""
Quick test script to check if X-Ray training will work
"""

import sys

def test_imports():
    """Test if all required packages are available"""
    print("Testing imports...")
    
    issues = []
    
    try:
        import numpy as np
        print("  [OK] numpy")
    except ImportError:
        print("  [MISSING] numpy")
        issues.append("numpy")
    
    try:
        from PIL import Image
        print("  [OK] Pillow")
    except ImportError:
        print("  [MISSING] Pillow")
        issues.append("Pillow")
    
    try:
        import sklearn
        print("  [OK] scikit-learn")
    except ImportError:
        print("  [MISSING] scikit-learn")
        issues.append("scikit-learn")
    
    try:
        import tensorflow as tf
        print(f"  [OK] tensorflow (version: {tf.__version__})")
    except ImportError:
        print("  [MISSING] tensorflow")
        issues.append("tensorflow")
    
    return issues

def test_basic_functionality():
    """Test basic functionality"""
    print("\nTesting basic functionality...")
    
    try:
        import numpy as np
        from PIL import Image
        
        # Test image generation
        img = Image.new('RGB', (224, 224), color='black')
        print("  [OK] Image creation works")
        
        # Test numpy
        arr = np.array(img)
        print(f"  [OK] NumPy works (array shape: {arr.shape})")
        
        return True
    except Exception as e:
        print(f"  [FAILED] Basic functionality test failed: {e}")
        return False

def main():
    print("="*60)
    print("X-RAY TRAINING PRE-FLIGHT CHECK")
    print("="*60)
    
    issues = test_imports()
    basic_ok = test_basic_functionality()
    
    print("\n" + "="*60)
    if not issues and basic_ok:
        print("[SUCCESS] ALL CHECKS PASSED")
        print("="*60)
        print("\nYou can proceed with training:")
        print("  python train_xray_model.py")
        return True
    else:
        print("[ERROR] ISSUES FOUND")
        print("="*60)
        if issues:
            print("\nMissing packages:")
            for pkg in issues:
                print(f"  - {pkg}")
            print("\nInstall with:")
            print(f"  pip install {' '.join(issues)}")
        if not basic_ok:
            print("\nBasic functionality test failed. Check error messages above.")
        return False

if __name__ == "__main__":
    main()

