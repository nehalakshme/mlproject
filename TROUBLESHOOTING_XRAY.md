# X-Ray Training Troubleshooting Guide

## Common Issues and Solutions

### Issue 1: "TensorFlow not available"

**Solution:**
```bash
pip install tensorflow
```

Or install all dependencies at once:
```bash
pip install tensorflow Pillow scikit-learn numpy
```

### Issue 2: "Training failed" or Import Errors

**Step 1: Check dependencies**
```bash
python test_xray_training.py
```

This will tell you what's missing.

**Step 2: Install missing packages**
```bash
pip install tensorflow Pillow scikit-learn numpy
```

### Issue 3: Out of Memory Errors

**Solution:** Reduce training data size

Edit `train_xray_model.py`, find this line:
```python
X, y_body, y_fracture = generator.generate_dataset(n_samples=2000)
```

Change to:
```python
X, y_body, y_fracture = generator.generate_dataset(n_samples=1000)
```

### Issue 4: CUDA/GPU Issues

**Solution:** TensorFlow will automatically use CPU if GPU is not available. This is fine, training will just be slower.

### Issue 5: Python Version Issues

**Requirement:** Python 3.8 or higher

Check your version:
```bash
python --version
```

## Step-by-Step Setup

1. **Install dependencies:**
   ```bash
   pip install tensorflow Pillow scikit-learn numpy
   ```

2. **Test setup:**
   ```bash
   python test_xray_training.py
   ```

3. **Train model:**
   ```bash
   python train_xray_model.py
   ```

   Or use the setup script:
   ```bash
   python setup_xray_model.py
   ```

## Expected Training Time

- **With GPU:** 2-5 minutes
- **With CPU:** 5-15 minutes
- **With reduced data (1000 samples):** 3-8 minutes

## What Gets Created

After successful training:
- `xray_model.h5` - The trained model
- `xray_model_config.json` - Model configuration

## Still Having Issues?

1. Check the full error message
2. Run `python test_xray_training.py` to see what's missing
3. Make sure you have Python 3.8+
4. Try installing TensorFlow separately: `pip install tensorflow --upgrade`


