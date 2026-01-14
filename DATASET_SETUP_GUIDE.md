# X-Ray Dataset Setup Guide

## Dataset Folder Structure

Organize your X-Ray images in one of these formats:

### Option 1: Structured Format (Recommended)

```
xray_dataset/
├── chest/
│   ├── normal/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── fracture/
│       ├── image1.jpg
│       ├── image2.jpg
│       └── ...
├── arm/
│   ├── normal/
│   └── fracture/
├── leg/
│   ├── normal/
│   └── fracture/
├── hand/
│   ├── normal/
│   └── fracture/
├── foot/
│   ├── normal/
│   └── fracture/
└── spine/
    ├── normal/
    └── fracture/
```

### Option 2: Flat Format

```
xray_dataset/
├── chest/
│   ├── chest_normal_001.jpg
│   ├── chest_fracture_001.jpg
│   └── ...
├── arm/
│   ├── arm_normal_001.jpg
│   ├── arm_fracture_001.jpg
│   └── ...
└── ...
```

Filenames should contain words like: `fracture`, `broken`, `break`, or `fx` to indicate fractures.

## Supported Image Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- TIFF (.tiff)

## Where to Get Datasets

### Public Medical Datasets:

1. **MURA (Musculoskeletal Radiographs)**
   - Large dataset of bone X-Rays
   - Download from: https://stanfordmlgroup.github.io/competitions/mura/

2. **Chest X-Ray Datasets**
   - Various chest X-Ray collections
   - Search for "chest X-Ray dataset" on Kaggle

3. **Bone Fracture Datasets**
   - Search Kaggle for "bone fracture X-Ray"
   - Various research datasets available

4. **Custom Dataset**
   - Use your own X-Ray images
   - Organize them in the structure above

## Training with Your Dataset

1. **Organize your images** in the folder structure above
2. **Place them in** `xray_dataset/` folder (or specify custom path)
3. **Run training:**
   ```bash
   python train_xray_with_dataset.py
   ```
   
   Or with custom path:
   ```bash
   python train_xray_with_dataset.py path/to/your/dataset
   ```

## Dataset Requirements

- **Minimum:** 50-100 images per body part/condition combination
- **Recommended:** 200+ images per combination for better accuracy
- **Image size:** Any (will be resized to 224x224 automatically)
- **Format:** RGB or grayscale (will be converted automatically)

## Tips for Better Results

1. **Balanced dataset:** Try to have similar number of normal and fracture images
2. **Multiple body parts:** Include variety of body parts
3. **Image quality:** Use clear, well-lit X-Ray images
4. **More data = better:** More images generally improve accuracy

## Example: Using MURA Dataset

1. Download MURA dataset
2. Organize into structure:
   ```
   xray_dataset/
   ├── hand/
   │   ├── normal/
   │   └── fracture/
   ├── forearm/
   │   ├── normal/
   │   └── fracture/
   └── ...
   ```
3. Run training script

## Troubleshooting

**"No images found"**
- Check folder structure matches the guide
- Verify image file extensions are supported
- Ensure images are readable (not corrupted)

**"Dataset folder not found"**
- Create `xray_dataset` folder in the project directory
- Or specify full path: `python train_xray_with_dataset.py C:/path/to/dataset`

**Low accuracy**
- Add more training images
- Ensure balanced dataset (similar normal/fracture counts)
- Check image quality

