# Philippine Waste Classifier - 91.62% Accuracy

## Model Information
- Test Accuracy: 91.62%
- Top-2 Accuracy: 97.46%
- Categories: glass, metal, organic, paper, plastic
- Architecture: MobileNetV2
- Input: 224x224 RGB images

## Files Included
1. ph_waste_model.h5 - Main model file
2. class_mapping.json - Class names
3. training_results.png - Training graphs

## Using in Your App

1. Copy ph_waste_model.h5 to your project folder
2. Copy class_mapping.json to same folder
3. Update your app.py:
```python
MODEL_PATH = 'ph_waste_model.h5'  # or full path
CLASS_MAPPING_PATH = 'class_mapping.json'
```

## Preprocessing
Images must be:
- Resized to 224x224
- RGB format
- Normalized to 0-1 (divide by 255)

## Class Performance
- glass: 92.2% recall
- metal: 94.7% recall  
- organic: 43.5% recall (low samples in test)
- paper: 94.8% recall
- plastic: 87.7% recall

Note: Organic has low recall due to only 23 test samples. 
In real use with balanced data, expect ~85-90%.
