import os
import numpy as np
import torch
from src.features import extract_mfcc
from src.models import CNNLSTMModel, CNN2DModel

def test_feature_extraction():
    print("--- Test 1: Feature Extraction on Synthetic Signal ---")
    sr = 16000
    duration = 3.0
    # Generate 3 seconds of a 440Hz sine wave
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    y = np.sin(2 * np.pi * 440.0 * t)
    
    n_mfcc = 40
    mfcc = extract_mfcc(y, sr, n_mfcc=n_mfcc)
    
    expected_time_steps = int(duration * sr / 512) + 1 # 48000 / 512 = 93.75 -> 94
    print(f"MFCC Feature Shape: {mfcc.shape}")
    print(f"Expected Shape: ({n_mfcc}, {expected_time_steps})")
    
    assert mfcc.shape == (n_mfcc, expected_time_steps), f"Shape mismatch: {mfcc.shape}"
    print("Feature extraction shape verification passed!\n")
    return mfcc.shape

def test_models(mfcc_shape):
    print("--- Test 2: Model Forward Passes ---")
    batch_size = 2
    n_mfcc, time_steps = mfcc_shape
    num_classes = 6
    
    # Create dummy tensor representing a batch of MFCC matrices
    # PyTorch datasets return (n_mfcc, time_steps)
    # DataLoader collates them into (batch_size, n_mfcc, time_steps)
    x = torch.randn(batch_size, n_mfcc, time_steps)
    
    # 1. Test CNN-LSTM Hybrid Model
    print("Testing CNNLSTMModel...")
    cnn_lstm = CNNLSTMModel(num_classes=num_classes, n_mfcc=n_mfcc)
    out_lstm = cnn_lstm(x)
    print(f"CNNLSTM Output Shape: {out_lstm.shape}")
    assert out_lstm.shape == (batch_size, num_classes), f"CNNLSTM shape mismatch: {out_lstm.shape}"
    print("CNNLSTM forward pass passed!")
    
    # 2. Test CNN-2D Model
    print("Testing CNN2DModel...")
    cnn_2d = CNN2DModel(num_classes=num_classes, n_mfcc=n_mfcc, time_steps=time_steps)
    out_2d = cnn_2d(x)
    print(f"CNN2D Output Shape: {out_2d.shape}")
    assert out_2d.shape == (batch_size, num_classes), f"CNN2D shape mismatch: {out_2d.shape}"
    print("CNN2D forward pass passed!\n")

def main():
    print("=" * 50)
    print("Running Speech Emotion Recognition Verification Tests")
    print("=" * 50)
    
    try:
        mfcc_shape = test_feature_extraction()
        test_models(mfcc_shape)
        print("ALL VERIFICATION TESTS PASSED SUCCESSFULLY!")
    except Exception as e:
        print(f"Test Failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
