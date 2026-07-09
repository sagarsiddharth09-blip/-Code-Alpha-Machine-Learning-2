import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from src.data_loader import download_dataset, scan_audio_files, get_dataloaders, COMMON_EMOTIONS, ID_TO_EMOTION
from src.models import CNNLSTMModel, CNN2DModel

def train_model(model, train_loader, val_loader, epochs, lr, device):
    """
    Train the model and return the best checkpoint.
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    best_acc = 0.0
    best_model_state = None
    
    train_losses = []
    val_losses = []
    val_accuracies = []
    
    print(f"\nTraining on device: {device}")
    for epoch in range(1, epochs + 1):
        # Training loop
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * batch_x.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += batch_y.size(0)
            correct_train += (predicted == batch_y).sum().item()
            
        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train
        
        # Validation loop
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item() * batch_x.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total_val += batch_y.size(0)
                correct_val += (predicted == batch_y).sum().item()
                
        epoch_val_loss = val_loss / total_val
        epoch_val_acc = correct_val / total_val
        
        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        val_accuracies.append(epoch_val_acc)
        
        print(f"Epoch [{epoch}/{epochs}] - "
              f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}")
              
        # Save best model
        if epoch_val_acc > best_acc:
            best_acc = epoch_val_acc
            best_model_state = model.state_dict().copy()
            
    print(f"\nTraining completed. Best Validation Accuracy: {best_acc:.4f}")
    
    # Load best model weights
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        
    return model, train_losses, val_losses, val_accuracies

def evaluate_model(model, test_loader, device, plot_dir="plots"):
    """
    Evaluate the model on the test dataset, print metrics, and save confusion matrix.
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Calculate accuracy
    test_accuracy = np.mean(all_preds == all_labels)
    print(f"\n--- Evaluation Results ---")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    report = classification_report(all_labels, all_preds, target_names=COMMON_EMOTIONS, zero_division=0)
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    os.makedirs(plot_dir, exist_ok=True)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=COMMON_EMOTIONS, yticklabels=COMMON_EMOTIONS)
    plt.title('Speech Emotion Recognition Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plot_path = os.path.join(plot_dir, 'confusion_matrix.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Confusion matrix plot saved to {plot_path}")
    
    return test_accuracy, report

def main():
    parser = argparse.ArgumentParser(description="Speech Emotion Recognition Pipeline")
    parser.add_argument("--dataset", type=str, default="emodb", choices=["emodb", "ravdess"],
                        help="Dataset to download and train on (default: emodb)")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Number of epochs to train (default: 30)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate (default: 0.001)")
    parser.add_argument("--model", type=str, default="cnn_lstm", choices=["cnn_lstm", "cnn_2d"],
                        help="Model architecture: 'cnn_lstm' or 'cnn_2d' (default: cnn_lstm)")
    args = parser.parse_args()
    
    print("=" * 60)
    print(f"Speech Emotion Recognition - {args.model.upper()} on {args.dataset.upper()}")
    print("=" * 60)
    
    # 1. Download and scan dataset
    dataset_dir = download_dataset(args.dataset, "data")
    file_paths, labels = scan_audio_files(dataset_dir, args.dataset)
    
    if len(file_paths) == 0:
        print("Error: No audio files found. Make sure the dataset downloaded and extracted correctly.")
        return
        
    # 2. Get DataLoaders
    train_loader, test_loader, train_size, test_size = get_dataloaders(
        file_paths, labels, test_size=0.2, batch_size=args.batch_size
    )
    print(f"Dataset split: {train_size} train samples, {test_size} test samples")
    
    # 3. Instantiate model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Sample rate & target duration from data_loader defaults (16000Hz, 3.0s)
    # n_mfcc = 40. time_steps = 3.0 * 16000 / 512 + 1 = 94
    if args.model == "cnn_lstm":
        model = CNNLSTMModel(num_classes=len(COMMON_EMOTIONS), n_mfcc=40)
    else:
        model = CNN2DModel(num_classes=len(COMMON_EMOTIONS), n_mfcc=40, time_steps=94)
        
    model = model.to(device)
    
    # 4. Train model
    model, train_losses, val_losses, val_accuracies = train_model(
        model, train_loader, test_loader, epochs=args.epochs, lr=args.lr, device=device
    )
    
    # 5. Evaluate and save metrics
    test_accuracy, report = evaluate_model(model, test_loader, device)
    
    # 6. Save model and configuration
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "emotion_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Trained model weights saved to {model_path}")
    
    # Save training curves plot
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Val Accuracy')
    plt.title('Validation Accuracy Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    curves_path = os.path.join("plots", "training_curves.png")
    plt.savefig(curves_path)
    plt.close()
    print(f"Training curves plot saved to {curves_path}")
    
    config = {
        "dataset": args.dataset,
        "model_architecture": args.model,
        "num_classes": len(COMMON_EMOTIONS),
        "emotions": COMMON_EMOTIONS,
        "n_mfcc": 40,
        "sample_rate": 16000,
        "target_duration": 3.0,
        "test_accuracy": float(test_accuracy)
    }
    
    config_path = os.path.join("models", "model_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
    print(f"Model configurations saved to {config_path}")
    
    print("\n--- Pipeline Completed Successfully ---")

if __name__ == "__main__":
    main()
