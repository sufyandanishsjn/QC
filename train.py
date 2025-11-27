# train.py
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from tqdm import tqdm  # For progress bars
from configs import EPOCHS, LEARNING_RATE, SEEDS
from models import HybridModel

def train_model(model, train_loader, val_loader, epochs, lr, patience=10):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_func = nn.CrossEntropyLoss()
    
    train_loss_list, train_acc_list = [], []
    val_loss_list, val_acc_list = [], []
    best_val_loss = float('inf')
    patience_counter = 0
    
    epoch_bar = tqdm(range(epochs), desc="Training", unit="epoch")
    for epoch in epoch_bar:
        model.train()
        total_train_loss = 0
        correct_train = 0
        batch_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False, unit="batch")
        for data, target in batch_bar:
            data, target = data.to(device), target.to(device).long()
            optimizer.zero_grad()
            output = model(data)
            loss = loss_func(output, target)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            pred = output.argmax(dim=1)
            correct_train += pred.eq(target).sum().item()
            batch_bar.set_postfix(loss=f"{loss.item():.4f}")
        
        epoch_train_loss = total_train_loss / len(train_loader)
        epoch_train_acc = 100. * correct_train / len(train_loader)
        train_loss_list.append(epoch_train_loss)
        train_acc_list.append(epoch_train_acc)
        
        model.eval()
        total_val_loss = 0
        correct_val = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device).long()
                output = model(data)
                loss = loss_func(output, target)
                total_val_loss += loss.item()
                pred = output.argmax(dim=1)
                correct_val += pred.eq(target).sum().item()
        
        epoch_val_loss = total_val_loss / len(val_loader)
        epoch_val_acc = 100. * correct_val / len(val_loader)
        val_loss_list.append(epoch_val_loss)
        val_acc_list.append(epoch_val_acc)
        
        epoch_bar.set_postfix(
            Loss=f"{epoch_train_loss:.4f}",
            Acc=f"{epoch_train_acc:.2f}%",
            Val_Loss=f"{epoch_val_loss:.4f}",
            Val_Acc=f"{epoch_val_acc:.2f}%"
        )
        print(f"Epoch {epoch+1}/{epochs}: Loss {epoch_train_loss:.4f} Acc {epoch_train_acc:.2f}% Val Loss {epoch_val_loss:.4f} Val Acc {epoch_val_acc:.2f}%", flush=True)
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}", flush=True)
                break
    
    print("\n--- Training Complete ---", flush=True)
    print(f"Final Train Loss: {train_loss_list[-1]:.4f}, Final Train Acc: {train_acc_list[-1]:.2f}%", flush=True)
    print(f"Final Val Loss: {val_loss_list[-1]:.4f}, Final Val Acc: {val_acc_list[-1]:.2f}%", flush=True)
    
    return model, train_loss_list, train_acc_list, val_loss_list, val_acc_list

def evaluate_model(model, test_loader):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device).long()
            output = model(data)
            preds = output.argmax(dim=1).cpu()
            all_preds.extend(preds.numpy())
            all_labels.extend(target.cpu().numpy())
    cm = confusion_matrix(all_labels, all_preds)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues', xticklabels=['Non-Fire', 'Fire'], yticklabels=['Non-Fire', 'Fire'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix (%)')
    plt.show()
    return cm

def run_multiple_seeds(mobilevit, train_loader, val_loader, seeds, epochs, lr):
    results = []
    for seed in tqdm(seeds, desc="Seeds", unit="seed"):
        print(f"\n--- Running with Seed {seed} ---", flush=True)
        torch.manual_seed(seed)
        model = HybridModel(mobilevit)
        _, train_loss_list, train_acc_list, val_loss_list, val_acc_list = train_model(model, train_loader, val_loader, epochs, lr)
        for epoch in range(len(train_loss_list)):
            results.append({
                'Seed': seed,
                'Epoch': epoch + 1,
                'Train_Loss': train_loss_list[epoch],
                'Train_Acc': train_acc_list[epoch],
                'Val_Loss': val_loss_list[epoch],
                'Val_Acc': val_acc_list[epoch],
                'Dataset': 'ADSF3'
            })
    df = pd.DataFrame(results)
    df.to_csv('hybrid_model_loss_ADSF3.csv', index=False)
    print("Results saved to hybrid_model_loss_ADSF3.csv", flush=True)
    return df