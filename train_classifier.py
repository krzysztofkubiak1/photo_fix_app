# train_classifier.py
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import models
import torch.nn as nn
import torch.optim as optim

from models.classifier import PhotoQualityDataset


def train():
    data_root = "data/train"
    dataset = PhotoQualityDataset(data_root)

    n_total = len(dataset)
    if n_total == 0:
        raise RuntimeError(
            f"Brak danych treningowych w '{data_root}'. "
            f"Upewnij się, że masz podfoldery z obrazami, np.: "
            f"ok/, noise/, jpeg/, blur/, pixel/, mblur/, underexposed/, overexposed/, combo/."
        )

    # podział train/val (80/20), ale tak, żeby oba zbiory były >0 jeśli się da
    n_val = max(1, int(0.2 * n_total))
    n_train = n_total - n_val
    if n_train <= 0:
        n_train, n_val = n_total, 0  # wszystko w train, jeśli danych jest bardzo mało

    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16) if n_val > 0 else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}")

    # ------------- MODEL -------------
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features

    # Spróbujmy odczytać liczbę klas z datasetu,
    # ale na twardo zakładamy 9, jeśli nie ma atrybutu
    if hasattr(dataset, "num_classes"):
        num_classes = dataset.num_classes
    elif hasattr(dataset, "class_names"):
        num_classes = len(dataset.class_names)
    else:
        num_classes = 9  # ok, noise, jpeg, blur, pixel, mblur, underexposed, overexposed, combo

    print(f"Trenuję model na {num_classes} klasach.")

    model.fc = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)

    # ------------- TRENING -------------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(10):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch + 1}: train_loss={avg_loss:.4f}")

        # walidacja (jeśli mamy dane walidacyjne)
        if val_loader is not None:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    outputs = model(x)
                    preds = outputs.argmax(dim=1)
                    correct += (preds == y).sum().item()
                    total += y.size(0)
            print(f"Val acc: {correct / total:.3f}")
        else:
            print("Pominięto walidację (za mało danych).")

    # ------------- ZAPIS MODELU -------------
    save_path = "models/classifier_resnet18.pth"
    torch.save(model.state_dict(), save_path)
    print(f"✔ Model zapisany do: {save_path}")


if __name__ == "__main__":
    train()
