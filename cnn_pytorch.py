import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import os

class FashionMNISTDataPT:
    def __init__(self, data_dir="./data", batch_size=128, val_split=0.1, num_workers=2):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.val_split = val_split
        self.num_workers = num_workers
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])

    def get_loaders(self):
        full_train = datasets.FashionMNIST(self.data_dir, train=True, download=True, transform=self.transform)
        test = datasets.FashionMNIST(self.data_dir, train=False, download=True, transform=self.transform)
        val_size = int(len(full_train) * self.val_split)
        train_size = len(full_train) - val_size
        train_set, val_set = random_split(full_train, [train_size, val_size])
        train_loader = DataLoader(train_set, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)
        val_loader = DataLoader(val_set, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
        test_loader = DataLoader(test, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
        return train_loader, val_loader, test_loader

class FashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class TrainerPT:
    def __init__(self, model, train_loader, val_loader, test_loader,
                 lr=1e-3, epochs=10, device=None, save_dir="pt_checkpoint"):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.lr = lr
        self.epochs = epochs
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.criterion = nn.CrossEntropyLoss()

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for x, y in self.train_loader:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            logits = self.model(x)
            loss = self.criterion(logits, y)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
        avg_loss = running_loss / total
        acc = correct / total
        return avg_loss, acc

    def eval_loader(self, loader):
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)
                loss = self.criterion(logits, y)
                running_loss += loss.item() * x.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        avg_loss = running_loss / total
        acc = correct / total
        return avg_loss, acc

    def fit(self):
        best_val_acc = 0.0
        for epoch in range(1, self.epochs + 1):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.eval_loader(self.val_loader)
            print(f"Epoch {epoch:02d} | Train loss: {train_loss:.4f}, acc: {train_acc:.4f} | Val loss: {val_loss:.4f}, acc: {val_acc:.4f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), os.path.join(self.save_dir, "best_model.pth"))
        print("Training complete. Best val acc:", best_val_acc)

    def test(self):
        test_loss, test_acc = self.eval_loader(self.test_loader)
        print(f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")

    def save(self, name="final_model.pth"):
        path = os.path.join(self.save_dir, name)
        torch.save(self.model.state_dict(), path)
        print("Saved model to", path)

if __name__ == "__main__":
    data = FashionMNISTDataPT(batch_size=128)
    train_loader, val_loader, test_loader = data.get_loaders()
    model = FashionCNN(num_classes=10)
    trainer = TrainerPT(model, train_loader, val_loader, test_loader, lr=1e-3, epochs=8)
    trainer.fit()
    trainer.test()
    trainer.save()
