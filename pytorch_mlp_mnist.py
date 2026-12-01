"""Day 4 - Task 1: PyTorch Multilayer Perceptron"""

# %% [markdown]
# # Day 4 - Task 1: PyTorch Multilayer Perceptron (MNIST)
# **Goal:** design a light multilayer perceptron (MLP) for handwritten-digit classification using the MNIST dataset.
#
# > Run this notebook on your laptop (with `torch` + `torchvision` installed) or on **Google Colab** (Runtime -> Run all). The MNIST files are downloaded automatically the first time (needs internet).

# %%
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch:", torch.__version__, "| device:", device)

# %% [markdown]
# ## 1. Load and prepare MNIST

# %%
transform = transforms.Compose([
    transforms.ToTensor(),                        # 0-255 image -> 0-1 tensor (1 x 28 x 28)
    transforms.Normalize((0.1307,), (0.3081,)),   # MNIST mean and std
])
train_set = datasets.MNIST("./data", train=True, download=True, transform=transform)
test_set = datasets.MNIST("./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)

image, label = train_set[0]
print("Training images:", len(train_set), "| Test images:", len(test_set))
print("One image tensor shape:", tuple(image.shape), "| its label:", label)

# %%
fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
for ax, i in zip(axes.ravel(), range(16)):
    img, lbl = train_set[i]
    ax.imshow(img.squeeze(), cmap="gray")
    ax.set_title(f"label {lbl}", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Define the MLP (784 -> 256 -> 128 -> 10)

# %%
class MLP(nn.Module):
    def __init__(self, hidden1=256, hidden2=128, p_drop=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                    # 1 x 28 x 28 -> 784
            nn.Linear(28 * 28, hidden1), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden2, 10),          # 10 digit classes (raw scores / logits)
        )

    def forward(self, x):
        return self.net(x)

model = MLP().to(device)
print(model)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Trainable parameters:", f"{n_params:,}")

# %% [markdown]
# ## 3. Loss, optimiser and the train / evaluate functions

# %%
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def train_one_epoch():
    model.train()
    running_loss, correct = 0.0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
    n = len(train_loader.dataset)
    return running_loss / n, correct / n

@torch.no_grad()
def evaluate(loader):
    model.eval()
    total_loss, correct = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
    n = len(loader.dataset)
    return total_loss / n, correct / n

# %% [markdown]
# ## 4. Train for 5 epochs

# %%
EPOCHS = 5
history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = train_one_epoch()
    te_loss, te_acc = evaluate(test_loader)
    for k, v in zip(history, (tr_loss, tr_acc, te_loss, te_acc)):
        history[k].append(v)
    print(f"Epoch {epoch}/{EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | test loss {te_loss:.4f} acc {te_acc:.4f}")

# %% [markdown]
# ## 5. Learning curves

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
epochs = range(1, EPOCHS + 1)
axes[0].plot(epochs, history["train_loss"], "-o", label="train")
axes[0].plot(epochs, history["test_loss"], "-o", label="test")
axes[0].set_title("Loss")
axes[0].set_xlabel("epoch")
axes[0].legend()
axes[1].plot(epochs, history["train_acc"], "-o", label="train")
axes[1].plot(epochs, history["test_acc"], "-o", label="test")
axes[1].set_title("Accuracy")
axes[1].set_xlabel("epoch")
axes[1].legend()
plt.tight_layout()
plt.savefig("mlp_learning_curves.png", dpi=150)
plt.show()

# %% [markdown]
# ## 6. Final evaluation: per-class accuracy and confusion matrix

# %%
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        all_preds.append(model(images.to(device)).argmax(dim=1).cpu())
        all_labels.append(labels)
all_preds, all_labels = torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()

print(f"Final test accuracy: {(all_preds == all_labels).mean() * 100:.2f}%")
print(classification_report(all_labels, all_preds, digits=3))

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(all_labels, all_preds, cmap="Blues", colorbar=False, ax=ax)
ax.set_title("MNIST MLP - confusion matrix (test set)")
plt.tight_layout()
plt.savefig("mlp_confusion_matrix.png", dpi=150)
plt.show()

# %% [markdown]
# ## 7. Look at some predictions

# %%
images, labels = next(iter(test_loader))
with torch.no_grad():
    preds = model(images[:16].to(device)).argmax(dim=1).cpu()

fig, axes = plt.subplots(2, 8, figsize=(12, 3.6))
for ax, img, y_true, y_pred in zip(axes.ravel(), images[:16], labels[:16], preds):
    ax.imshow(img.squeeze(), cmap="gray")
    ax.set_title(f"pred {y_pred.item()}", color="green" if y_pred == y_true else "red", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig("mlp_sample_predictions.png", dpi=150)
plt.show()

# %% [markdown]
# ## 8. Save and reload the trained weights

# %%
torch.save(model.state_dict(), "mnist_mlp.pth")

reloaded = MLP().to(device)
reloaded.load_state_dict(torch.load("mnist_mlp.pth", map_location=device))
reloaded.eval()
acc_before = evaluate(test_loader)[1]      # original model
model = reloaded                           # evaluate() uses the global name "model"
acc_after = evaluate(test_loader)[1]       # reloaded model
print(f"Test accuracy before saving: {acc_before * 100:.2f}% | after reloading: {acc_after * 100:.2f}%")

# %% [markdown]
# ## Summary
# A 3-layer MLP (784-256-128-10, ReLU, dropout 0.2) trained with Adam and cross-entropy loss classifies MNIST digits. A plain MLP of this size typically reaches about 97-98 % test accuracy in 5 epochs; the exact numbers of your run are printed above.
