import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from datasets import load_dataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# ------------------------------------------------------------
# 1. Hugging Face Hub: dataset loading and model card
# ------------------------------------------------------------
print("\n=== 1. Hugging Face Hub ===")
ds = load_dataset("cifar10")  # dataset repo: uoft-cs/cifar10
print(ds)
print("Features:", ds["train"].features)
CLASS_NAMES = ds["train"].features["label"].names
print("Classes:", CLASS_NAMES)

# Read a model card (documentation of a pretrained model on the Hub)
try:
    from huggingface_hub import ModelCard
    card = ModelCard.load("microsoft/resnet-18")
    print("\nModel card metadata:", card.data.to_dict())
    print("Model card text (first 600 chars):\n", card.text[:600])
except Exception as e:
    print("Could not load model card (check internet):", e)

# ------------------------------------------------------------
# 2. Convolution and max-pooling in NumPy (single channel)
# ------------------------------------------------------------
print("\n=== 2. NumPy convolution and max-pooling ===")


def conv2d_single(x, k, stride=1, padding=0):
    """2D cross-correlation (what CNN libraries call convolution)."""
    if padding > 0:
        x = np.pad(x, padding, mode="constant")
    H, W = x.shape
    kh, kw = k.shape
    out_h = (H - kh) // stride + 1
    out_w = (W - kw) // stride + 1
    out = np.zeros((out_h, out_w), dtype=np.float64)
    for i in range(out_h):
        for j in range(out_w):
            patch = x[i * stride:i * stride + kh, j * stride:j * stride + kw]
            out[i, j] = np.sum(patch * k)
    return out


def maxpool2d_single(x, size=2, stride=2):
    H, W = x.shape
    out_h = (H - size) // stride + 1
    out_w = (W - size) // stride + 1
    out = np.zeros((out_h, out_w), dtype=x.dtype)
    for i in range(out_h):
        for j in range(out_w):
            out[i, j] = x[i * stride:i * stride + size, j * stride:j * stride + size].max()
    return out


x = np.array([[1, 2, 3, 0, 1],
              [4, 5, 6, 1, 2],
              [7, 8, 9, 2, 3],
              [1, 0, 1, 4, 5],
              [2, 1, 0, 6, 7]], dtype=np.float64)
k = np.array([[1, 0, -1],
              [1, 0, -1],
              [1, 0, -1]], dtype=np.float64)  # vertical edge kernel

print("Input (5x5):\n", x)
print("Kernel (3x3):\n", k)
conv_out = conv2d_single(x, k)
print("Convolution output (3x3):\n", conv_out)

# Hand check for the top-left value: (1+4+7)*1 + (3+6+9)*(-1) = 12 - 18 = -6
print("Top-left by hand = -6, code =", conv_out[0, 0])

pool_out = maxpool2d_single(conv_out, size=2, stride=1)
print("Max-pool (2x2, stride 1) of conv output:\n", pool_out)

# Verify against PyTorch
for s, p in [(1, 0), (2, 0), (1, 1), (2, 1)]:
    mine = conv2d_single(x, k, stride=s, padding=p)
    ref = F.conv2d(torch.tensor(x)[None, None], torch.tensor(k)[None, None],
                   stride=s, padding=p)[0, 0].numpy()
    print(f"stride={s}, padding={p}: shape={mine.shape}, matches PyTorch: {np.allclose(mine, ref)}")

x_pool = np.array([[1, 3, 2, 4],
                   [5, 6, 7, 8],
                   [3, 2, 1, 0],
                   [1, 2, 3, 4]], dtype=np.float64)
print("Pool input:\n", x_pool)
print("MaxPool 2x2 stride 2:\n", maxpool2d_single(x_pool, 2, 2))
ref_pool = F.max_pool2d(torch.tensor(x_pool)[None, None], 2, 2)[0, 0].numpy()
print("Matches PyTorch max_pool2d:", np.allclose(maxpool2d_single(x_pool, 2, 2), ref_pool))

# ------------------------------------------------------------
# 3. Output size: kernel size, stride, padding
#    out = floor((n + 2p - k) / s) + 1
# ------------------------------------------------------------
print("\n=== 3. Predicted vs actual output dimensions (input 32x32) ===")


def out_size(n, k, s, p):
    return (n + 2 * p - k) // s + 1


print(f"{'kernel':>6} {'stride':>6} {'pad':>4} {'predicted':>10} {'actual':>8}")
dummy = torch.randn(1, 3, 32, 32)
for k_, s_, p_ in [(3, 1, 0), (3, 1, 1), (5, 1, 0), (5, 1, 2), (3, 2, 1), (7, 2, 3), (2, 2, 0)]:
    conv = nn.Conv2d(3, 8, kernel_size=k_, stride=s_, padding=p_)
    actual = conv(dummy).shape[-1]
    print(f"{k_:>6} {s_:>6} {p_:>4} {out_size(32, k_, s_, p_):>10} {actual:>8}")

print("""
Effects:
- Larger kernel: sees a bigger neighbourhood but shrinks the output more and costs more parameters.
- Larger stride: moves the kernel in bigger jumps, so the output is smaller (downsampling).
- Padding: adds a border of zeros; padding = (k-1)/2 with stride 1 keeps size unchanged ('same').
""")

# ------------------------------------------------------------
# 4. RGB images -> tensors, train / val / test subsets
# ------------------------------------------------------------
print("=== 4. Tensors and subsets ===")
train_full = ds["train"].shuffle(seed=SEED)
train_set = train_full.select(range(10000))
val_set = train_full.select(range(10000, 12000))
test_set = ds["test"].shuffle(seed=SEED).select(range(2000))

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(1, 3, 1, 1)


def to_tensors(split):
    imgs = np.stack([np.array(im.convert("RGB")) for im in split["img"]])  # N,32,32,3 uint8
    imgs = imgs.astype(np.float32) / 255.0
    imgs = imgs.transpose(0, 3, 1, 2)  # N,3,32,32 (channels first)
    imgs = (imgs - MEAN) / STD
    labels = np.array(split["label"], dtype=np.int64)
    return torch.from_numpy(imgs), torch.from_numpy(labels)


Xtr, ytr = to_tensors(train_set)
Xva, yva = to_tensors(val_set)
Xte, yte = to_tensors(test_set)
print("Train:", Xtr.shape, ytr.shape)
print("Val  :", Xva.shape, yva.shape)
print("Test :", Xte.shape, yte.shape)

BATCH = 128
train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH, shuffle=True)
val_loader = DataLoader(TensorDataset(Xva, yva), batch_size=BATCH)
test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=BATCH)

# ------------------------------------------------------------
# 5. Basic CNN: train, evaluate, curves, confusion matrix, predictions
# ------------------------------------------------------------
print("\n=== 5. Basic CNN ===")


class BasicCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 32 -> 16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16 -> 8
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = BasicCNN().to(DEVICE)
print(model)
print("Parameters:", sum(p.numel() for p in model.parameters()))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
EPOCHS = 15


def run_epoch(loader, train=False):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            loss = criterion(out, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            n += xb.size(0)
    return total_loss / n, correct / n


history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
for epoch in range(1, EPOCHS + 1):
    tl, ta = run_epoch(train_loader, train=True)
    vl, va = run_epoch(val_loader)
    history["train_loss"].append(tl)
    history["val_loss"].append(vl)
    history["train_acc"].append(ta)
    history["val_acc"].append(va)
    print(f"Epoch {epoch:2d}/{EPOCHS} | train loss {tl:.4f} acc {ta:.3f} | val loss {vl:.4f} acc {va:.3f}")

test_loss, test_acc = run_epoch(test_loader)
print(f"\nTest loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")

# ---- Learning curves ----
epochs = range(1, EPOCHS + 1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(epochs, history["train_loss"], label="train")
ax[0].plot(epochs, history["val_loss"], label="validation")
ax[0].set_title("Loss")
ax[0].set_xlabel("Epoch")
ax[0].legend()
ax[1].plot(epochs, history["train_acc"], label="train")
ax[1].plot(epochs, history["val_acc"], label="validation")
ax[1].set_title("Accuracy")
ax[1].set_xlabel("Epoch")
ax[1].legend()
plt.tight_layout()
plt.savefig("learning_curves.png", dpi=150)
plt.show()

# ---- Predictions on the test set ----
model.eval()
all_preds, all_probs = [], []
with torch.no_grad():
    for xb, _ in test_loader:
        out = model(xb.to(DEVICE))
        all_probs.append(F.softmax(out, 1).cpu())
        all_preds.append(out.argmax(1).cpu())
preds = torch.cat(all_preds).numpy()
probs = torch.cat(all_probs).numpy()
labels = yte.numpy()

# ---- Confusion matrix (NumPy) ----
cm = np.zeros((10, 10), dtype=int)
for t, p in zip(labels, preds):
    cm[t, p] += 1

plt.figure(figsize=(8, 7))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
plt.yticks(range(10), CLASS_NAMES)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (test set)")
for i in range(10):
    for j in range(10):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

per_class_acc = cm.diagonal() / cm.sum(1)
for name, a in zip(CLASS_NAMES, per_class_acc):
    print(f"{name:>12}: {a:.3f}")

# ---- Example predictions (green = correct, red = wrong) ----
def denorm(t):
    img = t.numpy() * STD[0] + MEAN[0]
    return np.clip(img.transpose(1, 2, 0), 0, 1)


idx = np.random.choice(len(labels), 16, replace=False)
fig, axes = plt.subplots(4, 4, figsize=(9, 9))
for ax_, i in zip(axes.ravel(), idx):
    ax_.imshow(denorm(Xte[i]))
    ok = preds[i] == labels[i]
    ax_.set_title(f"P: {CLASS_NAMES[preds[i]]} ({probs[i].max():.2f})\nT: {CLASS_NAMES[labels[i]]}",
                  color="green" if ok else "red", fontsize=8)
    ax_.axis("off")
plt.tight_layout()
plt.savefig("example_predictions.png", dpi=150)
plt.show()

print("\nSaved: learning_curves.png, confusion_matrix.png, example_predictions.png")
