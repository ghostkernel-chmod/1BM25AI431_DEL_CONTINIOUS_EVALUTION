# ============================================================
# Deep Learning Lab - Part 2
# Residual CNNs, BatchNorm, augmentation, transfer learning,
# feature maps and Grad-CAM on CIFAR-10
# Colab setup (run in a separate cell first):
#   %pip install -q datasets huggingface_hub pillow matplotlib
# (torch and torchvision are preinstalled on Colab)
# ============================================================
import copy
import random
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torchvision import models

# ---- Configuration ----
SEED = 42
N_TRAIN, N_VAL, N_TEST = 10000, 2000, 2000
BATCH = 128
EPOCHS_SCRATCH = 20   # plain / residual / BatchNorm / augmentation experiments
EPOCHS_TL = 10        # transfer-learning experiments
IMG_SIZE = 128        # CIFAR images are upsampled to this size for the pretrained net (use 64 if slow)
USE_PRETRAINED_WEIGHTS = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()

# ------------------------------------------------------------
# 1. Data: CIFAR-10 subsets as tensors, plus augmentation
# ------------------------------------------------------------
print("\n=== 1. Data ===")
ds = load_dataset("cifar10")
CLASS_NAMES = ds["train"].features["label"].names
train_full = ds["train"].shuffle(seed=SEED)
train_set = train_full.select(range(N_TRAIN))
val_set = train_full.select(range(N_TRAIN, N_TRAIN + N_VAL))
test_set = ds["test"].shuffle(seed=SEED).select(range(N_TEST))


def to_tensors(split):
    imgs = np.stack([np.array(im.convert("RGB")) for im in split["img"]])  # N,32,32,3 uint8
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0         # N,3,32,32 in [0,1]
    y = torch.tensor(split["label"], dtype=torch.long)
    return x.to(DEVICE), y.to(DEVICE)


Xtr, ytr = to_tensors(train_set)
Xva, yva = to_tensors(val_set)
Xte, yte = to_tensors(test_set)
print("Train:", tuple(Xtr.shape), "Val:", tuple(Xva.shape), "Test:", tuple(Xte.shape))
# Images stay in [0,1]; each model normalizes inside its own forward pass.

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def batches(X, y, bs, shuffle):
    n = X.size(0)
    idx = torch.randperm(n, device=X.device) if shuffle else torch.arange(n, device=X.device)
    for k in range(0, n, bs):
        b = idx[k:k + bs]
        yield X[b], y[b]


def augment(xb, pad=4):
    """Random horizontal flip + random crop (4-pixel zero padding), done on the GPU per sample."""
    n = xb.size(0)
    dev = xb.device
    flip = torch.rand(n, device=dev) < 0.5
    xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
    padded = F.pad(xb, (pad, pad, pad, pad))
    i = torch.randint(0, 2 * pad + 1, (n,), device=dev)
    j = torch.randint(0, 2 * pad + 1, (n,), device=dev)
    ar = torch.arange(32, device=dev)
    rows = (i[:, None] + ar)[:, None, :, None]
    cols = (j[:, None] + ar)[:, None, None, :]
    n_idx = torch.arange(n, device=dev)[:, None, None, None]
    ch = torch.arange(3, device=dev)[None, :, None, None]
    return padded[n_idx, ch, rows, cols]


# ---- Augmentation examples ----
sample = Xtr[:8]
aug_sample = augment(sample)
fig, axes = plt.subplots(2, 8, figsize=(14, 3.6))
for c in range(8):
    axes[0, c].imshow(sample[c].permute(1, 2, 0).cpu().numpy())
    axes[1, c].imshow(aug_sample[c].permute(1, 2, 0).cpu().numpy())
    axes[0, c].axis("off")
    axes[1, c].axis("off")
axes[0, 0].set_title("original", fontsize=9, loc="left")
axes[1, 0].set_title("augmented (flip + crop)", fontsize=9, loc="left")
plt.tight_layout()
plt.savefig("augmentation_examples.png", dpi=150)
plt.show()

# ------------------------------------------------------------
# 2. Training utilities
# ------------------------------------------------------------
print("\n=== 2. Training utilities ===")


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def set_mode(model):
    """Train mode, except BatchNorm layers whose parameters are frozen stay in eval mode
    (so frozen layers keep the pretrained running statistics)."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


@torch.no_grad()
def evaluate(model, X, y, bs=250):
    model.eval()
    loss_sum, correct, preds = 0.0, 0, []
    for xb, yb in batches(X, y, bs, False):
        out = model(xb)
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        p = out.argmax(1)
        correct += (p == yb).sum().item()
        preds.append(p)
    return loss_sum / X.size(0), correct / X.size(0), torch.cat(preds)


def fit(name, model, optimizer, epochs, use_aug):
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_ep, best_state = -1.0, 0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        set_mode(model)
        tl, tc, n = 0.0, 0, 0
        for xb, yb in batches(Xtr, ytr, BATCH, True):
            if use_aug:
                xb = augment(xb)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tl += loss.item() * xb.size(0)
            tc += (out.argmax(1) == yb).sum().item()
            n += xb.size(0)
        vl, va, _ = evaluate(model, Xva, yva)
        hist["train_loss"].append(tl / n)
        hist["train_acc"].append(tc / n)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        if va > best_val:
            best_val, best_ep, best_state = va, ep, copy.deepcopy(model.state_dict())
        print(f"[{name}] epoch {ep:2d}/{epochs} | train loss {tl / n:.4f} acc {tc / n:.3f} "
              f"| val loss {vl:.4f} acc {va:.3f}")
    model.load_state_dict(best_state)  # keep the best-validation weights
    _, test_acc, _ = evaluate(model, Xte, yte)
    _, clean_train_acc, _ = evaluate(model, Xtr, ytr)  # train accuracy without augmentation
    secs = time.time() - t0
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{name}] best val acc {best_val:.4f} (epoch {best_ep}) | test acc {test_acc:.4f} | {secs:.0f}s\n")
    return {"name": name, "model": model, "hist": hist, "best_val": best_val, "best_ep": best_ep,
            "test_acc": test_acc, "train_acc": clean_train_acc, "time": secs, "trainable": trainable}


def print_table(rs):
    print(f"{'Model':<24}{'Trainable':>11}{'Best val':>10}{'Test':>8}{'Train':>8}{'Gap':>8}{'Time(s)':>9}")
    for r in rs:
        gap = r["train_acc"] - r["best_val"]
        print(f"{r['name']:<24}{r['trainable']:>11,}{r['best_val']:>10.3f}{r['test_acc']:>8.3f}"
              f"{r['train_acc']:>8.3f}{gap:>8.3f}{r['time']:>9.0f}")
    print("(Train = accuracy on clean training images at the best-validation epoch; Gap = Train - Val)")


def plot_curves(rs, fname, title):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for r in rs:
        e = range(1, len(r["hist"]["val_acc"]) + 1)
        ax[0].plot(e, r["hist"]["train_acc"], label=r["name"])
        ax[1].plot(e, r["hist"]["val_acc"], label=r["name"])
        ax[2].plot(e, r["hist"]["val_loss"], label=r["name"])
    for a, t in zip(ax, ["Training accuracy", "Validation accuracy", "Validation loss"]):
        a.set_title(t)
        a.set_xlabel("Epoch")
        a.grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()


# ------------------------------------------------------------
# 3. Plain vs residual CNN, BatchNorm and augmentation
# ------------------------------------------------------------
print("\n=== 3. Plain vs residual, BatchNorm, augmentation ===")


class Block(nn.Module):
    """Two 3x3 convs. With residual=True the input is added back: out = F(x) + shortcut(x)."""

    def __init__(self, cin, cout, stride, residual, bn):
        super().__init__()
        norm = (lambda c: nn.BatchNorm2d(c)) if bn else (lambda c: nn.Identity())
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=not bn)
        self.bn1 = norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=not bn)
        self.bn2 = norm(cout)
        self.residual = residual
        if residual and (stride != 1 or cin != cout):
            # 1x1 projection so the shortcut matches the new shape
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), norm(cout))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return F.relu(out)


class Net(nn.Module):
    """Stem + 3 stages x 2 blocks (13 conv layers). Same layout for plain and residual."""

    def __init__(self, residual, bn, widths=(32, 64, 128), blocks_per_stage=2, num_classes=10):
        super().__init__()
        self.norm = Normalize(CIFAR_MEAN, CIFAR_STD)
        stem = [nn.Conv2d(3, widths[0], 3, 1, 1, bias=not bn)]
        if bn:
            stem.append(nn.BatchNorm2d(widths[0]))
        stem.append(nn.ReLU())
        self.stem = nn.Sequential(*stem)
        blocks, cin = [], widths[0]
        for s, w in enumerate(widths):
            for b in range(blocks_per_stage):
                stride = 2 if (b == 0 and s > 0) else 1
                blocks.append(Block(cin, w, stride, residual, bn))
                cin = w
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(self.norm(x))
        x = self.blocks(x)
        return self.fc(torch.flatten(self.pool(x), 1))


# ---- Run the five experiments ----
experiments = [
    ("Plain",           dict(residual=False, bn=False), False),
    ("Residual",        dict(residual=True,  bn=False), False),
    ("Plain+BN",        dict(residual=False, bn=True),  False),
    ("Residual+BN",     dict(residual=True,  bn=True),  False),
    ("Residual+BN+Aug", dict(residual=True,  bn=True),  True),
]
scratch_results = []
for name, cfg, use_aug in experiments:
    set_seed()
    model = Net(**cfg).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scratch_results.append(fit(name, model, optimizer, EPOCHS_SCRATCH, use_aug))

# ---- Compare ----
print("\n=== Scratch-trained models ===")
print_table(scratch_results)
plot_curves(scratch_results, "scratch_comparison_curves.png",
            "Plain vs residual, BatchNorm, augmentation (CIFAR-10 subset)")

# ------------------------------------------------------------
# 4. Transfer learning: frozen features vs partial fine-tuning
# ------------------------------------------------------------
print("\n=== 4. Pretrained ResNet-18: frozen vs partial fine-tuning ===")


class PretrainedNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.norm = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if USE_PRETRAINED_WEIGHTS else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        x = self.norm(x)
        x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        return self.backbone(x)


def make_frozen():
    """Feature extraction: freeze the whole backbone, train only the new classifier head."""
    set_seed()
    m = PretrainedNet().to(DEVICE)
    for p in m.backbone.parameters():
        p.requires_grad = False
    for p in m.backbone.fc.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(m.backbone.fc.parameters(), lr=1e-3)
    return m, opt


def make_partial():
    """Partial fine-tuning: train layer4 (small lr) and the new head (larger lr); rest frozen."""
    set_seed()
    m = PretrainedNet().to(DEVICE)
    for p in m.backbone.parameters():
        p.requires_grad = False
    for p in m.backbone.layer4.parameters():
        p.requires_grad = True
    for p in m.backbone.fc.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam([
        {"params": m.backbone.layer4.parameters(), "lr": 1e-4},
        {"params": m.backbone.fc.parameters(), "lr": 1e-3},
    ])
    return m, opt


tl_results = []
m, opt = make_frozen()
tl_results.append(fit("Frozen features", m, opt, EPOCHS_TL, True))
m, opt = make_partial()
tl_results.append(fit("Partial fine-tune", m, opt, EPOCHS_TL, True))

print("\n=== Transfer-learning comparison ===")
print_table(tl_results)
plot_curves(tl_results, "transfer_learning_curves.png",
            "Frozen feature extraction vs partial fine-tuning (ResNet-18)")

# ------------------------------------------------------------
# 5. Feature map visualization
# ------------------------------------------------------------
print("\n=== 5. Feature maps ===")
res_by_name = {r["name"]: r for r in scratch_results}
final_model = res_by_name["Residual+BN+Aug"]["model"]
_, _, final_preds = evaluate(final_model, Xte, yte)


def get_feature_maps(model, x, layers):
    feats, hooks = {}, []
    for name, layer in layers.items():
        hooks.append(layer.register_forward_hook(
            lambda mod, inp, out, name=name: feats.__setitem__(name, out.detach().cpu())))
    model.eval()
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return feats


def plot_feature_maps(model, x, layers, fname, n_ch=8):
    feats = get_feature_maps(model, x, layers)
    fig, axes = plt.subplots(len(layers) + 1, n_ch, figsize=(1.6 * n_ch, 1.8 * (len(layers) + 1)))
    for a in axes.ravel():
        a.axis("off")
    axes[0, 0].imshow(x[0].permute(1, 2, 0).cpu().numpy())
    axes[0, 0].set_title("input", fontsize=8)
    for r, (name, f) in enumerate(feats.items(), start=1):
        f = f[0]  # C,H,W
        top = f.mean(dim=(1, 2)).argsort(descending=True)[:n_ch]  # most active channels
        for c, chn in enumerate(top):
            axes[r, c].imshow(f[chn].numpy(), cmap="viridis")
            axes[r, c].set_title(f"{name}\nch {int(chn)}" if c == 0 else f"ch {int(chn)}", fontsize=7)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()


correct_idx = (final_preds == yte).nonzero()[0].item()  # first correctly classified test image
layers = {
    "stem (32x32)": final_model.stem,
    "stage 1 (32x32)": final_model.blocks[1],
    "stage 2 (16x16)": final_model.blocks[3],
    "stage 3 (8x8)": final_model.blocks[5],
}
print("Feature maps for test image:", CLASS_NAMES[int(yte[correct_idx])])
plot_feature_maps(final_model, Xte[correct_idx:correct_idx + 1], layers, "feature_maps.png")

# ------------------------------------------------------------
# 6. Grad-CAM
# ------------------------------------------------------------
print("\n=== 6. Grad-CAM ===")


def grad_cam(model, target_layer, x, class_idx=None):
    """x: (1,3,32,32) in [0,1]. Returns (heatmap 32x32 in [0,1], predicted class)."""
    store = {}

    def fwd_hook(mod, inp, out):
        store["act"] = out.detach()
        out.register_hook(lambda g: store.__setitem__("grad", g.detach()))

    handle = target_layer.register_forward_hook(fwd_hook)
    model.eval()
    x = x.clone().requires_grad_(True)
    with torch.enable_grad():
        out = model(x)
        pred = int(out.argmax(1))
        target = pred if class_idx is None else class_idx
        model.zero_grad()
        out[0, target].backward()
    handle.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)            # channel importance
    cam = F.relu((weights * store["act"]).sum(dim=1, keepdim=True))   # weighted sum of feature maps
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), pred


def show_gradcam(model, target_layer, idxs, title, fname):
    fig, axes = plt.subplots(3, len(idxs), figsize=(2.1 * len(idxs), 6.6))
    for c, i in enumerate(idxs):
        x = Xte[i:i + 1]
        cam, pred = grad_cam(model, target_layer, x)
        img = x[0].permute(1, 2, 0).cpu().numpy()
        true = int(yte[i])
        axes[0, c].imshow(img)
        axes[0, c].set_title(f"P: {CLASS_NAMES[pred]}\nT: {CLASS_NAMES[true]}", fontsize=8,
                             color="green" if pred == true else "red")
        axes[1, c].imshow(cam, cmap="jet", vmin=0, vmax=1)
        axes[2, c].imshow(img)
        axes[2, c].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    for a in axes.ravel():
        a.set_xticks([])
        a.set_yticks([])
    axes[0, 0].set_ylabel("image")
    axes[1, 0].set_ylabel("Grad-CAM")
    axes[2, 0].set_ylabel("overlay")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()


rng = np.random.RandomState(SEED)
cam_idxs = rng.choice(N_TEST, 8, replace=False)
tl_by_name = {r["name"]: r for r in tl_results}

show_gradcam(final_model, final_model.blocks[5], cam_idxs,
             "Grad-CAM: residual CNN trained from scratch (last block)", "gradcam_scratch.png")
show_gradcam(tl_by_name["Frozen features"]["model"], tl_by_name["Frozen features"]["model"].backbone.layer4,
             cam_idxs, "Grad-CAM: ResNet-18 frozen features (layer4)", "gradcam_frozen.png")
show_gradcam(tl_by_name["Partial fine-tune"]["model"], tl_by_name["Partial fine-tune"]["model"].backbone.layer4,
             cam_idxs, "Grad-CAM: ResNet-18 partial fine-tuning (layer4)", "gradcam_finetuned.png")

# ------------------------------------------------------------
# 7. Final comparison
# ------------------------------------------------------------
print("\n=== 7. All models ===")
print_table(scratch_results + tl_results)
print("\nSaved: augmentation_examples.png, scratch_comparison_curves.png, transfer_learning_curves.png,"
      " feature_maps.png, gradcam_scratch.png, gradcam_frozen.png, gradcam_finetuned.png")
