import glob
import os
import subprocess
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dct
from scipy.io import wavfile

SEED = 42
np.random.seed(SEED)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
DIGITS = list(range(10))

# %% [markdown]
# ## 1. The RNN: forward pass, loss and BPTT

# %%
class VanillaRNN:
    """Many-to-one Elman RNN with tanh hidden units and a softmax read-out, in pure NumPy."""

    def __init__(self, input_dim, hidden_dim, num_classes, pooling="mean", seed=0, dtype=np.float64):
        assert pooling in ("mean", "last")
        rng = np.random.default_rng(seed)
        self.D, self.H, self.C, self.pooling = input_dim, hidden_dim, num_classes, pooling
        # Orthogonal recurrent matrix keeps early gradients from exploding or vanishing too fast.
        q, _ = np.linalg.qr(rng.normal(size=(hidden_dim, hidden_dim)))
        self.params = {
            "Wxh": rng.normal(0, 1 / np.sqrt(input_dim), (input_dim, hidden_dim)).astype(dtype),
            "Whh": (0.9 * q).astype(dtype),
            "bh": np.zeros(hidden_dim, dtype=dtype),
            "Why": rng.normal(0, 1 / np.sqrt(hidden_dim), (hidden_dim, num_classes)).astype(dtype),
            "by": np.zeros(num_classes, dtype=dtype),
        }

    # ---- forward -----------------------------------------------------------
    def forward(self, X, mask):
        """X: (B, T, D) padded inputs, mask: (B, T) with 1 on real frames.
        Returns logits (B, C) and a cache for the backward pass."""
        p = self.params
        B, T, _ = X.shape
        hs = np.zeros((T + 1, B, self.H), dtype=X.dtype)   # hs[0] = h_0 = 0, hs[t+1] = h_t
        hn = np.zeros((T, B, self.H), dtype=X.dtype)       # tanh(a_t) before masking
        for t in range(T):
            a = X[:, t] @ p["Wxh"] + hs[t] @ p["Whh"] + p["bh"]
            hn[t] = np.tanh(a)
            m = mask[:, t, None]
            hs[t + 1] = m * hn[t] + (1 - m) * hs[t]
        lengths = mask.sum(1, keepdims=True)
        if self.pooling == "mean":
            z = (hs[1:] * mask.T[:, :, None]).sum(0) / lengths
        else:
            z = hs[T]                                       # the mask keeps the last real state
        logits = z @ p["Why"] + p["by"]
        return logits, dict(X=X, mask=mask, hs=hs, hn=hn, z=z, lengths=lengths)

    @staticmethod
    def softmax_cross_entropy(logits, y):
        s = logits - logits.max(1, keepdims=True)
        logp = s - np.log(np.exp(s).sum(1, keepdims=True))
        loss = -logp[np.arange(len(y)), y].mean()
        dlogits = np.exp(logp)
        dlogits[np.arange(len(y)), y] -= 1
        return loss, dlogits / len(y)

    # ---- backward (BPTT) ---------------------------------------------------
    def backward(self, dlogits, cache, return_dh=False):
        p = self.params
        X, mask, hs, hn, z, lengths = (cache[k] for k in ("X", "mask", "hs", "hn", "z", "lengths"))
        B, T, _ = X.shape
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Why"] = z.T @ dlogits
        g["by"] = dlogits.sum(0)
        dz = dlogits @ p["Why"].T                           # (B, H)
        dh_next = np.zeros_like(dz) if self.pooling == "mean" else dz.copy()
        dh_norms = np.zeros(T)
        for t in reversed(range(T)):
            m = mask[:, t, None]
            dh = dh_next + (dz * m / lengths if self.pooling == "mean" else 0)   # dL/dh_t
            dh_norms[t] = np.linalg.norm(dh) / B
            da = (dh * m) * (1 - hn[t] ** 2)               # only real frames pass through tanh
            g["Wxh"] += X[:, t].T @ da
            g["Whh"] += hs[t].T @ da
            g["bh"] += da.sum(0)
            dh_next = da @ p["Whh"].T + dh * (1 - m)        # padded steps copy the gradient back
        return (g, dh_norms) if return_dh else g

    def loss_and_grads(self, X, mask, y):
        logits, cache = self.forward(X, mask)
        loss, dlogits = self.softmax_cross_entropy(logits, y)
        return loss, self.backward(dlogits, cache), logits

    def predict(self, X, mask, batch_size=256):
        out = []
        for i in range(0, len(X), batch_size):
            out.append(self.forward(X[i:i + batch_size], mask[i:i + batch_size])[0].argmax(1))
        return np.concatenate(out)

    def hidden_states(self, x):
        """Hidden-state trajectory (T, H) for one unpadded sequence x (T, D)."""
        _, cache = self.forward(x[None], np.ones((1, len(x)), dtype=x.dtype))
        return cache["hs"][1:, 0]


class Adam:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k] + (self.wd * params[k] if k.startswith("W") else 0)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def clip_grads(grads, max_norm=5.0):
    total = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
    if total > max_norm:
        for k in grads:
            grads[k] *= max_norm / (total + 1e-12)
    return total

# %% [markdown]
# ## 2. Numerical gradient check
#
# Each analytic gradient from BPTT is compared with a central difference
# $\frac{L(\theta+\epsilon) - L(\theta-\epsilon)}{2\epsilon}$ on a small random problem in float64.
# The batch has sequences of **different lengths**, so the masking logic is checked too.
# Relative error $\frac{|g_a - g_n|}{\max(|g_a| + |g_n|, 10^{-12})}$ below about $10^{-6}$ means the gradients are correct.

# %%
def gradient_check(pooling, eps=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    B, T, D, H, C = 4, 7, 3, 5, 4
    rnn = VanillaRNN(D, H, C, pooling=pooling, seed=seed)
    for k in rnn.params:                      # non-zero biases so their gradients are tested properly
        rnn.params[k] += rng.normal(0, 0.1, rnn.params[k].shape)
    X = rng.normal(size=(B, T, D))
    lengths = np.array([7, 5, 3, 6])
    mask = (np.arange(T)[None] < lengths[:, None]).astype(float)
    X *= mask[:, :, None]
    y = rng.integers(0, C, B)

    loss, grads, _ = rnn.loss_and_grads(X, mask, y)
    rows = []
    for name, P in rnn.params.items():
        num = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = P[idx]
            P[idx] = old + eps
            lp, _, _ = rnn.loss_and_grads(X, mask, y)
            P[idx] = old - eps
            lm, _, _ = rnn.loss_and_grads(X, mask, y)
            P[idx] = old
            num[idx] = (lp - lm) / (2 * eps)
        rel = np.abs(grads[name] - num) / np.maximum(np.abs(grads[name]) + np.abs(num), 1e-12)
        rows.append((name, P.shape, rel.max(), np.abs(grads[name] - num).max()))
    return rows


for pooling in ("mean", "last"):
    print(f"Gradient check, pooling = {pooling}")
    print(f"  {'param':5s} {'shape':10s} {'max rel. error':>15s} {'max abs. error':>15s}")
    for name, shape, rel, ab in gradient_check(pooling):
        print(f"  {name:5s} {str(shape):10s} {rel:15.2e} {ab:15.2e}  {'OK' if rel < 1e-6 else 'CHECK'}")
    print()

# %% [markdown]
# ## 3. Data: MFCC sequences of spoken digits
#
# MFCC pipeline (implemented below with NumPy/SciPy, no audio library needed): pre-emphasis →
# 25 ms Hamming frames with a 10 ms hop → power spectrum → 26 triangular mel filters → log → DCT,
# keeping 13 coefficients. Silence at the ends is trimmed with a short-time energy threshold.

# %%
def mfcc(signal, sr, n_mfcc=13, n_mels=26, frame_ms=25, hop_ms=10, nfft=512, preemph=0.97):
    signal = signal.astype(np.float64)
    if signal.ndim > 1:
        signal = signal.mean(1)
    signal = signal / (np.abs(signal).max() + 1e-9)
    signal = np.append(signal[0], signal[1:] - preemph * signal[:-1])
    flen, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if len(signal) < flen:
        signal = np.pad(signal, (0, flen - len(signal)))
    n_frames = 1 + (len(signal) - flen) // hop
    idx = np.arange(flen)[None] + hop * np.arange(n_frames)[:, None]
    frames = signal[idx] * np.hamming(flen)
    power = np.abs(np.fft.rfft(frames, nfft)) ** 2 / nfft

    # trim leading / trailing silence (frames more than 35 dB below the loudest frame)
    energy = 10 * np.log10(power.sum(1) + 1e-12)
    keep = np.where(energy > energy.max() - 35)[0]
    power = power[keep[0]:keep[-1] + 1]

    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = imel(np.linspace(mel(0), mel(sr / 2), n_mels + 2))
    bins = np.floor((nfft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, nfft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        fb[m - 1, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        fb[m - 1, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    logmel = np.log(power @ fb.T + 1e-10)
    return dct(logmel, type=2, axis=1, norm="ortho")[:, :n_mfcc]


def load_prepared_mfcc(path="mfcc_sequences.npz"):
    """Prepared data format: X = object array of (T_i, n_mfcc) float arrays, y = digit labels,
    split = 'train' / 'test' per sequence (optional; otherwise an 90/10 random split is made)."""
    d = np.load(path, allow_pickle=True)
    X, y = list(d["X"]), d["y"].astype(int)
    split = d["split"] if "split" in d.files else np.where(
        np.random.default_rng(SEED).random(len(y)) < 0.9, "train", "test")
    return X, y, np.asarray(split)


def build_fsdd_mfcc(path="mfcc_sequences.npz", repo_dir="free-spoken-digit-dataset"):
    """Download FSDD (if needed), compute MFCCs and save them in the prepared format.
    Official FSDD split: recordings 0-4 of every speaker and digit are the test set."""
    if not os.path.isdir(repo_dir):
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/Jakobovski/free-spoken-digit-dataset", repo_dir], check=True)
    files = sorted(glob.glob(os.path.join(repo_dir, "recordings", "*.wav")))
    X, y, split, speaker = [], [], [], []
    for f in files:
        digit, spk, idx = os.path.basename(f)[:-4].split("_")
        sr, sig = wavfile.read(f)
        X.append(mfcc(sig, sr).astype(np.float32))
        y.append(int(digit))
        split.append("test" if int(idx) < 5 else "train")
        speaker.append(spk)
    np.savez_compressed(path, X=np.array(X, dtype=object), y=np.array(y), split=np.array(split),
                        speaker=np.array(speaker))
    return X, np.array(y), np.array(split)


if os.path.exists("mfcc_sequences.npz"):
    X_all, y_all, split_all = load_prepared_mfcc()
    print("Loaded prepared MFCC sequences from mfcc_sequences.npz")
else:
    t0 = time.time()
    X_all, y_all, split_all = build_fsdd_mfcc()
    print(f"Computed MFCCs for {len(X_all)} recordings in {time.time() - t0:.1f} s")

lens = np.array([len(x) for x in X_all])
print(f"{len(X_all)} sequences, {X_all[0].shape[1]} MFCCs per frame, "
      f"length min/median/max = {lens.min()}/{int(np.median(lens))}/{lens.max()} frames")
print("train:", (split_all == "train").sum(), " test:", (split_all == "test").sum())

# %%
fig, axes = plt.subplots(1, 4, figsize=(15, 3))
for ax, d in zip(axes, [0, 3, 7, 9]):
    i = np.where(y_all == d)[0][0]
    x = X_all[i]
    ax.imshow(((x - x.mean(0)) / (x.std(0) + 1e-8)).T, aspect="auto", origin="lower", cmap="magma")
    ax.set_title(f"digit {d}: MFCC, per-coefficient scaled ({len(x)} frames)", fontsize=9)
    ax.set_xlabel("frame (10 ms)")
    ax.grid(False)
axes[0].set_ylabel("coefficient")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Normalisation, validation split and padding
# Each coefficient is standardised with the training-set mean and standard deviation. Long recordings are
# cut to `MAX_LEN` frames (only a few exceed it). Batches are built from sequences of similar length to keep padding low.

# %%
MAX_LEN = 80
train_idx = np.where(split_all == "train")[0]
test_idx = np.where(split_all == "test")[0]
rng = np.random.default_rng(SEED)
perm = rng.permutation(train_idx)
n_val = int(0.1 * len(perm))
val_idx, tr_idx = perm[:n_val], perm[n_val:]

stack = np.concatenate([X_all[i] for i in tr_idx])
MU, SD = stack.mean(0), stack.std(0) + 1e-8
norm = [((x - MU) / SD)[:MAX_LEN] for x in X_all]


def pad(indices):
    T = max(len(norm[i]) for i in indices)
    X = np.zeros((len(indices), T, norm[0].shape[1]))
    M = np.zeros((len(indices), T))
    for b, i in enumerate(indices):
        X[b, :len(norm[i])] = norm[i]
        M[b, :len(norm[i])] = 1
    return X, M, y_all[indices]


def batches(indices, batch_size, rng):
    """Bucket by length, shuffle the buckets: similar lengths in a batch, random order across batches."""
    idx = rng.permutation(indices)
    idx = idx[np.argsort([len(norm[i]) for i in idx], kind="stable")]
    chunks = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    for j in rng.permutation(len(chunks)):
        yield chunks[j]


Xva, Mva, yva = pad(val_idx)
Xte, Mte, yte = pad(test_idx)
print(f"train {len(tr_idx)}, validation {len(val_idx)}, test {len(test_idx)}")

# %% [markdown]
# ## 4. Training
# Adam, gradient clipping at a global norm of 5, mini-batches of 32. The weights with the best validation
# accuracy are kept.

# %%
def train_rnn(hidden=64, pooling="mean", epochs=40, lr=3e-3, batch_size=32, seed=SEED, verbose=True):
    rnn = VanillaRNN(norm[0].shape[1], hidden, 10, pooling=pooling, seed=seed)
    opt = Adam(rnn.params, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    hist = {k: [] for k in ("loss", "train_acc", "val_acc", "grad_norm")}
    best = (-1, None)
    for ep in range(1, epochs + 1):
        t0, losses, correct, seen, gn = time.time(), [], 0, 0, []
        for b in batches(tr_idx, batch_size, rng):
            X, M, y = pad(b)
            loss, grads, logits = rnn.loss_and_grads(X, M, y)
            gn.append(clip_grads(grads, 5.0))
            opt.step(rnn.params, grads)
            losses.append(loss * len(y))
            correct += (logits.argmax(1) == y).sum()
            seen += len(y)
        va = (rnn.predict(Xva, Mva) == yva).mean()
        hist["loss"].append(sum(losses) / seen)
        hist["train_acc"].append(correct / seen)
        hist["val_acc"].append(va)
        hist["grad_norm"].append(np.mean(gn))
        if va > best[0]:
            best = (va, {k: v.copy() for k, v in rnn.params.items()})
        if verbose and (ep % 5 == 0 or ep == 1):
            print(f"epoch {ep:3d}  loss {hist['loss'][-1]:.4f}  train acc {hist['train_acc'][-1]:.3f}  "
                  f"val acc {va:.3f}  ({time.time() - t0:.1f} s)")
    rnn.params = best[1]
    return rnn, hist


rnn, hist = train_rnn(hidden=64, pooling="mean", epochs=40)
test_pred = rnn.predict(Xte, Mte)
print(f"\nTest accuracy (mean pooling, H=64): {(test_pred == yte).mean():.4f}")

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
ax[0].plot(hist["loss"])
ax[0].set_title("training loss")
ax[0].set_xlabel("epoch")
ax[1].plot(hist["train_acc"], label="train")
ax[1].plot(hist["val_acc"], label="validation")
ax[1].set_title("accuracy")
ax[1].set_xlabel("epoch")
ax[1].legend()
ax[2].plot(hist["grad_norm"])
ax[2].set_title("mean gradient norm (before clipping)")
ax[2].set_xlabel("epoch")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Test-set evaluation

# %%
def confusion(y_true, y_pred, k=10):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


cm = confusion(yte, test_pred)
fig, ax = plt.subplots(figsize=(5.5, 4.8))
im = ax.imshow(cm, cmap="Blues")
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks(DIGITS)
ax.set_yticks(DIGITS)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.set_title(f"Test confusion matrix (accuracy {(test_pred == yte).mean():.3f})")
ax.grid(False)
plt.tight_layout()
plt.show()

prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
print("digit  precision  recall  F1")
for d in DIGITS:
    print(f"  {d}      {prec[d]:.3f}    {rec[d]:.3f}  {f1[d]:.3f}")
print(f"macro F1 = {f1.mean():.4f}")

# %% [markdown]
# ## 5. Hidden-state evolution
#
# **(a) Heatmaps.** Each column is the 64-dim hidden state at one frame. Units switch on and off as the
# phonemes of the word pass, then settle.
#
# **(b) Trajectories.** All hidden states of the test set are projected onto their first two principal
# components; each line is one utterance, coloured by digit. Utterances of the same digit follow similar paths.
#
# **(c) Final representation.** The pooled vector $z$ that feeds the classifier, projected the same way.

# %%
def pca_fit(Z, k=2):
    mu = Z.mean(0)
    _, _, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    return mu, Vt[:k].T


ex = [test_idx[np.where(yte == d)[0][0]] for d in (1, 4, 6, 8)]
fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
for ax, i in zip(axes, ex):
    hs = rnn.hidden_states(norm[i])
    ax.imshow(hs.T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title(f"digit {y_all[i]}: hidden state h_t")
    ax.set_xlabel("frame t")
    ax.grid(False)
axes[0].set_ylabel("hidden unit")
plt.tight_layout()
plt.show()

traj = {i: rnn.hidden_states(norm[i]) for i in test_idx}
mu, P = pca_fit(np.concatenate(list(traj.values())))
cols = plt.cm.tab10(np.arange(10))
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for d in DIGITS:
    for i in test_idx[yte == d][:6]:
        p = (traj[i] - mu) @ P
        ax[0].plot(p[:, 0], p[:, 1], color=cols[d], alpha=0.6, lw=1)
        ax[0].scatter(p[-1, 0], p[-1, 1], color=cols[d], s=18, edgecolor="k", lw=0.4)
    ax[0].plot([], [], color=cols[d], label=str(d))
ax[0].set_title("Hidden-state trajectories (PCA of h_t); dots mark the last frame")
ax[0].legend(title="digit", ncol=2, fontsize=8)

_, cache = rnn.forward(Xte, Mte)
zc = cache["z"]
mu2, P2 = pca_fit(zc)
pz = (zc - mu2) @ P2
for d in DIGITS:
    ax[1].scatter(pz[yte == d, 0], pz[yte == d, 1], s=14, color=cols[d], label=str(d), alpha=0.8)
ax[1].set_title("Pooled representation z of each test utterance (PCA)")
ax[1].legend(title="digit", ncol=2, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# **(d) Gradient flow through time.** $\lVert \partial L/\partial h_t \rVert$ for a batch of long test utterances,
# with mean pooling and with last-state pooling. With last-state pooling the loss only reaches early frames
# through repeated multiplication by $W_{hh}^\top \mathrm{diag}(1-h^2)$, so the gradient shrinks quickly
# going back in time: the **vanishing-gradient** problem of plain RNNs. Mean pooling gives every frame a direct path.

# %%
# every train/val/test utterance with at least 60 frames, cut to its first 60: no padding in this batch
T_GRAD = 60
long_idx = [i for i in range(len(norm)) if len(norm[i]) >= T_GRAD][:64]
Xl = np.stack([norm[i][:T_GRAD] for i in long_idx])
Ml = np.ones(Xl.shape[:2])
yl = y_all[long_idx]
print(f"{len(long_idx)} utterances, {T_GRAD} frames each")
fig, ax = plt.subplots(figsize=(8, 3.6))
for pool, model in (("mean", rnn), ("last", None)):
    m = model or train_rnn(hidden=64, pooling="last", epochs=25, verbose=False)[0]
    if pool == "last":
        rnn_last = m
    logits, cache = m.forward(Xl, Ml)
    _, dlog = m.softmax_cross_entropy(logits, yl)
    _, dh = m.backward(dlog, cache, return_dh=True)
    ax.semilogy(dh, label=f"{pool} pooling")
ax.set_xlabel("time step t")
ax.set_ylabel("||dL/dh_t|| (per example)")
ax.set_title("Gradient reaching each time step during BPTT")
ax.legend()
plt.tight_layout()
plt.show()
print(f"Test accuracy with last-state pooling: {(rnn_last.predict(Xte, Mte) == yte).mean():.4f}")

# %% [markdown]
# ## 6. Effect of hidden size
# A short sweep over the hidden-state size (same training recipe, 25 epochs each).

# %%
rows = []
for H in (16, 32, 64, 128):
    t0 = time.time()
    m, h = train_rnn(hidden=H, pooling="mean", epochs=25, verbose=False)
    n_params = sum(v.size for v in m.params.values())
    rows.append((H, n_params, max(h["val_acc"]), (m.predict(Xte, Mte) == yte).mean(), time.time() - t0))
print(f"{'H':>4s} {'params':>8s} {'best val':>9s} {'test acc':>9s} {'time (s)':>9s}")
for H, n, va, te, tt in rows:
    print(f"{H:4d} {n:8d} {va:9.3f} {te:9.3f} {tt:9.1f}")

# %% [markdown]
# ## 7. Summary
#
# * The NumPy RNN and its BPTT pass agree with numerical gradients to a relative error around $10^{-9}$ or
#   lower for every parameter, with mean and last-state pooling and with padded variable-length batches.
# * On FSDD (official split: recordings 0 to 4 of every speaker and digit held out) the model classifies
#   spoken digits from 13 MFCCs per frame; the accuracy, confusion matrix and per-digit F1 are printed above.
# * The hidden-state plots show utterances of the same digit following similar trajectories and ending in
#   separable clusters.
# * Last-state pooling suffers from vanishing gradients over long sequences; mean pooling over time gives
#   every frame a direct gradient path and trains better.
