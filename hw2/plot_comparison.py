import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# Load Loss Files
# --------------------------------------------------
loss_onehot = np.load("loss_onehot.npy")
loss_bow = np.load("loss_bow.npy")
loss_w2v = np.load("loss_w2v.npy")
loss_bert = np.load("loss_bert.npy")

all_losses = [loss_onehot, loss_bow, loss_w2v, loss_bert]
titles = ["One-Hot", "Bag-of-Words", "Word2Vec", "BERT"]

# --------------------------------------------------
# Compute Identical Axis Limits
# --------------------------------------------------
max_steps = max(len(l) for l in all_losses)
min_loss = min(min(l) for l in all_losses)
max_loss = max(max(l) for l in all_losses)

# --------------------------------------------------
# Create Side-by-Side Plots
# --------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(20, 4))

for ax, loss, title in zip(axes, all_losses, titles):
    ax.plot(loss)
    ax.set_title(title)
    ax.set_xlabel("Gradient Update Step")
    ax.set_ylabel("Training Loss")
    ax.set_xlim(0, max_steps)
    ax.set_ylim(min_loss, max_loss)
    ax.grid(True)

plt.tight_layout()
plt.savefig("model_loss_comparison.png")
plt.show()

print("Saved model_loss_comparison.png")