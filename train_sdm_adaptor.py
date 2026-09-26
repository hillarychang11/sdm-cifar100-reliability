"""
Trains the SDM exemplar adaptor on top of FROZEN, already-extracted
ResNet-18 features (see extract_features.py -- run that first).

This is the loop described in Section 3.1.6 of the Schmaltz paper: after
every RECOMPUTE_EVERY epochs, we recompute q and d for the training set
using the adaptor's current h' representation, then use those updated
values in the SDM loss (Eq. 7) for the next stretch of training.

COMPUTE WARNING: recomputing q/d requires an all-pairs nearest-neighbor
search over the training set (n_train x n_train). At full CIFAR-100 scale
(45,000 training points), this is ~2 billion distance computations per
recompute -- slow but doable on a GPU, painful on CPU. Two knobs to make
this tractable on a laptop/Colab:
  --nn_subsample : only use a random subsample of the training set as the
                   "reference" set for nearest-neighbor lookups (this is
                   a legitimate scoping decision -- note it in your writeup)
  --recompute_every : how many epochs between recomputes (paper does every
                      epoch; start higher, e.g. 5, and tighten if time allows)

Usage:
    python train_sdm_adaptor.py --epochs 30 --recompute_every 5 --nn_subsample 10000
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sdm import (ExemplarAdaptor, compute_similarity_and_nearest_distance,
                  build_classwise_distance_cdfs, compute_distance_signal)


def load_split(name, out_dir="outputs"):
    logits = np.load(f"{out_dir}/{name}_logits.npy")
    features = np.load(f"{out_dir}/{name}_features.npy")
    labels = np.load(f"{out_dir}/{name}_labels.npy")
    return logits, features, labels


def sdm_loss(z_prime, q, d, labels, num_classes):
    """
    Eq. 7's loss, in log-base-(2+q) form rewritten as a standard
    cross-entropy with rescaled logits -- mathematically equivalent to
    the paper's loss, easier to implement stably with PyTorch's built-in
    cross_entropy.

    log_{2+q}(x) = ln(x) / ln(2+q), so scaling logits by d and dividing
    the resulting cross-entropy by ln(2+q) reproduces Eq. 7's change of base.
    """
    d_t = torch.as_tensor(d, dtype=torch.float32, device=z_prime.device)
    q_t = torch.as_tensor(q, dtype=torch.float32, device=z_prime.device)
    labels_t = torch.as_tensor(labels, dtype=torch.long, device=z_prime.device)

    scaled_logits = d_t[:, None] * z_prime
    ce = nn.functional.cross_entropy(scaled_logits, labels_t, reduction="none")
    log_base = torch.log(2 + q_t)
    per_example_loss = ce / torch.clamp(log_base, min=1e-6)
    return per_example_loss.mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--recompute_every", type=int, default=5)
    parser.add_argument("--nn_subsample", type=int, default=10000,
                         help="Reference set size for nearest-neighbor lookups")
    parser.add_argument("--num_classes", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out_dir", type=str, default="outputs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_logits, train_features, train_labels = load_split("train", args.out_dir)
    train_pred_initial = train_logits.argmax(axis=1)
    train_correct_initial = (train_pred_initial == train_labels)

    # Subsample the reference set for nearest-neighbor lookups if requested.
    rng = np.random.RandomState(0)
    if args.nn_subsample < len(train_features):
        ref_idx = rng.choice(len(train_features), size=args.nn_subsample, replace=False)
    else:
        ref_idx = np.arange(len(train_features))

    adaptor = ExemplarAdaptor(input_dim=train_features.shape[1],
                               num_classes=args.num_classes).to(device)
    optimizer = optim.Adam(adaptor.parameters(), lr=args.lr)

    train_features_t = torch.as_tensor(train_features, dtype=torch.float32, device=device)

    # Initialize q, d with the paper's cold-start values (equivalent to
    # standard softmax with temperature 1): q = e - 2, d = 1.
    q = np.full(len(train_features), np.e - 2, dtype=np.float32)
    d = np.ones(len(train_features), dtype=np.float32)

    batch_size = 256
    n = len(train_features)

    for epoch in range(args.epochs):
        # --- Periodically recompute q and d using the adaptor's CURRENT h' ---
        if epoch % args.recompute_every == 0:
            adaptor.eval()
            with torch.no_grad():
                h_prime_all, z_prime_all = adaptor(train_features_t)
                h_prime_all = h_prime_all.cpu().numpy()
                z_prime_all = z_prime_all.cpu().numpy()

            ref_hprime = h_prime_all[ref_idx]
            ref_pred = z_prime_all[ref_idx].argmax(axis=1)
            ref_correct = (ref_pred == train_labels[ref_idx])

            query_pred = z_prime_all.argmax(axis=1)
            q, d_nearest = compute_similarity_and_nearest_distance(
                h_prime_all, ref_hprime, ref_pred, ref_correct, query_pred
            )

            cal_size = min(5000, len(ref_idx))
            cal_sub_idx = ref_idx[:cal_size]
            cdfs, _, _ = build_classwise_distance_cdfs(
                h_prime_all[cal_sub_idx], ref_pred[:cal_size], ref_correct[:cal_size],
                train_labels[cal_sub_idx], ref_hprime, ref_pred, ref_correct,
                args.num_classes
            )
            d = compute_distance_signal(d_nearest, cdfs, args.num_classes)
            print(f"[epoch {epoch}] recomputed q (mean={q.mean():.2f}) "
                  f"and d (mean={d.mean():.3f})")

        # --- One epoch of adaptor training with the current q, d ---
        adaptor.train()
        perm = rng.permutation(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            batch_feats = train_features_t[idx]
            batch_labels = train_labels[idx]
            batch_q = q[idx]
            batch_d = d[idx]

            _, z_prime = adaptor(batch_feats)
            loss = sdm_loss(z_prime, batch_q, batch_d, batch_labels, args.num_classes)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)

        print(f"Epoch {epoch+1}/{args.epochs} | avg loss {total_loss / n:.4f}")

    torch.save({"adaptor_state_dict": adaptor.state_dict(),
                "nn_subsample": args.nn_subsample,
                "num_classes": args.num_classes},
               f"{args.out_dir}/sdm_adaptor.pt")
    print(f"Saved adaptor to {args.out_dir}/sdm_adaptor.pt")


if __name__ == "__main__":
    main()
