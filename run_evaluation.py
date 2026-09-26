"""
The final comparison script -- run this after:
  1. train.py               (train the ResNet-18 backbone)
  2. extract_features.py    (save logits/features for every split)
  3. train_sdm_adaptor.py   (train the SDM exemplar adaptor)

Produces the actual results table for your Slide 7 research questions:
comparing MSP, entropy, temperature scaling, feature distance, and SDM
across clean CIFAR-100, each CIFAR-100-C severity, and SVHN (OOD).

Usage:
    python run_evaluation.py --out_dir outputs --corruptions gaussian_noise motion_blur
"""

import argparse
import numpy as np
import torch

from baselines import (max_softmax_probability, negative_entropy,
                        fit_temperature, temperature_scaled_confidence,
                        feature_distance_score)
from sdm import ExemplarAdaptor, sdm_activation
from evaluate import summarize_method


def load_split(name, out_dir):
    logits = np.load(f"{out_dir}/{name}_logits.npy")
    features = np.load(f"{out_dir}/{name}_features.npy")
    labels = np.load(f"{out_dir}/{name}_labels.npy")
    return logits, features, labels


def compute_sdm_scores_for_split(features, adaptor, device, train_hprime,
                                  train_pred, train_correct, classwise_cdfs,
                                  num_classes):
    """
    Computes SDM confidence (the top-class SDM probability) for a new
    split, given the already-trained adaptor and the cached training-set
    h'/predictions/correctness needed for similarity + distance lookups.
    """
    from sdm import compute_similarity_and_nearest_distance, compute_distance_signal

    adaptor.eval()
    with torch.no_grad():
        feats_t = torch.as_tensor(features, dtype=torch.float32, device=device)
        h_prime, z_prime = adaptor(feats_t)
        h_prime = h_prime.cpu().numpy()
        z_prime = z_prime.cpu().numpy()

    pred = z_prime.argmax(axis=1)
    q, d_nearest = compute_similarity_and_nearest_distance(
        h_prime, train_hprime, train_pred, train_correct, pred
    )
    d = compute_distance_signal(d_nearest, classwise_cdfs, num_classes)

    sdm_probs = sdm_activation(z_prime, q, d)
    sdm_confidence = sdm_probs[np.arange(len(sdm_probs)), pred]
    return sdm_confidence, pred, q, d


def run_all_methods(split_name, logits, features, labels, train_features,
                     cal_logits, cal_labels, temperature,
                     sdm_confidence=None, sdm_pred=None,
                     ood_scores_dict=None):
    """Runs and prints every baseline method (and SDM, if provided) for one split."""
    pred = logits.argmax(axis=1)
    correct = (pred == labels)

    print(f"\n--- {split_name} (n={len(labels)}, accuracy={correct.mean():.4f}) ---")

    msp = max_softmax_probability(logits)
    summarize_method("MSP", msp, correct,
                      ood_scores_dict.get("msp") if ood_scores_dict else None)

    neg_ent = negative_entropy(logits)
    summarize_method("Negative entropy", neg_ent, correct,
                      ood_scores_dict.get("entropy") if ood_scores_dict else None)

    temp_conf = temperature_scaled_confidence(logits, temperature)
    summarize_method("Temperature scaling", temp_conf, correct,
                      ood_scores_dict.get("temp") if ood_scores_dict else None)

    feat_dist = feature_distance_score(features, train_features)
    summarize_method("Feature distance", feat_dist, correct,
                      ood_scores_dict.get("feat_dist") if ood_scores_dict else None)

    if sdm_confidence is not None:
        sdm_correct = (sdm_pred == labels)
        summarize_method("SDM", sdm_confidence, sdm_correct,
                          ood_scores_dict.get("sdm") if ood_scores_dict else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--num_classes", type=int, default=100)
    parser.add_argument("--corruptions", type=str, nargs="*", default=[])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Load everything needed once ---
    train_logits, train_features, train_labels = load_split("train", args.out_dir)
    cal_logits, cal_features, cal_labels = load_split("cal", args.out_dir)
    test_logits, test_features, test_labels = load_split("test_clean", args.out_dir)
    svhn_logits, svhn_features, svhn_labels = load_split("test_svhn", args.out_dir)

    temperature = fit_temperature(cal_logits, cal_labels)
    print(f"Fitted temperature: {temperature:.4f}")

    # --- Load the trained SDM adaptor and precompute training-set references ---
    ckpt = torch.load(f"{args.out_dir}/sdm_adaptor.pt", map_location=device)
    adaptor = ExemplarAdaptor(input_dim=train_features.shape[1],
                              num_classes=args.num_classes).to(device)
    adaptor.load_state_dict(ckpt["adaptor_state_dict"])
    adaptor.eval()

    with torch.no_grad():
        train_feats_t = torch.as_tensor(train_features, dtype=torch.float32, device=device)
        train_hprime, train_zprime = adaptor(train_feats_t)
        train_hprime = train_hprime.cpu().numpy()
    train_pred = train_zprime.argmax(dim=1).cpu().numpy()
    train_correct = (train_pred == train_labels)

    from sdm import build_classwise_distance_cdfs
    classwise_cdfs, _, _ = build_classwise_distance_cdfs(
        train_hprime[:5000], train_pred[:5000], train_correct[:5000],
        train_labels[:5000], train_hprime, train_pred, train_correct,
        args.num_classes
    )

    # --- Clean CIFAR-100 test ---
    sdm_conf_clean, sdm_pred_clean, _, _ = compute_sdm_scores_for_split(
        test_features, adaptor, device, train_hprime, train_pred, train_correct,
        classwise_cdfs, args.num_classes
    )
    run_all_methods("CIFAR-100 (clean)", test_logits, test_features, test_labels,
                     train_features, cal_logits, cal_labels, temperature,
                     sdm_conf_clean, sdm_pred_clean)

    # --- SVHN (OOD) -- computed jointly with clean test for AUROC/FPR95 ---
    sdm_conf_svhn, sdm_pred_svhn, _, _ = compute_sdm_scores_for_split(
        svhn_features, adaptor, device, train_hprime, train_pred, train_correct,
        classwise_cdfs, args.num_classes
    )
    msp_svhn = max_softmax_probability(svhn_logits)
    ent_svhn = negative_entropy(svhn_logits)
    temp_svhn = temperature_scaled_confidence(svhn_logits, temperature)
    feat_dist_svhn = feature_distance_score(svhn_features, train_features)

    ood_scores_dict = {
        "msp": msp_svhn, "entropy": ent_svhn, "temp": temp_svhn,
        "feat_dist": feat_dist_svhn, "sdm": sdm_conf_svhn,
    }
    print("\n=== OOD comparison: CIFAR-100 (ID) vs SVHN (OOD) ===")
    run_all_methods("CIFAR-100 vs SVHN", test_logits, test_features, test_labels,
                     train_features, cal_logits, cal_labels, temperature,
                     sdm_conf_clean, sdm_pred_clean, ood_scores_dict)

    # --- Each requested CIFAR-100-C corruption / severity ---
    for corruption in args.corruptions:
        for severity in range(1, 6):
            name = f"test_c_{corruption}_sev{severity}"
            try:
                c_logits, c_features, c_labels = load_split(name, args.out_dir)
            except FileNotFoundError:
                print(f"Skipping {name} (not found -- did you extract it?)")
                continue
            sdm_conf_c, sdm_pred_c, _, _ = compute_sdm_scores_for_split(
                c_features, adaptor, device, train_hprime, train_pred, train_correct,
                classwise_cdfs, args.num_classes
            )
            run_all_methods(f"{corruption} severity {severity}", c_logits, c_features,
                             c_labels, train_features, cal_logits, cal_labels,
                             temperature, sdm_conf_c, sdm_pred_c)


if __name__ == "__main__":
    main()
