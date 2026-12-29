#!/usr/bin/env python3
"""Offline same-team ReID retrieval benchmark and linear projection head trainer.

Evaluates same-team player retrieval (Rank-1, mAP, ROC-AUC, positive/negative cosine
separation) on labelled broadcast clips under strict zero-leakage splits:
  - Time split: train on label frames k < split_k, test on held-out k >= split_k.
  - Leave-One-Clip-Out (LOCO): train on N-1 clips, test on the unseen held-out clip.

Example:
  python src/train_reid_head.py \
      --clips clip1_labels.json:clip1.mp4 clip2_labels.json:clip2.mp4 clip3_labels.json:clip3.mp4 \
      --reid models/osnet_x0_25_msmt17.pt
"""
import argparse
import json
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from reid_embedder import FieldHockeyReID, turf_mask_crop, part_color_hist
import safe_output


def torso_color_hist(bgr: np.ndarray) -> np.ndarray:
    """Baseline turf-masked torso (25%-70% height) HSV+Lab colour histogram."""
    h = bgr.shape[0]
    y25 = max(1, int(round(0.25 * h)))
    y70 = max(y25 + 1, int(round(0.70 * h)))
    sub = bgr[y25:y70, :]
    m = ~turf_mask_crop(sub)
    if int(m.sum()) < 10:
        m = np.ones((sub.shape[0], sub.shape[1]), dtype=bool)
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(sub, cv2.COLOR_BGR2LAB)
    vec = np.concatenate([
        np.histogram(hsv[:, :, 0][m], bins=12, range=(0, 180))[0].astype(np.float32),
        np.histogram(hsv[:, :, 1][m], bins=6, range=(0, 256))[0].astype(np.float32),
        np.histogram(hsv[:, :, 2][m], bins=6, range=(0, 256))[0].astype(np.float32),
        np.histogram(lab[:, :, 1][m], bins=6, range=(0, 256))[0].astype(np.float32),
        np.histogram(lab[:, :, 2][m], bins=6, range=(0, 256))[0].astype(np.float32),
    ])
    return vec / (np.linalg.norm(vec) + 1e-8)


def eval_same_team_retrieval(embs, meta, k_min=100, k_max=149, min_k_gap=3):
    """Evaluate same-team retrieval (Rank-1, mAP, ROC-AUC, pos/neg cosine)."""
    idx = [i for i, m in enumerate(meta) if k_min <= m[1] <= k_max]
    E = embs[idx]
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    M = [meta[i] for i in idx]
    S = E @ E.T
    r1_hits, aps, pos_sims, neg_sims = [], [], [], []
    for i in range(len(M)):
        ci, ki, pi, ti = M[i]
        gal = [j for j in range(len(M)) if M[j][0] == ci and M[j][3] == ti and abs(M[j][1] - ki) >= min_k_gap]
        if not gal:
            continue
        labels = np.array([1 if M[j][2] == pi else 0 for j in gal])
        if labels.sum() == 0 or labels.sum() == len(labels):
            continue
        scores = S[i, gal]
        pos_sims.extend(scores[labels == 1].tolist())
        neg_sims.extend(scores[labels == 0].tolist())
        order = np.argsort(-scores)
        lab_ord = labels[order]
        r1_hits.append(int(lab_ord[0] == 1))
        cum = np.cumsum(lab_ord)
        prec = cum / (np.arange(len(lab_ord)) + 1)
        aps.append(float((prec * lab_ord).sum() / lab_ord.sum()))
    pos_m = float(np.mean(pos_sims))
    neg_m = float(np.mean(neg_sims))
    y_true = np.concatenate([np.ones(len(pos_sims)), np.zeros(len(neg_sims))])
    y_score = np.concatenate([pos_sims, neg_sims])
    return dict(
        rank1=round(100.0 * float(np.mean(r1_hits)), 2),
        mAP=round(100.0 * float(np.mean(aps)), 2),
        auc=round(float(roc_auc_score(y_true, y_score)), 4),
        pos_cos=round(pos_m, 4),
        neg_cos=round(neg_m, 4),
        margin=round(pos_m - neg_m, 4),
        n_queries=len(r1_hits),
    )


def train_same_team_projection(X_tr, meta_tr, out_dim=128, epochs=120, lr=3e-3, weight_decay=1e-2):
    """Train a linear metric projection head with hard-negative same-team triplet loss."""
    torch.manual_seed(42)
    X_t = torch.from_numpy(X_tr.astype(np.float32))
    pid_keys = [f"{m[0]}_{m[3]}_{m[2]}" for m in meta_tr]
    team_keys = [f"{m[0]}_{m[3]}" for m in meta_tr]
    uniq_p = {k: i for i, k in enumerate(sorted(set(pid_keys)))}
    uniq_t = {k: i for i, k in enumerate(sorted(set(team_keys)))}
    y_p = torch.tensor([uniq_p[k] for k in pid_keys])
    y_t = torch.tensor([uniq_t[k] for k in team_keys])

    proj = nn.Linear(X_tr.shape[1], out_dim, bias=False)
    opt = torch.optim.AdamW(proj.parameters(), lr=lr, weight_decay=weight_decay)
    same_p = y_p[:, None] == y_p[None, :]
    same_t = y_t[:, None] == y_t[None, :]
    eye = torch.eye(len(y_p), dtype=torch.bool)
    pos_mask = same_p & (~eye)
    neg_mask = same_t & (~same_p)
    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)

    for _ in range(epochs):
        opt.zero_grad()
        Z = F.normalize(proj(X_t), dim=1)
        sim = Z @ Z.T
        pos_hard = sim.masked_fill(~pos_mask, 2.0).min(dim=1).values
        neg_hard = sim.masked_fill(~neg_mask, -2.0).max(dim=1).values
        pos_mean = (sim * pos_mask.float()).sum(dim=1) / (pos_mask.float().sum(dim=1) + 1e-6)
        neg_mean = (sim * neg_mask.float()).sum(dim=1) / (neg_mask.float().sum(dim=1) + 1e-6)
        loss = (
            F.relu(0.25 + neg_hard[valid] - pos_hard[valid]).mean()
            + F.relu(0.25 + neg_mean[valid] - pos_mean[valid]).mean()
        )
        loss.backward()
        opt.step()
    return proj.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True, help="Pairs of labels.json:video.mp4")
    ap.add_argument("--reid", required=True, help="OSNet-x0.25 weights (.pt or .onnx)")
    ap.add_argument("--first", type=int, default=60)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--split_k", type=int, default=100, help="Held-out evaluation starts at k >= split_k")
    ap.add_argument("--out_json", default=None)
    safe_output.add_cli_args(ap)
    a = ap.parse_args()
    safe_output.configure_cli(a, [getattr(a, 'out_json', None)])

    t0 = time.perf_counter()
    emb_raw = FieldHockeyReID(a.reid, mode="raw")
    emb_hf = FieldHockeyReID(a.reid, mode="part_hf")

    all_meta, raw_list, hf_list, hist_list = [], [], [], []
    for cid, spec in enumerate(a.clips):
        lp, vp = spec.split(":", 1)
        G = json.load(open(lp))
        team_map = {p["id"]: p["team"] for p in G["players"]}
        need = {}
        for v in G["frames"].values():
            k = v["k"]
            wf = a.first + a.step * k
            for pid, e in v["players"].items():
                if e.get("status") == "box":
                    need.setdefault(wf, []).append((k, pid, e["bbox"]))
        cap = cv2.VideoCapture(vp)
        crops, meta = [], []
        fi = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fi in need:
                H, W = frame.shape[:2]
                for k, pid, b in need[fi]:
                    x1, y1, x2, y2 = [int(round(v)) for v in b]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(W, max(x1 + 2, x2)), min(H, max(y1 + 2, y2))
                    crops.append(frame[y1:y2, x1:x2])
                    meta.append((cid, k, pid, team_map[pid]))
            fi += 1
        cap.release()
        all_meta.extend(meta)
        raw_list.append(emb_raw.embed_crops(crops))
        hf_list.append(emb_hf.embed_crops(crops))
        hist_list.append(np.vstack([torso_color_hist(c) for c in crops]))

    E_raw = np.vstack(raw_list)
    E_hf = np.vstack(hf_list)
    E_hist = np.vstack(hist_list)
    k_max = max(m[1] for m in all_meta)

    results = {
        "baseline_torso_hist": eval_same_team_retrieval(E_hist, all_meta, a.split_k, k_max),
        "osnet_raw": eval_same_team_retrieval(E_raw, all_meta, a.split_k, k_max),
        "osnet_turf_masked_part_hf": eval_same_team_retrieval(E_hf, all_meta, a.split_k, k_max),
    }

    # Time-split linear projection head
    tr_idx = [i for i, m in enumerate(all_meta) if m[1] < a.split_k]
    proj_t = train_same_team_projection(E_hf[tr_idx], [all_meta[i] for i in tr_idx])
    with torch.no_grad():
        Z_time = F.normalize(proj_t(torch.from_numpy(E_hf.astype(np.float32))), dim=1).numpy()
    results["linear_proj_time_split"] = eval_same_team_retrieval(Z_time, all_meta, a.split_k, k_max)

    # LOCO linear projection head (only when >= 2 clips)
    if len(a.clips) >= 2:
        Z_loco = np.zeros((len(all_meta), 128), dtype=np.float32)
        for hold in range(len(a.clips)):
            tr_i = [i for i, m in enumerate(all_meta) if m[0] != hold]
            te_i = [i for i, m in enumerate(all_meta) if m[0] == hold]
            pr = train_same_team_projection(E_hf[tr_i], [all_meta[i] for i in tr_i])
            with torch.no_grad():
                Z_loco[te_i] = F.normalize(pr(torch.from_numpy(E_hf[te_i].astype(np.float32))), dim=1).numpy()
        results["linear_proj_loco"] = eval_same_team_retrieval(Z_loco, all_meta, a.split_k, k_max)

    for name, m in results.items():
        print(f"{name:28s} | R1={m['rank1']:5.2f}% mAP={m['mAP']:5.2f}% AUC={m['auc']:.4f} "
              f"pos={m['pos_cos']:.3f} neg={m['neg_cos']:.3f} margin={m['margin']:+.3f}")
    print(f"Done in {time.perf_counter() - t0:.2f}s ({len(all_meta)} crops)")
    if a.out_json:
        json.dump(results, safe_output.cli_open(a.out_json, "w"), indent=2)


if __name__ == "__main__":
    main()
