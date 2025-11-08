"""
evaluate_dataset.py
Compute per-image metrics (TPR, FPR, Precision, Recall, F-measure)
for copy–move forgery detection results.
"""

import os, cv2, numpy as np
import pandas as pd

def evaluate_masks(pred_dir, gt_dir, threshold=128, save_csv="results.csv"):
    results = []
    files = [f for f in os.listdir(pred_dir) if f.lower().endswith(('.png', '.jpg', '.bmp'))]
    for fname in files:
        gt_path = os.path.join(gt_dir, fname)
        pred_path = os.path.join(pred_dir, fname)
        if not os.path.exists(gt_path):
            continue
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        pr = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        gt_bin = (gt >= threshold).astype(np.uint8)
        pr_bin = (pr >= threshold).astype(np.uint8)
        TP = np.logical_and(pr_bin == 1, gt_bin == 1).sum()
        FP = np.logical_and(pr_bin == 1, gt_bin == 0).sum()
        FN = np.logical_and(pr_bin == 0, gt_bin == 1).sum()
        TN = np.logical_and(pr_bin == 0, gt_bin == 0).sum()
        precision = TP / (TP + FP + 1e-8)
        recall = TP / (TP + FN + 1e-8)
        fmeasure = 2 * precision * recall / (precision + recall + 1e-8)
        tpr = recall
        fpr = FP / (FP + TN + 1e-8)
        results.append({
            "Image": fname,
            "TPR": round(tpr * 100, 2),
            "FPR": round(fpr * 100, 2),
            "Precision": round(precision * 100, 2),
            "Recall": round(recall * 100, 2),
            "F-measure": round(fmeasure * 100, 2)
        })
    df = pd.DataFrame(results)
    df.to_csv(save_csv, index=False)
    print(f"Saved results to {save_csv}")
    print(df.describe())
    return df

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate predicted forgery masks against ground truth.")
    parser.add_argument("--pred", type=str, required=True, help="Folder of predicted binary masks.")
    parser.add_argument("--gt", type=str, required=True, help="Folder of ground truth masks.")
    parser.add_argument("--out", type=str, default="results.csv", help="Output CSV file.")
    args = parser.parse_args()
    evaluate_masks(args.pred, args.gt, save_csv=args.out)
