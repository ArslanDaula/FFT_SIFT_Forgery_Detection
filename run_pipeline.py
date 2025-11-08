import os, cv2
from fft_sift import run_fft_sift_pipeline
import argparse

def visualize_results(img_path, out_dir, params=None):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    res = run_fft_sift_pipeline(img, params=params, debug=True)
    base = os.path.splitext(os.path.basename(img_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    filtered_path = os.path.join(out_dir, base + "_filtered.png")
    mask_path = os.path.join(out_dir, base + "_mask.png")
    overlay_path = os.path.join(out_dir, base + "_overlay.png")
    cv2.imwrite(filtered_path, res['filtered'])
    cv2.imwrite(mask_path, res['mask'])
    mask_colored = cv2.applyColorMap(res['mask'], cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.7, mask_colored, 0.3, 0)
    cv2.imwrite(overlay_path, overlay)
    print('Saved:', filtered_path, mask_path, overlay_path)
    return filtered_path, mask_path, overlay_path

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run FFT-SIFT pipeline on an image.')
    parser.add_argument('--image', type=str, required=True, help='Path to input image (BGR).')
    parser.add_argument('--out', type=str, default='./out', help='Output directory.')
    args = parser.parse_args()
    visualize_results(args.image, args.out)