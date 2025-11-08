import cv2
import numpy as np
from sklearn.cluster import DBSCAN
import warnings

# ------------------ Utilities ------------------
def ensure_gray(img):
    if img is None:
        raise ValueError("Input image is None")
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

# ------------------ FFT Filtering ------------------
def butterworth_highpass(shape, D0=280, n=2):
    """Create a Butterworth high-pass filter mask.
    shape: (rows, cols)
    D0: cutoff frequency (in pixels)
    n: order
    Returns mask of shape (rows, cols) with floats in (0,1)
    """
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    y = np.arange(rows) - crow
    x = np.arange(cols) - ccol
    X, Y = np.meshgrid(x, y)
    D = np.sqrt(X**2 + Y**2)
    # avoid division by zero
    H = 1.0 / (1.0 + (D0 / (D + 1e-8))**(2*n))
    return np.fft.ifftshift(H)  # shift so frequency origin matches FFT shift

def fft_highpass_image(img, D0=280, order=2):
    """Apply Butterworth high-pass filter independently to each channel.
    img: BGR or grayscale uint8 image
    returns filtered image in same dtype scaled to 0-255
    """
    if img is None:
        raise ValueError("img is None")
    is_color = (len(img.shape) == 3 and img.shape[2] == 3)
    channels = [img] if not is_color else cv2.split(img)
    filtered_channels = []
    for ch in channels:
        chf = ch.astype(np.float32)
        rows, cols = chf.shape
        # FFT
        F = np.fft.fft2(chf)
        # shift to center
        Fshift = np.fft.fftshift(F)
        # filter
        H = butterworth_highpass((rows, cols), D0=D0, n=order)
        G = Fshift * H
        # inverse shift and IFFT
        G_ishift = np.fft.ifftshift(G)
        img_back = np.fft.ifft2(G_ishift)
        img_back = np.abs(img_back)
        # normalize to 0-255
        img_back = img_back - img_back.min()
        if img_back.max() > 0:
            img_back = img_back / img_back.max()
        img_back = (img_back * 255).astype(np.uint8)
        filtered_channels.append(img_back)
    if is_color:
        return cv2.merge(filtered_channels)
    return filtered_channels[0]

# ------------------ Feature Extraction (SIFT) ------------------
def create_sift():
    """Try to create SIFT; fallback to ORB if unavailable"""
    try:
        sift = cv2.SIFT_create()
        backend = 'SIFT'
    except Exception:
        try:
            sift = cv2.xfeatures2d.SIFT_create()
            backend = 'SIFT'
        except Exception:
            warnings.warn("SIFT not available in this OpenCV build; falling back to ORB (results will differ)." )
            sift = cv2.ORB_create(nfeatures=2000)
            backend = 'ORB'
    return sift, backend

def compute_keypoints_descriptors(img_gray, sift):
    """Compute keypoints and descriptors"""
    kp, desc = sift.detectAndCompute(img_gray, None)
    return kp, desc

# ------------------ Matching ------------------
def match_descriptors(desc, ratio_thresh=0.2, backend='SIFT'):
    """Match descriptors within image using BFMatcher and ratio test"""
    if desc is None or len(desc) < 2:
        return []
    if backend == 'SIFT':
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    else:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches_knn = bf.knnMatch(desc, desc, k=3)
    good_pairs = []
    for i, mvec in enumerate(matches_knn):
        # filter self-match and select neighbors not equal to i
        filtered = [m for m in mvec if m.trainIdx != i]
        if len(filtered) < 1:
            continue
        if len(filtered) >= 2:
            if filtered[0].distance < ratio_thresh * filtered[1].distance:
                j = filtered[0].trainIdx
                if i < j:
                    good_pairs.append((i, j, filtered[0].distance))
        else:
            j = filtered[0].trainIdx
            if i < j:
                good_pairs.append((i, j, filtered[0].distance))
    return good_pairs

# ------------------ Clustering ------------------
def cluster_matches_dbscan(kp, pairs, eps=15, min_samples=5):
    """Cluster matched pairs using midpoints and DBSCAN"""
    if len(pairs) == 0:
        return [], np.array([])
    midpoints = []
    for (i,j,_) in pairs:
        x1,y1 = kp[i].pt
        x2,y2 = kp[j].pt
        midpoints.append(((x1+x2)/2.0, (y1+y2)/2.0))
    X = np.array(midpoints)
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    labels = db.labels_
    clusters = {}
    for idx, lbl in enumerate(labels):
        if lbl == -1:
            continue
        clusters.setdefault(lbl, []).append(idx)
    return list(clusters.values()), labels

# ------------------ RANSAC Spatial Consistency ------------------
def ransac_verify_cluster(kp, pairs, cluster_indices, reproj_thresh=2.0, max_iters=1000):
    """Using homography RANSAC to verify cluster consistency"""
    if len(cluster_indices) < 4:
        return [], None, None
    src_pts = []
    dst_pts = []
    for idx in cluster_indices:
        i,j,_ = pairs[idx]
        src_pts.append(kp[i].pt)
        dst_pts.append(kp[j].pt)
    src = np.array(src_pts, dtype=np.float32)
    dst = np.array(dst_pts, dtype=np.float32)
    H, mask = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=reproj_thresh, maxIters=max_iters)
    if mask is None:
        return [], H, mask
    inlier_pairs = []
    for k, m in enumerate(mask.ravel()):
        if m == 1:
            inlier_pairs.append(cluster_indices[k])
    return inlier_pairs, H, mask

# ------------------ Localization Mask ------------------
def create_localization_mask(img_shape, kp, pairs, inlier_indices):
    h, w = img_shape[:2]
    mask = np.zeros((h,w), dtype=np.uint8)
    r = max(4, int(min(h,w)/200))
    for idx in inlier_indices:
        i,j,_ = pairs[idx]
        x2,y2 = kp[j].pt
        cv2.circle(mask, (int(round(x2)), int(round(y2))), r, 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r*3, r*3))
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask

# ------------------ High-level pipeline ------------------
def run_fft_sift_pipeline(img_bgr, params=None, debug=False):
    defaults = {
        "D0": 280,
        "order": 2,
        "ratio_thresh": 0.2,
        "dbscan_eps": 15,
        "dbscan_minpts": 5,
        "ransac_reproj_thresh": 2.0,
        "ransac_max_iters": 1000
    }
    if params is None:
        params = defaults
    else:
        for k,v in defaults.items():
            params.setdefault(k, v)

    filtered = fft_highpass_image(img_bgr, D0=params["D0"], order=params["order"]) 
    gray = ensure_gray(filtered)
    sift, backend = create_sift()
    kp, desc = compute_keypoints_descriptors(gray, sift)
    pairs = match_descriptors(desc, ratio_thresh=params["ratio_thresh"], backend=backend)
    clusters, labels = cluster_matches_dbscan(kp, pairs, eps=params["dbscan_eps"], min_samples=params["dbscan_minpts"])
    inliers_by_cluster = []
    homographies = []
    for c in clusters:
        inliers, H, mask = ransac_verify_cluster(kp, pairs, c, reproj_thresh=params["ransac_reproj_thresh"], max_iters=params["ransac_max_iters"])
        if len(inliers) > 0:
            inliers_by_cluster.append(inliers)
            homographies.append(H)
    all_inliers = [idx for cl in inliers_by_cluster for idx in cl]
    mask = create_localization_mask(img_bgr.shape, kp, pairs, all_inliers)
    result = {
        "filtered": filtered,
        "kp": kp,
        "desc": desc,
        "pairs": pairs,
        "clusters": clusters,
        "inliers_by_cluster": inliers_by_cluster,
        "homographies": homographies,
        "mask": mask
    }
    if debug:
        print(f"backend={backend}, keypoints={len(kp) if kp is not None else 0}, pairs={len(pairs)}, clusters={len(clusters)}, inliers_total={len(all_inliers)}")
    return result