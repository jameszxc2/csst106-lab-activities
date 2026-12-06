"""
CSST106 - Computer Vision and Perception
Laboratory Exercise No. 5: Facial Recognition using PCA (Eigenfaces) and SVM

Implements:
  Task 1: Data Acquisition and Preprocessing (LFW dataset, 80/20 train/test split)
  Task 2: Computing Principal Components (PCA with n_components=150, randomized SVD, whiten=True)
  Task 3: Visualizing the Eigenfaces (first 12 eigenfaces + first 3 vs. last 3 comparison)
  Task 4: Face Recognition in the Reduced Space (RBF SVM classifier + classification report)
  Section 5 Post-Lab Analysis:
    - Q1: Cumulative Explained Variance plot and exact 90% variance component threshold
    - Q2: First 3 vs. Last 3 Eigenfaces visual comparison
    - Q4: Programmatic extraction and plotting of misclassified test faces
"""

import argparse
from pathlib import Path
import time
import matplotlib
import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def plot_gallery(
    images: np.ndarray,
    titles: list[str],
    h: int,
    w: int,
    n_row: int,
    n_col: int,
    output_path: Path,
    suptitle: str | None = None,
    show_plot: bool = True,
) -> None:
    """Plot and save a grid gallery of 2D grayscale portrait/eigenface images."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(2.0 * n_col, 2.5 * n_row))
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    plt.subplots_adjust(bottom=0.04, left=0.02, right=0.98, top=0.88 if suptitle else 0.94, hspace=0.4)

    count = min(len(images), n_row * n_col)
    for i in range(count):
        plt.subplot(n_row, n_col, i + 1)
        plt.imshow(images[i].reshape((h, w)), cmap=plt.cm.gray)
        plt.title(titles[i], size=9)
        plt.xticks(())
        plt.yticks(())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {output_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def plot_cumulative_variance(
    pca: PCA,
    output_path: Path,
    show_plot: bool = True,
) -> int:
    """Plot cumulative explained variance vs. components and return 90% threshold count."""
    import matplotlib.pyplot as plt

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    components_idx = np.arange(1, len(cum_var) + 1)

    # First component index where cumulative variance >= 0.90 (None if < 0.90 within n_components)
    above_90 = np.where(cum_var >= 0.90)[0]
    n_90 = int(above_90[0] + 1) if len(above_90) > 0 else -1

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(components_idx, cum_var * 100.0, color="#1f77b4", linewidth=2.0, label="Cumulative Variance")
    ax.axhline(90.0, color="#d62728", linestyle="--", linewidth=1.5, label="90% Variance Threshold")

    if n_90 > 0:
        ax.axvline(n_90, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"90% reached at {n_90} components")
        ax.scatter([n_90], [cum_var[n_90 - 1] * 100.0], color="#2ca02c", zorder=5)

    ax.set_title("PCA Cumulative Explained Variance vs. Number of Components")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_xlim(1, len(cum_var))
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {output_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return n_90


def run_lab5(output_dir: Path, show_plot: bool = True) -> None:
    """Execute Tasks 1-4 and Section 5 analysis for Lab 5."""
    if not show_plot:
        matplotlib.use("Agg")

    # ------------------------------------------------------------------
    # Task 1: Data Acquisition and Preprocessing
    # ------------------------------------------------------------------
    print("=" * 64)
    print("TASK 1: DATA ACQUISITION AND PREPROCESSING (LFW DATASET)")
    print("=" * 64)
    print("Downloading/loading LFW dataset (min_faces_per_person=70, resize=0.4)...")
    lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4)

    n_samples, h, w = lfw_people.images.shape
    X = lfw_people.data
    y = lfw_people.target
    target_names = lfw_people.target_names
    n_classes = target_names.shape[0]

    print("Total dataset size:")
    print(f"  n_samples  : {n_samples}")
    print(f"  n_features : {X.shape[1]} ({h}x{w} pixels)")
    print(f"  n_classes  : {n_classes}")
    print(f"  classes    : {list(target_names)}")

    # Split into 80% training and 20% testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train/Test : {X_train.shape[0]} train / {X_test.shape[0]} test")

    # ------------------------------------------------------------------
    # Task 2: Computing the Principal Components
    # ------------------------------------------------------------------
    print("\n" + "=" * 64)
    print("TASK 2: COMPUTING PRINCIPAL COMPONENTS (PCA / EIGENFACES)")
    print("=" * 64)
    n_components = 150
    print(f"Extracting the top {n_components} eigenfaces from {X_train.shape[0]} faces...")
    t0 = time.time()

    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        whiten=True,
        random_state=42,
    ).fit(X_train)

    print(f"Done in {time.time() - t0:.3f}s")

    X_train_pca = pca.transform(X_train)
    X_test_pca = pca.transform(X_test)
    print(f"Projected shapes: X_train_pca={X_train_pca.shape}, X_test_pca={X_test_pca.shape}")

    # ------------------------------------------------------------------
    # Task 3: Visualizing the Eigenfaces
    # ------------------------------------------------------------------
    print("\n" + "=" * 64)
    print("TASK 3: VISUALIZING EIGENFACES")
    print("=" * 64)
    eigenfaces = pca.components_.reshape((n_components, h, w))
    eigenface_titles = [f"eigenface {i}" for i in range(eigenfaces.shape[0])]

    # Plot first 12 eigenfaces (3x4 gallery)
    plot_gallery(
        eigenfaces[:12],
        eigenface_titles[:12],
        h,
        w,
        n_row=3,
        n_col=4,
        output_path=output_dir / "01_eigenfaces_first12.png",
        suptitle="Top 12 Eigenfaces (Principal Components 0-11)",
        show_plot=show_plot,
    )

    # Compare first 3 eigenfaces vs. last 3 eigenfaces (for Q2)
    first3_last3 = np.concatenate([eigenfaces[:3], eigenfaces[-3:]], axis=0)
    first3_last3_titles = [f"eigenface {i}" for i in (0, 1, 2, n_components - 3, n_components - 2, n_components - 1)]
    plot_gallery(
        first3_last3,
        first3_last3_titles,
        h,
        w,
        n_row=2,
        n_col=3,
        output_path=output_dir / "02_eigenfaces_first3_vs_last3.png",
        suptitle="Visual Interpretation: First 3 Eigenfaces vs. Last 3 Eigenfaces",
        show_plot=show_plot,
    )

    # ------------------------------------------------------------------
    # Task 4: Face Recognition in the Reduced Space (SVM)
    # ------------------------------------------------------------------
    print("\n" + "=" * 64)
    print("TASK 4: FACE RECOGNITION WITH RBF SVM")
    print("=" * 64)
    print("Fitting the classifier to the training set...")
    t0 = time.time()
    clf = SVC(kernel="rbf", class_weight="balanced", random_state=42)
    clf.fit(X_train_pca, y_train)
    print(f"Done in {time.time() - t0:.3f}s")

    print("Predicting people's names on the test set...")
    y_pred = clf.predict(X_test_pca)

    acc = accuracy_score(y_test, y_pred)
    print(f"Overall Test Accuracy: {acc * 100:.2f}% ({int(np.sum(y_pred == y_test))}/{len(y_test)})\n")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # ------------------------------------------------------------------
    # Section 5 Analysis: Variance Threshold & Failure Analysis
    # ------------------------------------------------------------------
    print("=" * 64)
    print("SECTION 5: POST-LAB ANALYSIS (VARIANCE & MISCLASSIFICATIONS)")
    print("=" * 64)
    total_var_150 = float(np.sum(pca.explained_variance_ratio_) * 100.0)
    n_90 = plot_cumulative_variance(
        pca,
        output_path=output_dir / "03_cumulative_explained_variance.png",
        show_plot=show_plot,
    )
    print(f"Total variance retained by {n_components} components: {total_var_150:.2f}%")
    if n_90 > 0:
        print(f"Components required for >=90% cumulative variance: {n_90}")
    else:
        # Compute full PCA if needed to find exact 90% threshold beyond 150 components
        full_pca = PCA(svd_solver="randomized", random_state=42).fit(X_train)
        cum_full = np.cumsum(full_pca.explained_variance_ratio_)
        n_90_full = int(np.where(cum_full >= 0.90)[0][0] + 1)
        print(f"Components required for >=90% cumulative variance (full PCA): {n_90_full}")

    # Programmatically extract failed predictions for Q4
    mis_idx = np.where(y_pred != y_test)[0]
    print(f"Misclassified test samples: {len(mis_idx)} / {len(y_test)}")
    if len(mis_idx) > 0:
        sample_mis = mis_idx[:8]
        mis_titles = [
            f"Pred: {target_names[y_pred[idx]].split()[-1]}\nTrue: {target_names[y_test[idx]].split()[-1]}"
            for idx in sample_mis
        ]
        for idx in sample_mis:
            print(
                f"  Test idx {idx:3d}: Predicted='{target_names[y_pred[idx]]}' | "
                f"Actual='{target_names[y_test[idx]]}'"
            )
        plot_gallery(
            X_test[sample_mis],
            mis_titles,
            h,
            w,
            n_row=2,
            n_col=4,
            output_path=output_dir / "04_misclassified_faces.png",
            suptitle="Failure Analysis: Sample Misclassified Test Faces",
            show_plot=show_plot,
        )


def main() -> None:
    lab_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="CSST106 Lab 5: PCA Eigenfaces Recognition")
    parser.add_argument("--output-dir", type=Path, default=lab_dir / "outputs")
    parser.add_argument("--no-show", action="store_true", help="Save plots without GUI popups")
    args = parser.parse_args()

    run_lab5(args.output_dir, show_plot=not args.no_show)


if __name__ == "__main__":
    main()

