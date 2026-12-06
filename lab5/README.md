# Laboratory Exercise No. 5: Facial Recognition using PCA (Eigenfaces)

**Course:** CSST106 — Computer Vision and Perception  
**Module:** Dimensionality Reduction and Feature Extraction  
**Topic:** Principal Component Analysis (PCA) & SVM Classification  
**Week No.:** 7–8

## Objective
1. Load, flatten, and preprocess high-dimensional facial image data (`LFW` dataset).
2. Apply PCA (`n_components=150`, `svd_solver='randomized'`, `whiten=True`) to extract Eigenfaces.
3. Quantify the trade-off between component count and Cumulative Explained Variance.
4. Train an RBF Support Vector Machine (`SVC`) on the 150-D PCA projections and analyze performance and misclassifications.

## Files
- `lab5_pca_eigenfaces.py` — Complete, commented implementation of Tasks 1–4 and Section 5 post-lab analyses
- `outputs/`
  - `01_eigenfaces_first12.png` — Top 12 Eigenfaces (`eigenface 0` to `eigenface 11`)
  - `02_eigenfaces_first3_vs_last3.png` — Visual comparison of first 3 vs. last 3 Eigenfaces (`147`–`149`)
  - `03_cumulative_explained_variance.png` — Cumulative Explained Variance curve with 90% threshold marker
  - `04_misclassified_faces.png` — Sample misclassified test faces for failure analysis

## Observed Run Summary
- **Dataset (`fetch_lfw_people(min_faces_per_person=70, resize=0.4)`):** `1,288` images, `1,850` features (`50x37` pixels), `7` classes (`1,030` train / `258` test)
- **PCA Fit Time:** `0.346s` (`150` components, `94.56%` total variance retained)
- **90% Variance Threshold:** **`85` components**
- **SVM Fit Time:** `0.324s` (`kernel='rbf'`, `class_weight='balanced'`)
- **Test Accuracy:** **`84.88%`** (`219 / 258` correct, `39` misclassified)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Ariel Sharon | `1.00` | `0.64` | `0.78` | `11` |
| Colin Powell | `0.63` | `0.96` | `0.76` | `47` |
| Donald Rumsfeld | `0.83` | `0.68` | `0.75` | `22` |
| George W Bush | `0.94` | `0.91` | `0.92` | `119` |
| Gerhard Schroeder | `0.89` | `0.89` | `0.89` | `19` |
| Hugo Chavez | `1.00` | `0.46` | `0.63` | `13` |
| Tony Blair | `0.95` | `0.78` | `0.86` | `27` |

## Usage
```bash
pip install numpy matplotlib scikit-learn
python lab5_pca_eigenfaces.py
```

Pass `--no-show` to save output plots without opening matplotlib windows.

---

## Section 5: Post-Lab Analysis Answers

1. **Dimensionality vs. Variance:**  
   Using `pca.explained_variance_ratio_.cumsum()` (plotted in `outputs/03_cumulative_explained_variance.png`), **`85` principal components** are required to retain at least **90%** of the variance in the training dataset (and all `150` components retain `94.56%`, reducing dimensionality from `1,850` raw pixels by over 12×).

2. **Visual Interpretation (First 3 vs. Last 3 Eigenfaces):**  
   - **First 3 Eigenfaces (`0`, `1`, `2`):** Capture broad, low-frequency **global facial structure and illumination modes**—`eigenface 0` reflects overall face brightness/silhouette, `eigenface 1` captures horizontal left-to-right lighting direction, and `eigenface 2` captures vertical shadow/head-to-background contrast.
   - **Last 3 Eigenfaces (`147`, `148`, `149`):** Appear as **high-frequency, noisy, localized patterns** (fine pixel textures, sharp hair/glasses edges, and background variations) that account for very small variance and contribute little to macro-level identity separation.

3. **The Importance of Whitening (`whiten=True`):**  
   Mathematically, standard PCA projects centered data onto eigenvectors $Z = X_{\text{centered}} V$. With `whiten=True`, each component projection is divided by the square root of its eigenvalue (singular value scaling):
   $$Z_{\text{white}} = \frac{X_{\text{centered}} V}{\sqrt{\lambda_i}}$$
   This scales all 150 principal components to **unit variance** (and uncorrelated covariance $I$). Because an **RBF-kernel SVM** computes Euclidean distances $\exp(-\gamma \|x - x'\|^2)$ between feature vectors, unwhitened PCA would allow the top few high-variance components (which heavily encode lighting) to dominate distance calculations while drowning out subtle identity features in later components. Whitening equalizes component scales so the SVM treats discriminative facial features fairly.

4. **Failure Analysis (`outputs/04_misclassified_faces.png`):**  
   Out of `258` test faces, `39` were misclassified (for example, test indices `13`, `17`, `21`, `23`, `26`, `31`, `37`, `48`). Inspecting these failed faces shows three recurring visual causes:
   - **Extreme Illumination / Side Lighting:** Harsh directional lighting (e.g., idx `17`, `31`, `13`) brightens one cheek while shadowing the other, shifting projections strongly along lighting-dominated components (`eigenface 1`) toward look-alike poses in larger classes (`Colin Powell`, `George W Bush`).
   - **Pose, Zoom, and Alignment Shifts:** Cropped close-ups or tilted heads (e.g., idx `23` tightly zoomed, idx `48` chin tilted up, idx `13` turned head) misalign eyes, nose, and mouth relative to the fixed `50x37` pixel grid, breaking pixel-wise linear combinations.
   - **Expressions & Accessories (Glasses):** Open-mouth speech/wide smiles (idx `13`, `21`, `37`, `48`) and specular glare/frames from glasses (idx `21`, `26`, `48`) distort local pixel intensities around eyes and mouth, causing `Donald Rumsfeld` and `Tony Blair` samples to be confused with `George W Bush` or `Colin Powell`.

---

## Follow-up Questions

1. **Why is dimensionality reduction important in computer vision?**  
   Raw images contain thousands to millions of correlated pixels ("curse of dimensionality"). Dimensionality reduction removes redundancy and noise, drastically lowers memory and training/inference time, and helps prevent classifiers from overfitting.

2. **What is the difference between the first principal component and the second principal component?**  
   The **first principal component** is the direction (unit eigenvector) capturing the **largest possible variance** in the centered dataset. The **second principal component** is strictly **orthogonal** (perpendicular, uncorrelated) to the first and captures the **largest remaining variance** left unexplained by the first component.

3. **If PCA reduces an image from 1,000 features to 100 components, what information might be lost?**  
   It discards the **low-variance directions** (the trailing 900 components), which typically correspond to **fine high-frequency details**, sharp localized textures, subtle edge nuances, and random pixel noise.

4. **How can PCA be applied to face recognition?**  
   Centered training faces are decomposed via PCA to obtain a basis of **Eigenfaces**. Each training and test face is projected onto the top $k$ Eigenfaces to form compact weight vectors ("faceprints"), which are then compared using distance metrics or classified with models like an **SVM**.

5. **Why should image features generally be centered before applying PCA?**  
   PCA finds directions of maximum variance around the **origin**. If features are not zero-centered (by subtracting the mean face), the first principal component would point toward the dataset's mean brightness/offset rather than capturing true facial variations around the average face.
