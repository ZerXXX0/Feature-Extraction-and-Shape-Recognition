# Classical 2D Geometric Shape Recognition — Detailed Algorithm & Feature Guide

This guide explains **step-by-step** how the shape recognition system in [shape_recognition.py](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py) and the interactive Streamlit drawing canvas in [app.py](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/app.py) detect, measure, and classify 2D shapes **purely using classical computer vision and geometry** (zero Machine Learning or Deep Learning).

It recognizes 5 basic 2D shape classes consistently:
- **`lingkaran`** (Circle)
- **`segitiga`** (Triangle — equilateral, isosceles, or scalene)
- **`kotak`** (Quadrilateral — square or rectangle, at any rotation)
- **`bintang`** (5-pointed Star)
- **`segilima`** (Pentagon)

---

## 1. End-to-End Pipeline Overview

Every image—whether loaded from `.png`, `.jpg`, `.bmp`, or drawn live in the Streamlit canvas—passes through four deterministic stages:

![End-to-End Classical Shape Recognition Pipeline](docs/figures/fig1_pipeline_overview.png)

```mermaid
flowchart LR
    A["Input Image<br/>(File or Canvas RGBA)"] --> B["1. Grayscale & Binary Threshold<br/>(T = 127 -> 0 or 255)"]
    B --> C{"Hand-Drawn<br/>Outline Mode?"}
    C -- Yes --> D["MORPH_CLOSE (11x11)<br/>+ Fill Contours<br/>+ GaussianBlur(5x5)"]
    C -- No --> E["2. External Contour Extraction<br/>cv2.findContours(RETR_EXTERNAL)"]
    D --> E
    E --> F["Filter Noise<br/>(Area >= min_area)"]
    F --> G["3. Geometric Descriptors<br/>V, Circularity, Solidity,<br/>Aspect Ratio, Extent, Defects"]
    G --> H["4. Decision Rules<br/>classify_contour()"]
    H --> I["Counts + Labeled Overlay"]
```

### Why Classical Geometry Instead of ML?
1. **Deterministic & Explainable**: Every prediction traces directly to exact mathematical properties (vertex count, hull ratio, perimeter efficiency).
2. **Scale & Rotation Invariant**: Using normalized ratios (`circularity`, `solidity`, `extent`, rotated `minAreaRect` aspect ratio) and perimeter-proportional polygon approximation ($\varepsilon = k \cdot P$), a small rotated rectangle produces almost identical descriptors to a large axis-aligned one.
3. **Zero Training Data Required**: No weights, dataset bias, or GPU needed.

---

## 2. Stage 1 — Preprocessing & Contour Extraction

### A. Handling Crisp Files & JPEG Compression (`load_binary_image` / `detect_shapes_from_array`)
In [shape_recognition.py](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L61-L72), input images are converted to grayscale and binarized with `cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)`:
- Even though inputs are logically black (`0`) and white (`255`), `.jpg` files use lossy DCT compression, creating faint gray ringing artifacts (`1–15` or `240–254`) near sharp edges. Thresholding at `127` cleanly snaps pixels back to strict `{0, 255}`.
- Next, `cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` extracts **only outer object boundaries** (`RETR_EXTERNAL`), ignoring interior holes and compressing collinear boundary pixels (`CHAIN_APPROX_SIMPLE`).
- Any contour with `cv2.contourArea(cnt) < min_area` (default `50.0` px for image files, `120` px for mouse canvas clicks) is discarded as speck noise.

### B. Handling Hand-Drawn Canvas Strokes (`preprocess_hand_drawn`)
When a user draws with a mouse in Streamlit's `freedraw` mode, they typically draw an **unfilled outline** rather than a solid white blob, and the stroke ends often leave a small gap of a few pixels. Without preprocessing, `findContours` would trace a thin hollow ribbon instead of the enclosed shape!

In [`preprocess_hand_drawn`](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L249-L265), three operations convert a raw freehand stroke into a clean solid shape:
1. **Morphological Closing (`cv2.MORPH_CLOSE`)** with an `11x11` elliptical structuring element: dilates then erodes the white stroke, bridging small gaps where the user's pen didn't quite meet the starting point.
2. **Solid Contour Filling (`cv2.drawContours(..., thickness=-1)`)**: fills the interior of every closed external contour so both outlines and solid shapes become uniform white blobs.
3. **Mild Smoothing (`GaussianBlur(5,5)` + re-threshold `127`)**: softens high-frequency mouse tremor along the edge before polygon approximation (`eps_factor = 0.032`).

---

## 3. Stage 2 — Geometric Feature Extraction (How Descriptors Work)

For each valid contour, [`compute_shape_features`](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L113-L183) computes six core geometric descriptors:

![Geometric Descriptors Visual Breakdown](docs/figures/fig2_geometric_descriptors.png)

### 1. Area ($A$) & Perimeter ($P$)
- **Area**: `cv2.contourArea(cnt)` uses Green's theorem along the boundary vertices to compute enclosed pixel area $A$.
- **Perimeter**: `cv2.arcLength(cnt, closed=True)` sums Euclidean step lengths around the closed boundary (diagonal steps count as $\sqrt{2}$, orthogonal steps as $1$).

### 2. Approximated Polygon Vertices ($V$) via Douglas-Peucker (`approxPolyDP`)
Raw contours contain hundreds of pixel-level points. `cv2.approxPolyDP(cnt, epsilon, True)` simplifies the curve into a minimal polygon whose maximum perpendicular deviation from the original contour is at most $\varepsilon$:

$$\varepsilon = \text{eps\_factor} \times P$$

Using a fraction of the perimeter $P$ makes vertex counting **scale-invariant**:
- Straight polygon edges have zero deviation, so only true corners survive:
  - **Triangle** $\rightarrow V = 3$
  - **Square / Rectangle** $\rightarrow V = 4$
  - **Pentagon** $\rightarrow V = 5$
  - **5-Pointed Star** $\rightarrow V = 10$ (5 outer tips + 5 inner valleys)
- **Why does a Circle reliably yield $V = 8$ at $\varepsilon = 0.02 P$?**
  For a circle of radius $R$ ($P = 2\pi R$), Douglas-Peucker recursively splits arcs at their point of maximum sagitta $d = R(1 - \cos(\Delta\theta/2))$:
  1. Initial split $\rightarrow 2$ semicircles ($\Delta\theta = 180^\circ$, sagitta $= R$)
  2. Next split $\rightarrow 4$ quadrants ($\Delta\theta = 90^\circ$, sagitta $= R(1 - \cos 45^\circ) \approx 0.293 R \approx 0.0466 P > 0.02 P$)
  3. Next split $\rightarrow 8$ octants ($\Delta\theta = 45^\circ$, sagitta $= R(1 - \cos 22.5^\circ) \approx 0.076 R \approx 0.0121 P < 0.02 P$)

  Because $0.0121 < 0.020 < 0.0466$, recursion stops at **8 vertices** (an octagon) across a wide range of $\varepsilon$! Meanwhile, a pentagon's corner sagitta is $0.118 P$, so all 5 vertices remain intact until $\varepsilon > 0.118 P$.

![Effect of Douglas-Peucker Epsilon on Vertex Count](docs/figures/fig3_douglas_peucker_circle_proof.png)

### 3. Circularity ($C$)
Measures how efficiently a shape's perimeter encloses area compared to a perfect circle:

$$C = \frac{4\pi A}{P^2}$$

- **Theoretical maximum**: $C = 1.00$ for an ideal continuous circle (typically **$0.87\text{–}0.91$** on discrete pixel grids due to staircase perimeter discretization).
- **Typical observed values**:
  - `lingkaran`: `0.88 – 0.90`
  - `kotak` (square): `0.79` ($\pi/4 \approx 0.785$ theoretically; elongated rectangles drop lower, e.g., `0.59 – 0.72`)
  - `segilima`: `0.78`
  - `segitiga`: `0.48 – 0.56`
  - `bintang`: `0.17 – 0.33` (long perimeter around 5 arms enclosing relatively small area)

### 4. Convex Hull, Solidity ($S$), & Convexity Defects
- **Convex Hull** (`cv2.convexHull(cnt)`): the tightest convex rubber band stretched around the object.
- **Solidity**:

$$S = \frac{A}{A_{\text{convex hull}}}$$

  - All convex shapes (`segitiga`, `kotak`, `segilima`, `lingkaran`) completely fill their convex hull, so **$S \approx 0.97\text{–}1.00$**.
  - A **5-pointed star** (`bintang`) has deep concave valleys between its arms (shown in red in Panel C of Figure 2), leaving huge empty pockets inside its convex hull so **$S \approx 0.38\text{–}0.56$**.
- **Convexity Defects** (`count_significant_defects` in [shape_recognition.py](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L75-L110)): measures the perpendicular depth of each inward valley from the hull edge. Any valley with $\text{depth} / \text{bbox\_diagonal} \ge 0.08$ counts as a significant defect. A 5-pointed star consistently produces **5 significant defects**.

### 5. Rotated `minAreaRect`: Aspect Ratio ($AR$) & Extent ($E$)
An ordinary axis-aligned bounding box (`cv2.boundingRect`) changes width and height whenever an object rotates—for example, a $100 \times 100$ square rotated by $45^\circ$ has an axis-aligned box of $141 \times 141$ where the shape only fills $50\%$ of the box!

Instead, we fit the **minimum-area rotated rectangle** (`cv2.minAreaRect(cnt)`), yielding true rotated dimensions $(w_r, h_r)$:
- **Aspect Ratio**: $AR = \frac{\max(w_r, h_r)}{\min(w_r, h_r)} \ge 1.0$ (circles & squares $\approx 1.00$, elongated rectangles $> 1.4$).
- **Extent (Rectangularity)**: $E = \frac{A}{w_r \cdot h_r}$
  - `kotak`: $\approx 0.98\text{–}1.00$
  - `lingkaran`: $\approx \pi / 4 \approx 0.785$
  - `segilima`: $\approx 0.69$
  - `segitiga`: $\approx 0.50$ (a triangle always fills half of its minimal bounding parallelogram/rectangle!)
  - `bintang`: $\approx 0.26\text{–}0.38$

### 6. Image Moments & Centroid
The label anchor point $(c_x, c_y)$ is computed from raw contour moments (`cv2.moments(cnt)`):

$$c_x = \frac{M_{10}}{M_{00}}, \quad c_y = \frac{M_{01}}{M_{00}}$$

---

## 4. Stage 3 — How Each Shape Is Recognized (Decision Logic)

Classification in [`classify_contour`](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L186-L246) follows a **hierarchical rule tree** ordered from strongest geometric invariant (concavity) to polygon vertex counts and circularity fallbacks:

```mermaid
flowchart TD
    Start["Contour Features"] --> Q1{"Solidity < 0.78 AND<br/>(defects >= 3 OR V_fine >= 8)?"}
    Q1 -- Yes --> Star["bintang"]
    Q1 -- No --> Q2{"V == 3?"}
    Q2 -- Yes --> Tri["segitiga"]
    Q2 -- No --> Q3{"V == 4?"}
    Q3 -- Yes --> Q3b{"Extent < 0.62 & Circ < 0.70<br/>& V_coarse == 3?"}
    Q3b -- Yes --> Tri
    Q3b -- No --> Rect["kotak"]
    Q3 -- No --> Q4{"V == 5?"}
    Q4 -- Yes --> Q4b{"V_mid(0.028*P)<br/>reduces to 4 or 3?"}
    Q4b -- "4 & Ext>=0.78" --> Rect
    Q4b -- "3" --> Tri
    Q4b -- No --> Pent["segilima"]
    Q4 -- No --> Q5{"V >= 6:<br/>Circ >= 0.78 & AR <= 1.28<br/>& Solidity >= 0.88?"}
    Q5 -- Yes --> Circ["lingkaran"]
    Q5 -- No --> Q6["Coarse re-approx (0.035*P)<br/>to recover noisy 3 / 4 / 5-gons"]
```

### Real Feature-Space Separation (46 Dataset Objects)
When we extract features from all 46 objects across the 5 standard test images (`test1`–`test5`), every class forms a clean, non-overlapping cluster:

![Feature Space Clusters of 46 Dataset Objects](docs/figures/fig4_feature_space_clusters.png)

Notice why **both** feature pairs work together so well:
- In **Feature Space 1 (`Solidity vs. Circularity`)**: `bintang` is completely isolated in the bottom-left (`Solidity ~ 0.38–0.56`, `Circularity ~ 0.17–0.32`), far away from the `Solidity = 0.78` cutoff. All convex shapes sit on the right (`Solidity >= 0.97`), where `lingkaran` (`Circularity ~ 0.88–0.90`) separates cleanly above `0.78`.
- In **Feature Space 2 (`Vertices vs. Extent`)**: `segitiga` (`V=3, Extent=0.50`), `kotak` (`V=4, Extent=0.98–1.00`), `segilima` (`V=5, Extent=0.69`), and `lingkaran` (`V=8, Extent=0.785`) are separated by wide margins on both axes!

### Why Multi-Epsilon Verification Exists
Real hand-drawn strokes or compressed JPEG edges sometimes create one extra tiny corner vertex (e.g., an imperfectly closed triangle corner yields `V = 4` instead of `3`, as seen in the top-right panel of Figure 5!). The classifier handles this with two targeted sanity checks:
1. If `V == 4` yet `Extent < 0.62` and `Circularity < 0.70`, it tests a coarser approximation (`0.04 * P`); if that drops to `3`, it recovers **`segitiga`**.
2. If `V >= 6` yet `Circularity < 0.78` (for example, a jagged-edged rectangle or pentagon), it tests `0.035 * P` to recover `3` (`segitiga`), `4` with `Extent >= 0.72` (`kotak`), or `5` (`segilima`) before falling back to `tidak_dikenali`.

---

## 5. Hand-Drawn Recovery & Known Failure Modes

![Hand-Drawn Stroke Preprocessing and Failure Modes](docs/figures/fig5_edge_cases_and_hand_drawn.png)

### Top Row — Why Hand-Drawn Canvas Input Works
Even when a freehand triangle has a visible gap near the top corner (left) and a slight stroke overshoot when drawn with a mouse, `MORPH_CLOSE` (`11x11` ellipse) seals the gap (center) and contour filling + Gaussian smoothing produce a solid shape classified accurately as **`#1 segitiga`** (right).

### Bottom Row — Known Failure Cases & Limitations
1. **Blunt / Rounded Corners (`kotak` misclassified as `lingkaran`)**:
   - In the bottom-left panel, a $130 \times 130$ square with rounded corners ($r = 24\text{ px}$) causes `approxPolyDP` at $\varepsilon = 0.02 P$ to place **two vertices per curved corner** ($V = 8$) and increases `Circularity` from `0.79` to **`0.87`**, crossing the `lingkaran` threshold (`>= 0.78`).
   - **Diagnostic clue**: Its `Extent` stays **`0.97`**, whereas a true circle's `Extent` is $\pi/4 \approx \mathbf{0.785}$. Adding an upper bound such as `Extent < 0.88` for `lingkaran` would distinguish rounded rectangles from circles.
2. **Tiny Objects Below Noise Threshold (`min_area` trade-off)**:
   - In the bottom-middle panel, a tiny triangle ($r = 5\text{ px}$) has an enclosed area of ~`32 px` $< \text{min\_area} = 50\text{ px}$, so it is filtered out alongside JPEG compression specks (missed detection).
3. **Pixel Staircase Quantization on Small Radii**:
   - In the bottom-right panel, a tiny circle ($r = 5\text{ px}$) turns into a blocky pixel cross whose discrete perimeter over-estimates true circumference, dropping `Circularity` from `0.89` down to **`0.76`** (right near the `0.75` fallback cutoff). Below $r \le 4\text{ px}$, polygons and small stars lose corner angles and concave valleys altogether.

---

## 6. Code Reference Map

| Component | Responsibility | Location |
|---|---|---|
| Image loading & thresholding | Reads file, converts BGR $\rightarrow$ Gray $\rightarrow$ Binary (`0`/`255`) | [`load_binary_image`](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L61-L72) |
| Freehand canvas preprocessing | `MORPH_CLOSE` + contour fill + Gaussian smoothing | [`preprocess_hand_drawn`](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L249-L265) |
| Convexity defect counter | Counts inward valleys with `depth / diag >= 0.08` | [`count_significant_defects`](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L75-L110) |
| Feature extraction | Computes `area`, `perimeter`, `vertices`, `AR`, `circularity`, `solidity`, `extent`, `centroid` | [`compute_shape_features`](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L113-L183) |
| Rule-based classifier | Maps geometric descriptors to the 5 shape classes | [`classify_contour`](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L186-L246) |
| Array & file pipelines | Runs end-to-end detection + draws labeled overlay | [`detect_shapes_from_array`](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/shape_recognition.py#L268-L310) |
| Interactive drawing UI | Streamlit canvas + live shape predictions & descriptor table | [app.py](file:///home/zerxx/Documents/Code/Digital%20Image%20Processing/Tubes2/app.py) |
