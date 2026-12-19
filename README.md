# CSE381 Computer Vision: Capstone Portfolio (10 Projects)

**Author:** Rodayna Aly · CSE Department, MSA University · Fall 2026
**Course:** CSE381/CSE5635 Advanced AI (Computer Vision) · Instructor: Prof. Ghada Abdelhady · TA: Eng. Youmna Ahmed

Ten computer-vision projects from the course's Capstone & Portfolio Project Catalog. They range from classical geometry and image processing (Tier 1) through camera calibration, background modelling and HDR imaging (Tier 2) to transfer-learned CNNs (Tier 3).

## The idea behind the portfolio

Every project is **measured, not just shown**. Most of them come with a **synthetic data generator that knows the exact ground truth**: a fake phone photo of a document, a virtual camera panning across Giza, a simulated car park over a full day, a virtual class filling in bubble sheets. Because the correct answer is known, each pipeline reports real numbers (accuracy, pixel error, recall, km/h error) instead of "it looks right". The Tier 3 projects use public datasets and fall back to synthetic data automatically, so every script runs from start to finish without manual downloads.

## Projects

| # | Project | Tier | What it does | Highlights |
|---|---|---|---|---|
| 01 | **DocuFlat**: Document & ID Scanner | 1 | Flattens an angled phone photo of a page into a clean scan | Canny + contour corner detection, a Hough-line fallback for hidden corners, edge-support arbitration between the two (93 % success on a 60-photo benchmark), shading removal, batch PDF export |
| 02 | **GizaPano**: N-Image Panorama Stitcher | 1 | Stitches several photos in unknown order into one panorama | SIFT + RANSAC, automatic ordering from the match graph, gain compensation, multi-band blending, automatic switch to cylindrical projection (focal length estimated from the homographies) for wide sweeps |
| 03 | **CoinSense**: Egyptian Coin Counter | 1 | Counts Egyptian coins by denomination and adds up the total in EGP | A known rectangle (bank card, or a voucher calibrated from a coin) as a metric reference via homography, Hough circles in two channels, sub-pixel radius refinement, size + relative colour fusion. Verified on real photos: within 0.5 mm of 25 mm |
| 04 | **OptiGrade**: Bubble-Sheet Exam Grader | 1 | Grades photographed multiple-choice sheets and analyses the exam | Printable template, simulated students (IRT model), flags ambiguous sheets instead of guessing, item analysis that catches a mis-keyed question |
| 05 | **ParkSense**: Smart Parking Occupancy | 2 | Reports which bays are occupied, from one fixed camera, over a full day | Bird's-eye calibration, edge density vs MOG2 vs a selectively updated empty-bay reference, debouncing, occupancy chart + annotated video |
| 06 | **SunSafe-HDR**: HDR for Harsh Desert Light | 2 | Merges an exposure bracket so both blinding sun and deep shadow keep detail | MTB alignment, Debevec response-curve recovery, our own weighted merge, ghost removal, Reinhard and Durand tone mapping, errors measured against true radiance |
| 07 | **PixelForge**: Build-Your-Own Camera ISP | 2 | Shows every stage of a camera's image pipeline, interactively | RAW simulation ("un-processing"), Malvar demosaicking, auto white balance comparison, a colour matrix fitted from a colour chart, ipywidgets + Gradio app |
| 08 | **LeafDoc**: Crop Leaf-Disease Classifier | 3 | Diagnoses tomato leaf diseases from photos | Hand-crafted features + kNN vs transfer-learned ResNet-18, occlusion maps + Grad-CAM, a lab-to-field background stress test and fix, Gradio / Hugging Face demo |
| 09 | **JunctionEye**: Vehicle Counter & Classifier | 3 | Counts and classifies vehicles crossing a line, and estimates their speed | MOG2 + morphology, IoU tracker, class-balanced ResNet-18, classification averaged over each vehicle's track, speed calibrated from painted lane dashes |
| 10 | **MedScreen**: Medical Imaging Screening | 3 | Classifies chest X-rays as normal vs pneumonia, reported like a screening study | Imbalance-aware metrics, a screening threshold set for ≥95 % sensitivity, bootstrap confidence intervals, calibration, results by severity grade (RetinaMNIST), auto-generated model card |

## Repository structure

```
notebooks/   # ⭐ start here: one Jupyter notebook per project, saved WITH outputs, so GitHub shows every figure
scripts/     # the same code as plain .py files (cell format, `# %%`), for VS Code / PyCharm / `python`
data/        # real input photos used by the notebooks' "Real data" sections
├── 01_pages/      my handwritten study notes (4 pages)
├── 02_panorama/   MSA campus photo + 6 harbour photos
├── 03_coins/      3 photos of a 1-pound coin (voucher QR code and serial blurred)
└── 06_hdr/        8-exposure Memorial Church bracket + exposure_times.txt
examples/    # key result images, shown below
requirements.txt
LICENSE
```

| notebook | status |
|---|---|
| 01–07 | ✅ executed: all outputs and figures visible on GitHub (synthetic benchmarks + real data) |
| 08–10 | ⚠️ executed in **pipeline-test mode** only (synthetic stand-in data, untrained network, CPU), which proves every cell runs; **accuracy numbers are not meaningful yet**. Re-run in Colab with a GPU for real results (they download PlantVillage, CIFAR-10/100 and MedMNIST automatically) |

## Getting started

**Just browsing?** Open any notebook in [`notebooks/`](notebooks/). GitHub renders it with all its outputs.

**Run it yourself:**
```bash
git clone <this-repo-url>
cd <this-repo>
pip install -r requirements.txt
jupyter notebook notebooks/          # or: python scripts/02_GizaPano_Multi_Image_Panorama_Stitcher.py
```

- **Projects 01–07** run on any CPU in about a minute each. No downloads needed.
- **Projects 08–10** use PyTorch. A GPU is recommended, but they adapt to CPU automatically. On first run they download their datasets and ImageNet weights for ResNet-18; if a download fails, they switch to built-in synthetic data and say so. In Colab: *File ▸ Upload notebook* (or *Open notebook ▸ GitHub*) → *Runtime ▸ Run all*.
- **Using your own data:** near the end of each project there's a switch (`USE_MY_PHOTOS`, `USE_MY_VIDEO`, `USE_MY_BRACKET`, …). Set it to `True` and put your files or a folder in `MY_PATHS`, e.g. `MY_PATHS = ["my_photos/"]`. In Google Colab you can leave `MY_PATHS` empty to get an upload box instead.

## Results on real photos

### 01 DocuFlat: my own handwritten study notes
Four pages of my handwritten Computer Security notes went through a simulated phone capture: tilted, on wood, fabric or a pale desk, with a soft shadow, and one with a thumb covering a corner. DocuFlat then recovered each page. Because the true corner positions are known, the error can be measured exactly.

| page | capture conditions | corners found by | corner error (% of image diagonal) | SSIM vs original scan |
|---|---|---|---|---|
| 1 | wood table | contour | 0.22 % | 0.71 |
| 6 | fabric | contour | 0.18 % | 0.74 |
| 13 | pale desk (low contrast) | contour | 0.20 % | 0.60 |
| 19 | wood + thumb over a corner | Hough (overrode contour) | 0.21 % | 0.54 |

Page 19 first exposed a real weakness: the contour detector wrapped its outline around the thumb. The fix (keep whichever outline has more edge pixels along its sides) also raised the synthetic benchmark from 83 % to 93 %.

*Each strip: simulated photo → detected outline → flattened page → clean black-and-white scan.*
![page 19](examples/01_scanner/page4_photo_detect_flat_scan.jpg)
![page 6](examples/01_scanner/page2_photo_detect_flat_scan.jpg)

### 02 GizaPano: the MSA campus, plus a 6-photo harbour panorama
**MSA campus.** A virtual camera pans across a real photo of the MSA campus and takes 5 overlapping shots (±24° yaw with hand-held pitch and roll wobble, a different auto-exposure per shot, vignetting and noise). The shots are shuffled and stitched back. Because the true camera rotation is known, the result is scored exactly: **the left-to-right order was recovered correctly, and every estimated homography is within 0.18 px of the ground truth**.

![five virtual shots, shuffled](examples/02_panorama/msa_campus/input_5_virtual_shots_shuffled.jpg)
![MSA campus panorama](examples/02_panorama/msa_campus/result_panorama.jpg)

**Harbour (real separate photos).** The photos were shuffled before stitching, and the pipeline recovered their order on its own. The sweep is too wide for a flat projection, so it switched automatically to a cylindrical one, with the focal length estimated from the homographies (the same estimator recovers 902 px on the synthetic camera whose true focal length is 900 px).

![input photos](examples/02_panorama/input_photos.jpg)
![panorama](examples/02_panorama/result_panorama_cropped.jpg)

### 03 CoinSense: a real Egyptian 1-pound coin
Three of my own overhead photos of a 1-pound coin next to a paper voucher. The voucher's real size was unknown, so I **calibrated it from the coin**: assuming the 1-pound coin's 25 mm diameter, each photo gives the voucher's size (≈ 106.9 × 53.7 mm, consistent to about ±1 mm across photos). Then a **leave-one-out test**: the voucher size estimated from two photos is used as the ruler to measure the coin in the third.

| photo | measured diameter (true 25.00 mm) | colour signature | by size | size + colour |
|---|---|---|---|---|
| 1 | 24.49 mm | brass centre / nickel ring | 1 EGP | **1 EGP** ✓ |
| 2 | 25.17 mm | brass centre / nickel ring | 1 EGP | **1 EGP** ✓ |
| 3 | 25.01 mm | brass centre / nickel ring | 1 EGP | **1 EGP** ✓ |

Real photos caught **two bugs** the synthetic data couldn't:
1. I had the bimetallic coin's metals backwards (silver centre / gold ring). The real coin has a **brass centre and a nickel ring**.
2. A fixed "saturation > 70 means gold" rule failed: under indoor light, nickel reflects warm tones (saturation ≈ 100 vs ≈ 190 for brass). The colour classifier now **compares the centre against the ring**, which works on both real and synthetic coins.

![coin result](examples/03_coins/photo2_result.jpg)
*Left: detected reference + coin. Right: the metric top-down view. The voucher's QR code and serial number are blurred.*

### 06 SunSafe-HDR: the Memorial Church exposure series
8 exposures (1/512 s to 32 s), Debevec response-curve recovery, our hat-weighted merge, and our Durand bilateral tone mapper. The merged radiance spans about 14 stops (0.1–99.9 percentile), keeping detail in the dome window and in the dark arches at the same time.
Lesson learned: this set was shot on a tripod of a static scene, and alignment plus ghost removal only *added* artifacts here. So the script exposes them as switches (`ALIGN`, `DEGHOST`).

![exposure bracket](examples/06_hdr/input_bracket.jpg)
![single exposure vs ours vs Mertens](examples/06_hdr/comparison_single_vs_ours_vs_mertens.jpg)
*Left: a single exposure. Middle: our HDR + Durand local tone mapping. Right: Mertens exposure fusion.*

**Image credits:** both sets come from OpenCV's [`opencv_extra`](https://github.com/opencv/opencv_extra) test-data repository (`testdata/stitching/boat*.jpg`, `testdata/cv/hdr/exposures/`). The Memorial Church series is by Paul Debevec. Used for non-commercial educational demonstration.

## Results on synthetic data with exact ground truth

### 04 OptiGrade: 60 simulated students, one planted answer-key mistake
Simulated students answer using an item-response-theory ability model, with sloppy fills, double marks and half-erased answers, photographed at an angle. **100 % of 2 400 answers read correctly, 0 silent errors, all 60 student IDs decoded**, and the item analysis flags the deliberately mis-keyed question (negative discrimination, D = −0.44). A printable answer sheet is included: [`printable_answer_sheet.pdf`](examples/04_exam_grader/printable_answer_sheet.pdf).

![graded sheets](examples/04_exam_grader/graded_sheets.png)
![item analysis](examples/04_exam_grader/item_analysis_miskeyed_question.png)

### 05 ParkSense: a full simulated day in a 20-bay car park
A moving sun with rotating car shadows, drifting clouds, dusk and night noise, pedestrians and passing cars. Thresholds are tuned on 06:00–10:00 and tested on 10:00–22:00:

| detector | accuracy | flicker (flips per real change) |
|---|---|---|
| MOG2 background subtraction | 33 % | 3.4 |
| edge density | 89 % | 4.1 |
| selectively-updated empty-bay reference | 96 % | 0.87 |
| **fused + debounced (k = 2)** | **96 %** | **0.94** |

![parking day](examples/05_parking/parksense_day.gif)
![why MOG2 fails](examples/05_parking/why_mog2_fails.png)
*MOG2 detects change, not presence: a parked car fades back into the "background" while it's still there.*
![occupancy rate](examples/05_parking/occupancy_rate.png)

### 07 PixelForge: rebuilding a camera pipeline from simulated RAW
Real photos are "un-processed" into 12-bit Bayer RAW, then rebuilt stage by stage. A colour matrix fitted by least squares from a colour chart reaches **mean ΔE = 0.08** (vs 16.0 without it).

![ISP stages](examples/07_isp/isp_stages.png)
![demosaicking](examples/07_isp/demosaicking.png)

## Course topics covered

Edge detection · contours · Hough lines and circles · homographies & perspective warping · feature matching (SIFT, RANSAC) · image blending · camera calibration and metric rectification · background subtraction (MOG2) · morphology · HDR imaging & tone mapping · camera ISP (demosaicking, white balance, colour correction) · texture features (LBP, GLCM) · kNN / SVM · transfer learning (ResNet-18) · Grad-CAM & occlusion maps · evaluation under class imbalance.

## Disclaimer

Project 10 (MedScreen) is an educational exercise on public benchmark data. It is **not a medical device** and must not be used for diagnosis. The coin diameters in Project 03 are approximate and should be calibrated with real coins (the script includes a calibration helper).

## License

The code is released under the [MIT License](LICENSE). Third-party example images keep their original terms (see the image credits above).
