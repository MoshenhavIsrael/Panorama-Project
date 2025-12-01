# Image Stitching Panorama Generator

This project implements a custom solution for generating a panoramic image by automatically stitching two overlapping source images. The process utilizes traditional DIP algorithms for feature detection, matching, and perspective transformation.

## ⚙️ How It Works (Algorithms)

The stitching process is executed in three main stages, relying on functions defined in `defFunctions.py`:

### 1. Feature Detection and Matching

* **SIFT (Scale-Invariant Feature Transform)**: Used to detect distinctive keypoints and compute unique descriptors for both input images (`Wall1.jpeg` and `Wall2.jpeg`).
* **FLANN (Fast Library for Approximate Nearest Neighbors)**: Employed to efficiently match the SIFT descriptors between the two images.
* **Lowe's Ratio Test**: Applied to filter out poor matches, ensuring only the most robust and consistent feature pairs are kept (good matches).

### 2. Homography Estimation

* **DLT (Direct Linear Transform)**: Used as the core engine within RANSAC to calculate a candidate 3x3 Homography matrix from a minimum of four matched point pairs.
* **RANSAC (Random Sample Consensus)**: This robust estimation algorithm is used to find the optimal Homography matrix (**H**) that maps coordinates from one image plane to the other. RANSAC iteratively selects random samples, estimates a model (H), and finds the model with the largest number of **inliers** (points that fit the model within a defined threshold).

### 3. Image Warping and Blending

* **Perspective Warping**: The estimated Homography matrix is used to warp the second image onto the perspective plane of the first image.
* **Blending**: The warped images are combined into a final panorama. A Mask-Based 50/50 Averaging is used to blend the overlapping regions, minimizing visible seams.

## Project Structure

* `main.py`: The entry point of the application. It loads the images, calls the necessary functions for matching and RANSAC, and initiates the final stitching process.
* `defFunctions.py`: Contains the implementations for the core computer vision algorithms: `calculate_matches`, `dlt`, `RANSAC`, and `stitch_images`.
* `Wall1.jpeg`, `Wall2.jpeg`: Example input images (must be present in the execution directory).

## Usage

1.  Ensure you have the necessary libraries installed (`opencv-python`, `numpy`, `matplotlib`).
2.  Place your two overlapping images (named `Wall1.jpeg` and `Wall2.jpeg` or update the file names in `main.py`).
3.  Run the main script:

```bash
python main.py
