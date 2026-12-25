<p align="center"><img src="assets/banner.svg" width="100%" alt="Vehicle Detection: Finding cars in dashcam video with HOG features and an SVM"></p>

> *A learning project from 2018, kept for reference and no longer maintained. Newer work is on [the project map](https://sharathsrini.github.io/map/).*

<p align="center"><a href="https://github.com/sharathsrini/Vehicle-Detection/actions/workflows/run.yml"><img src="https://github.com/sharathsrini/Vehicle-Detection/actions/workflows/run.yml/badge.svg" alt="Detect vehicles"></a></p>

Draws a box around every car in a dashcam video, using classical computer vision rather than a neural network. A classifier learns what a car patch looks like from its edge directions and colours, a sliding window scans each frame, and a heat map across frames keeps the real cars and throws away one-off false alarms.

### How it works

```mermaid
flowchart LR
    F["Video frame"] --> W["Sliding windows<br/>several sizes<br/>lower half only"]
    W --> X["Features per window<br/>HOG in YUV · spatial bins 32×32<br/>colour histogram 32 bins"]
    X --> S["Linear SVM<br/>car or not car"]
    S --> H["Heat map<br/>add 1 per hit"]
    H --> T["Threshold +<br/>average over frames"]
    T --> B(["One box per car"])
```

HOG settings: 9 orientations, 8 pixels per cell, 2 cells per block. HOG is computed once per frame and sub-sampled for each window, which is far faster than recomputing it.

### Step by step

<table>
<tr><td width="50%" align="center"><img src="examples/car_not_car.png" width="100%" alt="Training patches: car and not car"><br><sub>Training patches: car and not car</sub></td><td width="50%" align="center"><img src="examples/HOG_example.jpg" width="100%" alt="What HOG features look like"><br><sub>What HOG features look like</sub></td></tr>
<tr><td width="50%" align="center"><img src="output_50_0.png" width="100%" alt="Detections, heat map, threshold, result"><br><sub>Detections, heat map, threshold, result</sub></td><td width="50%" align="center"><img src="examples/output_bboxes.png" width="100%" alt="Final boxes on a test image"><br><sub>Final boxes on a test image</sub></td></tr>
</table>

The full run on the highway video is in [`project_video_output.mp4`](project_video_output.mp4); [`vehicle and lane detection.mp4`](vehicle%20and%20lane%20detection.mp4) combines it with [lane finding](https://github.com/sharathsrini/Advance-Lane-Detection).

### Rerun on every push

GitHub Actions loads the trained classifier in [`svc_pickle.p`](svc_pickle.p) and the pipeline functions from the notebook with [`ci/run.py`](ci/run.py), then runs them on the six test images and every frame of `test_video.mp4`.

<table>
<tr><td width="100%" align="center"><img src="results/test_images.png" width="100%" alt="Detected cars on the six test images, with the heat map inset"><br><sub>Latest run, each image on its own. It shows the classifier's real limits: a false alarm on the empty road in test2, and two cars side by side merged into one box in test5 and test6</sub></td></tr>
</table>

The run fails if a car is found in fewer than 80% of video frames. Latest numbers: [`results/summary.md`](results/summary.md).

### Run it

```bash
git clone https://github.com/sharathsrini/Vehicle-Detection.git
cd Vehicle-Detection
pip install opencv-python scikit-learn scikit-image moviepy matplotlib jupyter
jupyter notebook "Vehicle Detection.ipynb"
```

The trained classifier and scaler are saved in `svc_pickle.p`, so you can skip training. The car and non-car training images come from the GTI and KITTI datasets.

Built during the Udacity Self-Driving Car Engineer Nanodegree.

### Credits

A project of Udacity's Self-Driving Car Engineer Nanodegree. The brief, the test videos and the functions for features and sliding windows from the lessons are Udacity's, under the MIT licence in [`LICENSE`](LICENSE). The training images come from the GTI vehicle database and the KITTI benchmark.

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
