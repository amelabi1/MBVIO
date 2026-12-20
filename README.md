# MBVIO — Mixed-Bearing Visual-Inertial Odometry

This repository contains the C++ implementation of MBVIO, presented in:

**[Reduced Order Observers for Monocular Visual Inertial Odometry](https://arxiv.org/abs/2609.26612)**

MBVIO is a reduced-order observer that combines monocular bearing measurements, their time derivatives, and IMU data to estimate the vehicle's pose, body-frame linear velocity, and gravity vector without explicitly estimating landmark positions. Its performance is evaluated on all eleven sequences of the EuRoC MAV dataset.

![MBVIO visualizer showing MH_02_easy camera features, trajectories, and aligned position error](docs/images/mbvio_mh_02_visualization.png)

## Related Implementation

[MVIO — Monocular Bearing-Based Visual-Inertial Odometry](https://github.com/amelabi1/MVIO), the bearing-based observer presented in the same paper.

## Supplementary Video

[MBVIO — Experimental Results on the EuRoC MAV Dataset](https://youtu.be/he9e9maRI2E)

## Dependencies

On Ubuntu 24.04, install the build dependencies with:

- Git: `sudo apt install git`
- C++17 compiler: `sudo apt install build-essential`
- CMake 3.16 or newer: `sudo apt install cmake`
- Eigen3: `sudo apt install libeigen3-dev`
- OpenCV: `sudo apt install libopencv-dev`
- yaml-cpp: `sudo apt install libyaml-cpp-dev`
- OpenGL and GLU: `sudo apt install libgl-dev libglu1-mesa-dev`
- FreeGLUT: `sudo apt install libglut-dev`

Run `sudo apt update` before installing the packages on a fresh system.

## Clone and build

Clone the repository, enter its directory, and build in Release mode:

```bash
git clone https://github.com/amelabi1/MBVIO.git
cd MBVIO
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Dataset

Download and extract a sequence from the [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/euroc-mav/). The directory should look like this:

```text
V1_01_easy/
└── mav0/
    ├── cam0/
    ├── imu0/
    └── state_groundtruth_estimate0/
```

MBVIO uses the left camera (`cam0`) and the recorded ground-truth IMU biases.

The reported V1_01_easy RMSE of 0.1804 m uses the [corrected ground-truth file provided by OpenVINS](https://github.com/rpng/open_vins/blob/master/ov_data/euroc_mav/V1_01_easy.csv) at `mav0/state_groundtruth_estimate0/data.csv`. This file provides the IMU biases used by MBVIO and the reference positions used to calculate RMSE. Results may differ if you use the original EuRoC file.

## Running MBVIO

From the repository directory, replace `/path/to/V1_01_easy` with your sequence path:

```bash
./build/mbvio_app /path/to/V1_01_easy --settings config/settings.yaml
```

Keep `config/euroc_sequence_starts.yaml` beside `settings.yaml`; MBVIO loads it automatically.
Keep the original EuRoC sequence directory name so that its start offset can be found. A trailing slash is accepted.

## Visualization

```bash
./build/mbvio_app /path/to/V1_01_easy --settings config/settings.yaml \
    --visualizer
```
## Processing Time

To export per-frame processing times, run:

```bash
./build/mbvio_app /path/to/V1_01_easy --settings config/settings.yaml \
    --timing timing.csv
```

The mean times are saved in `timing.csv.summary.json`.

Use a fresh directory with `--export-dir`; MBVIO refuses to overwrite an existing export directory. Run `./build/mbvio_app --help` for the full option list.
## Citation

If you use this implementation in your research, please cite [the paper](https://arxiv.org/abs/2609.26612) (arXiv:2609.26612).

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

## Acknowledgments

This work was supported by the Natural Sciences and Engineering Research Council of Canada (NSERC), under grant RGPIN-2026-06037.

The authors acknowledge the use of OpenAI Codex as an AI-assisted programming tool during the experimental implementation of the proposed observer. All AI-assisted code was reviewed, tested and validated by the authors, who take full responsibility for the content and results of this paper.
