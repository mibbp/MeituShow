# BeautyGAN Project (A Simple Meitu Xiuxiu Alternative)

This project provides a simple image processing tool with features such as facial beautification, lipstick coloring, facial liquefaction (thinning), and eye enlargement. It offers both a set of Python scripts and a MATLAB application interface (`matapp.m`).

## Features
- **Lipstick Coloring**: Colors lips using image segmentation and hue modification (`Lipstick.py`).
- **Makeup Transfer**: Applies makeup styles using an underlying model in `BeautyGAN/MakeUp.py`.
- **Face Thinning (Liquefaction)**: Slims the face based on facial landmarks (`pytest.py`).
- **Big Eyes**: Enlarges eyes by morphing local facial regions (`bigEye.py`).

## Prerequisites

### Python Dependencies
The core image processing scripts run in Python 3. You will need to install the following libraries:
- `numpy`
- `dlib`
- `opencv-python` (`cv2`)
- `tensorflow`
- `imageio`

You can install these dependencies using `pip`:
```bash
pip install numpy dlib opencv-python tensorflow imageio
```

### Additional Required Files
This project uses `dlib` for facial landmark detection. You need to download the shape predictor model and place it in the root directory of this project:
- **File**: `shape_predictor_68_face_landmarks.dat`
- Download it from the [dlib models repository](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2), extract it, and place it alongside the python scripts (e.g., `./shape_predictor_68_face_landmarks.dat`).

### MATLAB
To use the GUI interface, you will need MATLAB installed.

## Usage

### Using the MATLAB App
Open `matapp.m` in MATLAB and run it. The App provides buttons to upload an image and apply various effects like lipstick, facial thinning, big eyes, and makeup via `pyrunfile` which calls the underlying Python scripts.

### Running Python Scripts directly
You can also run the scripts locally from the command line if you provide input images with the expected filenames. (Note that by default, the scripts look for specific filenames like `bytest.jpg` or `pysltest.jpg` in the project root directory, as updated to ensure cross-platform compatibility).

- `python Lipstick.py`
- `python pytest.py`
- `python bigEye.py`
- `python BeautyGAN/MakeUp.py`
