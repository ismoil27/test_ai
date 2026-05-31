# Simple Face ID Project

This project recognizes enrolled faces from your webcam using OpenCV.

It is intentionally simple:

- Add a person from webcam samples.
- Or add a person from one clear photo.
- Or put labeled images in `known_faces/`.
- Open webcam recognition and show the person's name.

## Install

```bash
pip install -r requirements.txt
```

If you get a NumPy/OpenCV import error like `numpy._core.multiarray failed to import`,
reinstall the pinned versions:

```bash
pip uninstall -y opencv-python opencv-contrib-python numpy
pip install -r requirements.txt
```

The project pins `numpy==2.2.6` and `opencv-contrib-python==4.12.0.88` because
newer NumPy/OpenCV combinations can fail to import in some conda Python 3.12
environments.

## Add a Person From Webcam

```bash
python face.py --enroll --name "Furkan"
```

When the webcam opens:

- Press `Space` to save a face sample.
- Save 5-10 samples from slightly different angles.
- Press `Q` when done.

## Add a Person From an Image

```bash
python face.py --add-image person.jpg --name "Furkan"
```

Use a clear front-facing image where only that person's face is visible.

## Add People From a Folder

Create a folder named `known_faces` in this project.

Option 1, label from the file name:

```text
known_faces/
  Ismoiljon.jpg
  Furkan.jpg
```

Option 2, label from the folder name:

```text
known_faces/
  Ismoiljon/
    photo1.jpg
    photo2.jpg
```

Then run:

```bash
python face.py --train-known
```

After that, run webcam recognition:

```bash
python face.py
```

`python face.py` also checks `known_faces/` for new images before opening the webcam.

## Run Recognition

```bash
python face.py
```

The webcam opens and displays either the person's name or `Unknown`.

## Other Commands

```bash
python face.py --list
python face.py --remove --name "Furkan"
```

## Notes

The saved samples and trained model are stored in `face_data/`.

This is not secure enough for real phone-style authentication. It is a simple learning project and can be fooled by photos or videos.
