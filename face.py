#!/usr/bin/env python3
"""
Simple Face ID style recognizer using OpenCV.

Examples:
    python face.py --enroll --name "Alice"
    python face.py --add-image alice.jpg --name "Alice"
    python face.py --train-known
    python face.py
    python face.py --list
    python face.py --remove --name "Alice"
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


DATA_DIR = Path("face_data")
IMAGE_DIR = DATA_DIR / "images"
MODEL_FILE = DATA_DIR / "face_model.yml"
LABELS_FILE = DATA_DIR / "labels.json"
SOURCES_FILE = DATA_DIR / "sources.json"
KNOWN_FACES_DIR = Path("known_faces")

FACE_SIZE = (200, 200)
CONFIDENCE_LIMIT = 75.0
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def ensure_dirs() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def require_lbph():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        sys.exit(
            "OpenCV LBPH recognizer is missing.\n"
            "Install dependencies with:\n"
            "  pip install -r requirements.txt\n"
            "If you already installed opencv-python, remove it first:\n"
            "  pip uninstall opencv-python opencv-contrib-python\n"
            "  pip install -r requirements.txt"
        )
    return cv2.face.LBPHFaceRecognizer_create()


def load_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        sys.exit("Could not load OpenCV face detector.")
    return detector


def load_labels() -> dict[str, str]:
    if not LABELS_FILE.exists():
        return {}
    with LABELS_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_labels(labels: dict[str, str]) -> None:
    ensure_dirs()
    with LABELS_FILE.open("w", encoding="utf-8") as file:
        json.dump(labels, file, indent=2, sort_keys=True)


def load_sources() -> dict[str, str]:
    if not SOURCES_FILE.exists():
        return {}
    with SOURCES_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_sources(sources: dict[str, str]) -> None:
    ensure_dirs()
    with SOURCES_FILE.open("w", encoding="utf-8") as file:
        json.dump(sources, file, indent=2, sort_keys=True)


def detect_faces(detector: cv2.CascadeClassifier, image: np.ndarray) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )
    return sorted(faces, key=lambda box: box[2] * box[3], reverse=True)


def crop_face(detector: cv2.CascadeClassifier, image: np.ndarray) -> np.ndarray | None:
    faces = detect_faces(detector, image)
    if not faces:
        return None

    x, y, w, h = faces[0]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face = gray[y : y + h, x : x + w]
    face = cv2.resize(face, FACE_SIZE)
    return cv2.equalizeHist(face)


def train_model() -> None:
    ensure_dirs()
    labels = load_labels()
    faces: list[np.ndarray] = []
    ids: list[int] = []

    for label_id, name in labels.items():
        person_dir = IMAGE_DIR / label_id
        if not person_dir.exists():
            continue
        for image_file in sorted(person_dir.glob("*.png")):
            image = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            faces.append(image)
            ids.append(int(label_id))

    if not faces:
        if MODEL_FILE.exists():
            MODEL_FILE.unlink()
        return

    recognizer = require_lbph()
    recognizer.train(faces, np.array(ids))
    recognizer.write(str(MODEL_FILE))


def next_label_id(labels: dict[str, str], name: str) -> str:
    for label_id, existing_name in labels.items():
        if existing_name.lower() == name.lower():
            return label_id
    return str(max([int(label_id) for label_id in labels] or [0]) + 1)


def save_face(name: str, face: np.ndarray, source_key: str | None = None) -> Path | None:
    ensure_dirs()
    if source_key:
        sources = load_sources()
        if source_key in sources:
            return None
    else:
        sources = {}

    labels = load_labels()
    label_id = next_label_id(labels, name)
    labels[label_id] = name
    save_labels(labels)

    person_dir = IMAGE_DIR / label_id
    person_dir.mkdir(parents=True, exist_ok=True)
    image_path = person_dir / f"{len(list(person_dir.glob('*.png'))) + 1:04d}.png"
    cv2.imwrite(str(image_path), face)
    if source_key:
        sources[source_key] = str(image_path)
        save_sources(sources)
    train_model()
    return image_path


def add_image(name: str, image_path: str, source_key: str | None = None, strict: bool = True) -> bool:
    detector = load_detector()
    image = cv2.imread(image_path)
    if image is None:
        message = f"Could not read image: {image_path}"
        if strict:
            sys.exit(message)
        print(f"Skipping {image_path}: {message}")
        return False

    face = crop_face(detector, image)
    if face is None:
        message = "No face found. Try a clearer front-facing photo."
        if strict:
            sys.exit(message)
        print(f"Skipping {image_path}: {message}")
        return False

    saved_path = save_face(name, face, source_key=source_key)
    if saved_path is None:
        print(f"Already imported: {image_path}")
        return False

    print(f"Saved face for {name}: {saved_path}")
    return True


def known_face_images() -> list[tuple[str, Path]]:
    if not KNOWN_FACES_DIR.exists():
        return []

    images: list[tuple[str, Path]] = []
    for image_path in sorted(KNOWN_FACES_DIR.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        if image_path.parent == KNOWN_FACES_DIR:
            name = image_path.stem
        else:
            name = image_path.parent.name

        clean_name = name.replace("_", " ").replace("-", " ").strip()
        if clean_name:
            images.append((clean_name, image_path))

    return images


def import_known_faces(silent_if_missing: bool = False) -> int:
    images = known_face_images()
    if not images:
        if not silent_if_missing:
            print(
                "No known face images found.\n"
                "Put images like this:\n"
                "  known_faces/Ismoiljon.jpg\n"
                "or:\n"
                "  known_faces/Ismoiljon/photo1.jpg"
            )
        return 0

    imported = 0
    for name, image_path in images:
        source_key = str(image_path.resolve())
        if add_image(name, str(image_path), source_key=source_key, strict=False):
            imported += 1

    if imported == 0:
        print("No new known face images to import.")
    else:
        print(f"Imported {imported} new known face image(s).")
    return imported


def enroll(name: str) -> None:
    detector = load_detector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Could not open webcam.")

    print("Webcam enrollment")
    print("Press SPACE to save a face. Save 5-10 samples. Press Q when done.")

    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        display = frame.copy()
        faces = detect_faces(detector, frame)
        for x, y, w, h in faces:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(
            display,
            f"{name} | saved: {saved} | SPACE save | Q quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Enroll Face", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            face = crop_face(detector, frame)
            if face is None:
                print("No face detected. Try again.")
                continue
            save_face(name, face)
            saved += 1
            print(f"Saved sample #{saved} for {name}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Saved {saved} new sample(s) for {name}.")


def load_model():
    import_known_faces(silent_if_missing=True)

    if not MODEL_FILE.exists():
        sys.exit(
            "No trained face model found.\n"
            "First run one of these:\n"
            "  python face.py --enroll --name \"Your Name\"\n"
            "  python face.py --add-image person.jpg --name \"Your Name\"\n"
            "  put images in known_faces/ and run python face.py --train-known"
        )
    labels = load_labels()
    recognizer = require_lbph()
    recognizer.read(str(MODEL_FILE))
    return recognizer, labels


def recognize() -> None:
    detector = load_detector()
    recognizer, labels = load_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Could not open webcam.")

    print("Recognition running. Press Q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(detector, frame)

        for x, y, w, h in faces:
            face = gray[y : y + h, x : x + w]
            face = cv2.resize(face, FACE_SIZE)
            face = cv2.equalizeHist(face)

            label_id, confidence = recognizer.predict(face)
            known = confidence <= CONFIDENCE_LIMIT
            name = labels.get(str(label_id), "Unknown") if known else "Unknown"
            color = (0, 255, 0) if known else (0, 0, 255)
            text = f"{name} ({confidence:.0f})" if known else "Unknown"

            cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                display,
                text,
                (x, max(30, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )

        cv2.putText(
            display,
            "Q quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 220, 220),
            2,
        )
        cv2.imshow("Simple Face ID", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def list_people() -> None:
    labels = load_labels()
    if not labels:
        print("No people enrolled.")
        return

    for label_id, name in sorted(labels.items(), key=lambda item: int(item[0])):
        count = len(list((IMAGE_DIR / label_id).glob("*.png")))
        print(f"{name}: {count} sample(s)")


def remove_person(name: str) -> None:
    labels = load_labels()
    matching_id = None
    for label_id, existing_name in labels.items():
        if existing_name.lower() == name.lower():
            matching_id = label_id
            break

    if matching_id is None:
        print(f"{name} is not enrolled.")
        return

    shutil.rmtree(IMAGE_DIR / matching_id, ignore_errors=True)
    del labels[matching_id]
    save_labels(labels)
    train_model()
    print(f"Removed {name}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple webcam face recognition")
    parser.add_argument("--enroll", action="store_true", help="Add face samples from webcam")
    parser.add_argument("--add-image", help="Add one face sample from an image file")
    parser.add_argument("--name", help="Person name for --enroll, --add-image, or --remove")
    parser.add_argument("--train-known", action="store_true", help="Import labeled images from known_faces/")
    parser.add_argument("--list", action="store_true", help="List enrolled people")
    parser.add_argument("--remove", action="store_true", help="Remove one enrolled person")
    args = parser.parse_args()

    if args.list:
        list_people()
    elif args.train_known:
        import_known_faces()
    elif args.remove:
        if not args.name:
            parser.error("--remove requires --name")
        remove_person(args.name)
    elif args.enroll:
        if not args.name:
            parser.error("--enroll requires --name")
        enroll(args.name)
    elif args.add_image:
        if not args.name:
            parser.error("--add-image requires --name")
        add_image(args.name, args.add_image)
    else:
        recognize()


if __name__ == "__main__":
    main()
