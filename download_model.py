import shutil

from pathlib import Path
from ultralytics import YOLO

from src.config import MODEL_PATH


def download_model():

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if MODEL_PATH.exists():

        print("Model already exists")

        return

    model = YOLO(MODEL_PATH.name)

    downloaded_path = Path(
        model.ckpt_path
    ).resolve()

    if downloaded_path != MODEL_PATH.resolve():

        shutil.move(
            str(downloaded_path),
            str(MODEL_PATH)
        )

    print(f"Model available at: {MODEL_PATH}")


if __name__ == "__main__":

    download_model()