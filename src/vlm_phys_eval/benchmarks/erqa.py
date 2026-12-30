"""ERQA TFRecord preparation, visual interleaving and choice scoring.

Adapted from embodiedreasoning/ERQA@5bba488252c5b345a43335bfb9239b6bf12bd91c.
"""

from pathlib import Path

from ..choice import listed_choices, score_choices
from ..common import predict_once
from ..data import download, write_jsonl


SOURCE_COMMIT = "5bba488252c5b345a43335bfb9239b6bf12bd91c"
DATA_URL = f"https://raw.githubusercontent.com/embodiedreasoning/ERQA/{SOURCE_COMMIT}/data/erqa.tfrecord"


def interleave(question, images, visual_indices):
    """Reproduce eval_harness.py's character-offset image placement."""
    image_blocks = [{"type": "image", "path": str(path)} for path in images]
    if not visual_indices:
        return image_blocks + [{"type": "text", "text": question}]
    pairs = sorted(zip(image_blocks, visual_indices), key=lambda pair: pair[1])
    content, last_position = [], 0
    for image, index in pairs:
        if index <= len(question):
            text = question[last_position:index]
            if text:
                content.append({"type": "text", "text": text})
            last_position = index
        content.append(image)
    if last_position < len(question):
        content.append({"type": "text", "text": question[last_position:]})
    return content


def prepare(config, destination):
    import tensorflow as tf
    from PIL import Image

    destination = Path(destination).resolve()
    source = (Path(config["tfrecord"]).resolve() if config.get("tfrecord")
              else download(config.get("url", DATA_URL), destination / "raw/erqa.tfrecord"))
    media = destination / "images"
    media.mkdir(parents=True, exist_ok=True)
    samples = []
    for index, serialized in enumerate(tf.data.TFRecordDataset(str(source))):
        features = tf.train.Example.FromString(bytes(serialized.numpy())).features.feature
        question = features["question"].bytes_list.value[0].decode("utf-8")
        answer = features["answer"].bytes_list.value[0].decode("utf-8")
        kinds = [kind.decode("utf-8") for kind in features["question_type"].bytes_list.value]
        indices = list(features["visual_indices"].int64_list.value)
        images = []
        for image_index, encoded in enumerate(features["image/encoded"].bytes_list.value):
            path = media / f"{index:04d}_{image_index:02d}.png"
            Image.fromarray(tf.io.decode_image(encoded).numpy()).save(path)
            images.append(str(path))
        samples.append({
            "id": str(index), "messages": [{"role": "user", "content": interleave(question, images, indices)}],
            "target": answer,
            "metadata": {"question": question, "question_type": kinds[0] if kinds else "Unknown",
                         "question_types": kinds, "visual_indices": indices, "image_count": len(images),
                         "image_mode": "single" if len(images) == 1 else "multi"},
        })
    write_jsonl(destination / "samples.jsonl", samples)
    return {"source": str(source), "source_url": config.get("url", DATA_URL),
            "source_commit": SOURCE_COMMIT, "n": len(samples)}


predict = predict_once


def _choices(sample):
    question = sample["metadata"]["question"]
    return listed_choices(question.split("Choices:")[-1].split("Please answer directly")[0], ordered=True)


def score(samples, predictions, config):
    return score_choices(samples, predictions, _choices, ("question_type", "image_mode"))
