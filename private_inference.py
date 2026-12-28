"""Model bytes stay on the server. Only approved, byte-identical exports can run."""

from pathlib import Path
import os, io, hashlib, json, tempfile, threading, re
import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort
import requests

ROOT = Path(__file__).resolve().parent
SIZES = {"grade.onnx": 23179118, "detail.onnx": 275627}
CHECKS = json.loads((ROOT / "private-checksums.json").read_text())
CACHE = Path.home() / ".retinaai32"
NAMES = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]
LOCK = threading.BoundedSemaphore(1)
ort.disable_telemetry_events()


class Unavailable(Exception):
    pass


def verify(name, raw):
    if (
        len(raw) != SIZES[name]
        or hashlib.sha256(raw).hexdigest() != CHECKS["browser-models/" + name]
    ):
        raise Unavailable("Model check failed")
    return raw


def install(bundle, folder=CACHE):
    """Fixed two-part payload, no archive extraction, user filenames or executable input."""
    if len(bundle) != sum(SIZES.values()):
        raise Unavailable("Wrong release size")
    cut = SIZES["grade.onnx"]
    pair = [
        (name, verify(name, raw))
        for name, raw in zip(SIZES, (bundle[:cut], bundle[cut:]))
    ]
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, raw in pair:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(raw)
        os.replace(f.name, folder / name)


def fetch(name, settings):
    repo = settings.get("repository", "")
    token = settings.get("token", "")
    if not token or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise Unavailable()
    headers = {
        "Authorization": "Bearer " + token,
        "Accept": "application/vnd.github.raw+json",
    }
    try:
        with requests.get(
            "https://api.github.com/repos/" + repo + "/contents/" + name,
            headers=headers,
            timeout=(5, 45),
            allow_redirects=False,
            stream=True,
        ) as r:
            if r.status_code != 200:
                raise Unavailable()
            return verify(name, r.raw.read(SIZES[name] + 1, decode_content=True))
    except Exception:
        raise Unavailable() from None


def engine(raw):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        raw, sess_options=opts, providers=["CPUExecutionProvider"]
    )


def load(settings, paths=None):
    for folder in paths if paths is not None else (ROOT / "browser-models", CACHE):
        if all((folder / n).is_file() for n in SIZES):
            return tuple(engine(verify(n, (folder / n).read_bytes())) for n in SIZES)
    return tuple(engine(fetch(n, settings)) for n in SIZES)


def decode(raw):
    if len(raw) > 12 * 1024**2:
        raise ValueError("Please choose an image up to 12 MB.")
    try:
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as im:
            if (
                min(im.size) < 224
                or im.width * im.height > 24000000
                or max(im.size) > 10000
                or getattr(im, "n_frames", 1) != 1
            ):
                raise ValueError(
                    "Use a single photo at least 224 pixels per side, up to 24 MP and 10,000 pixels per side."
                )
            out = ImageOps.exif_transpose(im).convert("RGB")
            out.info.clear()
            return out
    except (OSError, Image.DecompressionBombError, SyntaxError):
        raise ValueError(
            "This image could not be decoded. Please choose a JPEG or PNG."
        ) from None


def quality(im):
    a = np.asarray(im.resize((96, 96)), dtype=np.float32)
    r, g, b = a.transpose(2, 0, 1)
    good = (r > 30) & (g > 10) & (g < 225) & (r > b * 1.05)
    contrast = float(g[good].std()) if good.any() else 0
    return (
        int(good.sum()) >= 1900 and contrast**2 >= 40,
        round(contrast, 1),
        round(float(good.mean() * 100)),
    )


def predict(session, x):
    return session.run(
        None, {"pixels": np.ascontiguousarray(x[None], dtype=np.float32)}
    )[0][0]


def prepared(im):
    return np.asarray(
        ImageOps.pad(im, (224, 224), method=Image.Resampling.LANCZOS, color="black"),
        dtype=np.float32,
    )


def grade(session, im):
    if not quality(im)[0]:
        raise ValueError(
            "Too little retinal colour or contrast. Please use a clearer fundus photograph."
        )
    with LOCK:
        y = predict(session, prepared(im))
    if (
        y.shape != (11,)
        or not np.isfinite(y).all()
        or y.min() < 0
        or y.max() > 1
        or any(abs(y[i : i + 5].sum() - 1) > 0.005 for i in (0, 5))
    ):
        raise Unavailable()
    if y[10] < 0.7:
        raise ValueError(
            "The fundus check did not pass. No grade was saved. Check the source photo."
        )
    return dict(scores=y[:5].tolist(), review=y[5:10].tolist(), fundus=float(y[10]))


def explain(session, im, label, baseline):
    # Occlusion sensitivity on the actual 224-pixel input, not a simulated saliency map.
    x = prepared(im)
    delta = np.zeros((5, 5), dtype=np.float32)
    with LOCK:
        for i, j in np.ndindex(delta.shape):
            altered = x.copy()
            altered[i * 45 : i * 45 + 45, j * 45 : j * 45 + 45] = 0
            delta[i, j] = max(0, baseline - float(predict(session, altered)[label]))
    mask = Image.fromarray(
        np.uint8(165 * delta / max(0.001, float(delta.max())))
    ).resize((224, 224), Image.Resampling.BILINEAR)
    return Image.composite(
        Image.new("RGB", (224, 224), "#00eee4"),
        Image.fromarray(x.astype("uint8")),
        mask,
    )


def spots(session, im):
    if min(im.size) < 768:
        raise ValueError("This view requires 768 pixels on each side.")
    # Same 24 overlapping tiles and edge replication as the 3.1 detail model.
    a = np.asarray(im.resize((1536, 1024)), dtype=np.float32)
    r, g = a[:, :, 0], a[:, :, 1]

    def blur(channel, d):
        # Separable box filter with clamped edge pixels.
        for axis in (0, 1):
            pads = [(0, 0), (0, 0)]
            pads[axis] = (d + 1, d)
            s = np.pad(channel, pads, mode="edge").cumsum(axis=axis, dtype=np.float64)
            channel = (
                s[2 * d + 1 :] - s[: -2 * d - 1]
                if axis == 0
                else s[:, 2 * d + 1 :] - s[:, : -2 * d - 1]
            ) / (2 * d + 1)
        return channel.astype(np.float32)

    mean = blur(g, 26)
    scale = 36 / np.sqrt(16 + np.maximum(0, blur(g * g, 26) - mean * mean))
    x = (
        np.stack([g - blur(g, 6), g - mean, r - blur(r, 26)], axis=-1)
        * scale[:, :, None]
        + 128
    )
    x[(g <= 7) | (r <= 28)] = 128
    x = np.pad(
        x.clip(0, 255).astype(np.uint8), ((32, 32), (32, 32), (0, 0)), mode="edge"
    )
    with LOCK:
        for i in range(0, 1024, 256):
            for j in range(0, 1536, 256):
                y = predict(session, x[i : i + 320, j : j + 320])[32:288, 32:288]
                patch = a[i : i + 256, j : j + 256]
                patch[y[:, :, 0] > 0.43] = [0, 255, 253]
                patch[y[:, :, 1] > 0.64] = [255, 196, 10]
    return Image.fromarray(a.astype("uint8")).resize(
        ImageOps.contain(im, (1536, 1536)).size
    )
