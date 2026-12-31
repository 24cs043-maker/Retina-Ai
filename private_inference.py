"""Model bytes stay on the server. Only approved, byte-identical exports can run."""

from pathlib import Path
import os, io, hashlib, json, tempfile, threading, re
import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort
import requests
import logging
import time
from urllib3.exceptions import HTTPError

LOG = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
SIZES = {"grade.onnx": 23179118, "detail.onnx": 275627}
CHECKS = json.loads((ROOT / "private-checksums.json").read_text())
CACHE = Path.home() / ".retinaai32"
NAMES = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]
LOCK = threading.BoundedSemaphore(1)
# Bound memory during tiling as well as inference.
DETAIL_LOCK = threading.BoundedSemaphore(1)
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
            try:
                f.write(raw)
                f.close()
                os.replace(f.name, folder / name)
            finally:
                Path(f.name).unlink(missing_ok=True)


def fetch(name, settings):
    repo = str(settings.get("repository") or "").strip()
    token = str(settings.get("token") or "").strip()
    if name not in SIZES or not token or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise Unavailable("Check Streamlit models configuration")
    headers = {
        "Authorization": "Bearer " + token,
        "Accept": "application/vnd.github.raw+json",
        "Accept-Encoding": "identity",
    }
    for attempt in range(3):
        try:
            with requests.get(
                "https://api.github.com/repos/" + repo + "/contents/" + name,
                headers=headers,
                timeout=(4, 20),
                allow_redirects=False,
                stream=True,
            ) as response:
                status = response.status_code
                if status == 200:
                    raw = response.raw.read(SIZES[name] + 1, decode_content=True)
                    if len(raw) >= SIZES[name]:
                        return verify(name, raw)
                    reason = "Incomplete model download"
                elif status in (408, 429, 500, 502, 503, 504):
                    reason = f"Temporary GitHub error {status}"
                else:
                    raise Unavailable(f"Private model access failed (HTTP {status})")
        except (requests.RequestException, HTTPError, OSError):
            reason = "Model transfer failed"
        if attempt < 2:
            time.sleep(0.5 * 2**attempt)
    raise Unavailable(reason) from None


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
            try:
                return tuple(
                    engine(verify(n, (folder / n).read_bytes())) for n in SIZES
                )
            except (OSError, Unavailable):
                # A damaged pair cannot be used. Try the next trusted source.
                continue
    # A host rebuild clears both the Streamlit sessions and the local disk.
    # Validate the full pair before creating sessions or persisting anything.
    try:
        pair = [fetch(n, settings) for n in SIZES]
    except Unavailable as exc:
        LOG.warning("RetinaAI recovery: %s", exc)
        raise
    sessions = tuple(engine(raw) for raw in pair)
    if paths is None:
        try:
            install(b"".join(pair), CACHE)
        except OSError:
            LOG.warning("RetinaAI cache unavailable. Using verified in-memory sessions.")
    LOG.info("RetinaAI restored both verified sessions from GitHub")
    return sessions


def decode(raw):
    if len(raw) > 12 * 1024**2:
        raise ValueError("Please choose an image up to 12 MB.")
    try:
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as im:
            if (
                min(im.size) < 512
                or im.width * im.height > 24000000
                or max(im.size) > 10000
                or getattr(im, "n_frames", 1) != 1
            ):
                raise ValueError(
                    "Use a single photo at least 512 pixels per side, up to 24 MP and 10,000 pixels per side."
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


def check_photo(im):
    """Conservative technical checks for colour fundus photos. Not clinical gradability."""
    good, contrast, area = quality(im)
    if not good:
        raise ValueError(
            "Too little retinal colour or contrast. Use a clear colour fundus photo."
        )
    if min(im.size) < 512:
        raise ValueError(
            "Insufficient detail. Use the original image at least 512 pixels per side."
        )
    if max(im.size) / min(im.size) > 1.95:
        raise ValueError("Unusual proportions. Supply a full field of one eye.")
    x = np.asarray(im.resize((512, 512)), dtype=np.float32)
    r, g, b = x.transpose(2, 0, 1)
    field = (g > 12) & (r > 35) & (r > b * 1.05)
    if field.mean() < 0.24 or field.mean() > 0.985:
        raise ValueError(
            "Retinal field incomplete or tightly cropped. Retake with the full retina in frame."
        )
    brightness = float(g[field].mean())
    if brightness < 38 or brightness > 175 or (g > 235).mean() > 0.10:
        raise ValueError(
            "Exposure outside the supported range. Retake in even lighting."
        )
    # Distributed fine structure prevents a sharp outer border alone from passing.
    edges = abs(
        g[2:, 1:-1] + g[:-2, 1:-1] + g[1:-1, 2:] + g[1:-1, :-2] - 4 * g[1:-1, 1:-1]
    )
    detail = float((edges[field[1:-1, 1:-1]] > 3).mean())
    borders = [field[:10], field[-10:], field[:, :10], field[:, -10:]]
    if any(
        abs(a.mean() - b.mean()) > 0.76 for a, b in zip(borders[::2], borders[1::2])
    ):
        raise ValueError(
            "Retinal field is cut off on one side. Supply the centred, uncropped photograph."
        )
    if detail < 0.10:
        raise ValueError(
            "Image is blurred or lacks fine detail. Use an in-focus original without enlargement."
        )
    return dict(
        width=im.width,
        height=im.height,
        coverage=area,
        contrast=contrast,
        brightness=round(brightness, 1),
        edge_percent=round(detail * 100, 1),
    )


def similar(left, right):
    """Catch recompression, resizing, reflections and quarter turns, independent of EXIF."""

    def descriptor(im):
        g = np.asarray(im.getchannel("G").resize((192, 192)), dtype=np.float32)
        # Compare local structure rather than the shared circular border.
        g = g[30:-30, 30:-30]
        from scipy.ndimage import gaussian_filter

        d = g - gaussian_filter(g, 2.0)
        d = np.clip(d, -12, 12)
        return d / max(float(np.sqrt((d * d).sum())), 1e-6)

    x, y = descriptor(left), descriptor(right)
    if any(
        float((x * np.rot90(a, n)).sum()) > 0.95
        for n in range(4)
        for a in (y, np.fliplr(y))
    ):
        return True
    # Compare local landmarks after rotation, cropping or resizing. Suppress the common rim.
    from skimage.feature import ORB, match_descriptors
    from skimage.measure import ransac
    from skimage.transform import SimilarityTransform

    def landmarks(im):
        g = np.asarray(im.getchannel("G").resize((384, 384)), dtype=np.float32) / 255
        detector = ORB(n_keypoints=400, fast_threshold=0.045)
        detector.detect_and_extract(g)
        keep = np.linalg.norm(detector.keypoints - 192, axis=1) < 161
        return detector.keypoints[keep], detector.descriptors[keep]

    try:
        a, fa = landmarks(left)
        for other in (right, ImageOps.mirror(right)):
            b, fb = landmarks(other)
            if min(len(a), len(b)) < 10:
                continue
            pairs = match_descriptors(fa, fb, cross_check=True, max_ratio=0.79)
            if len(pairs) < 10:
                continue
            source, target = a[pairs[:, 0]], b[pairs[:, 1]]
            transform, keep = ransac(
                (source, target),
                SimilarityTransform,
                min_samples=3,
                residual_threshold=3,
                max_trials=80,
                rng=42,
            )
            if (
                transform is not None
                and keep.sum() >= 10
                and keep.mean() >= 0.45
                and np.linalg.norm(np.ptp(source[keep], axis=0)) > 70
            ):
                return True
    except (ValueError, RuntimeError):
        # Some photos have too few stable points. Manual eye confirmation still applies.
        pass
    return False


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
    checks = check_photo(im)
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
    return dict(
        quality=checks,
        scores=y[:5].tolist(),
        review=y[5:10].tolist(),
        fundus=float(y[10]),
    )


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


STANDARD_LIMITS = (0.43, 0.64)
TINY_LIMITS = (0.15, 0.90)


def tiny_preview(session, im):
    """Additional research view only. Never used to grade or update a report."""
    with DETAIL_LOCK:
        return _tiles(session, im, False, tiny_review=True)


def spots(session, im, with_stats=False):
    with DETAIL_LOCK:
        return _tiles(session, im, with_stats)


def _tiles(
    session, im, with_stats, *, masks_only=False, raw_maps=False, tiny_review=False
):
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
    limits = TINY_LIMITS if tiny_review else STANDARD_LIMITS
    masks = np.zeros((1024, 1536, 2), bool)
    if raw_maps:
        maps = np.empty(masks.shape, dtype=np.float32)
    with LOCK:
        for i in range(0, 1024, 256):
            for j in range(0, 1536, 256):
                y = predict(session, x[i : i + 320, j : j + 320])[32:288, 32:288]
                patch = a[i : i + 256, j : j + 256]
                if y.shape != (256, 256, 2) or not np.isfinite(y).all():
                    raise Unavailable()
                if raw_maps:
                    maps[i : i + 256, j : j + 256] = y
                    continue
                m = masks[i : i + 256, j : j + 256]
                m[:, :, 0] = y[:, :, 0] > limits[0]
                m[:, :, 1] = y[:, :, 1] > limits[1]
                patch[m[:, :, 0]] = [0, 255, 253]
                patch[m[:, :, 1]] = [255, 196, 10]
    if raw_maps:
        return maps
    if masks_only:
        return masks
    image = Image.fromarray(a.astype("uint8")).resize(
        ImageOps.contain(im, (1536, 1536)).size
    )

    if not with_stats:
        return image
    # Describe connected highlighted regions, never clinical lesion counts.
    from scipy.ndimage import label, find_objects

    stats = {}
    for idx, name in enumerate(("cyan", "amber")):
        lab, n = label(masks[:, :, idx], np.ones((3, 3), int))
        sizes = np.bincount(lab.ravel())[1:]
        boxes = find_objects(lab)
        biggest = np.argsort(-sizes)[:20]
        marks = []
        for k in biggest:
            ys, xs = boxes[k]
            marks.append(
                {
                    "x_pct": round((xs.start + xs.stop) * 50 / 1536, 2),
                    "y_pct": round((ys.start + ys.stop) * 50 / 1024, 2),
                    "map_pixels": int(sizes[k]),
                }
            )
        stats[name] = {"regions": int(n), "largest": marks}
    return image, stats


def candidate_masks(session, im):
    """Offline evaluation of the actual two web channels before rendering."""
    with DETAIL_LOCK:
        return _tiles(session, im, False, masks_only=True)
