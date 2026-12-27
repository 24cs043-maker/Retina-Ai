"""Bilateral screening, technical triage and independently labelled research layers."""

import base64
import hashlib
import io
import math
import os
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
from config import DR_CLASSES, MODEL_PATH, MODEL_DIR
from utils.model_pipeline import load_model, predict_dr
from utils.model_artifacts import load_model_metadata
from utils.image_validation import (
    validate_file,
    validate_image_dimensions,
    assess_image_quality,
)
from utils.fundus_detector import fundus_scores
from utils.gradcam import _image_batch
from utils.recommendation_engine import recommend_next_steps

LITE = MODEL_DIR / "grading/best_dr_grading_lite.keras"
SEG = Path(
    os.getenv(
        "RETINAAI_SEGMENTATION_PATH", MODEL_DIR / "segmentation/best_lesion_unet.keras"
    )
)
LABELS = [
    "Microaneurysms",
    "Haemorrhages",
    "Hard exudates",
    "Soft exudates",
    "Neovascularization",
    "Optic disc",
    "Optic cup",
    "Fovea",
    "Macula",
    "Vessels",
]


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=5)
def cached_model(path, version):
    return load_model(path)


def decode(raw, filename):
    with Image.open(io.BytesIO(validate_file(raw, filename))) as im:
        validate_image_dimensions(im)
        return ImageOps.exif_transpose(im).convert("RGB")


def jpeg(im):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=90, subsampling=0)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def assessment(im):
    scaled = im.copy()
    scaled.thumbnail((1024, 1024))
    quality = assess_image_quality(scaled if min(scaled.size) >= 224 else im)
    arr = np.asarray(scaled)
    field = arr.max(axis=2) > 20
    if field.mean() < 0.30 or max(im.size) > 2.5 * min(im.size):
        quality["issues"].append("Limited field coverage or extreme aspect ratio.")
    glare = float((arr.min(axis=2) > 245).sum() / max(1, field.sum()))
    if glare > 0.12:
        quality["issues"].append("Excessive highlight clipping.")
    quality.update(
        valid=not quality["issues"], glare=glare, width=im.width, height=im.height
    )
    return quality


def enhance(im):
    rgb = np.asarray(im)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light = lab[:, :, 0]
    lab[:, :, 0] = cv2.createCLAHE(
        clipLimit=2.4 if light.std() < 45 else 1.5, tileGridSize=(8, 8)
    ).apply(light)
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def overlay(im, score, color):
    a = np.clip(score, 0, 1)[..., None] * 0.8
    return Image.fromarray(np.uint8(np.asarray(im) * (1 - a) + np.array(color) * a))


def anatomy(im):
    """Morphology proposals, never used to assign a DR grade."""
    green = np.asarray(im)[:, :, 1]
    d = min(im.size)
    roi = cv2.erode(
        (green > 14).astype("uint8"), np.ones((max(3, d // 20),) * 2, np.uint8)
    )
    k = (d // 32) | 1
    response = cv2.morphologyEx(
        green, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    mask = ((response > max(10, np.percentile(response, 94))) & (roi > 0)).astype(
        "uint8"
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] > max(10, d // 20))
    mask = np.isin(labels, keep[keep > 0])
    layers = {"Vessel candidates": jpeg(overlay(im, mask, (37, 246, 215)))}
    proposals = {}
    if roi.sum() > 0.25 * roi.size:
        light = cv2.GaussianBlur(green, (0, 0), max(2, d / 35))
        lo, hi, _, pt = cv2.minMaxLoc(light, mask=roi)
        if hi - lo > 15:
            x, y = pt
            yy, xx = np.indices(roi.shape)
            band = (
                (np.abs(yy - y) < 0.13 * d)
                & (np.abs(xx - x) > 0.23 * d)
                & (np.abs(xx - x) < 0.55 * d)
                & (roi > 0)
            )
            canvas = np.array(im)

            def mark(point, radius, label, color):
                cv2.circle(canvas, point, radius, color, 2, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    label,
                    (max(0, point[0] - radius), max(18, point[1] - radius - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                proposals[label] = list(point)

            mark(pt, int(d * 0.08), "Disc?", (85, 229, 255))
            if band.any():
                f = cv2.minMaxLoc(light, mask=band.astype("uint8"))[2]
                mark(f, int(d * 0.095), "Macula?", (255, 204, 85))
                mark(f, 4, "Fovea?", (255, 244, 190))
            layers["Landmark candidates"] = jpeg(Image.fromarray(canvas))
    return layers, mask, proposals


def unpad(score, im, size):
    w, h = im.size
    ratio = max(w / size, h / size)
    rw, rh = max(1, int(w / ratio)), max(1, int(h / ratio))
    x, y = int((size - w / ratio) / 2), int((size - h / ratio) / 2)
    square = cv2.resize(score, (size, size), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(square[y : y + rh, x : x + rw], im.size)


def explanations(model, im, view, idx, integrated=False):
    import tensorflow as tf

    batch = _image_batch(im, model.input_shape, tf)
    size = int(batch.shape[1])
    layers = {}
    # Use the final spatial tensor directly before global pooling, then the actual frozen head.
    pool = next(
        i
        for i, l in enumerate(model.layers)
        if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)
    )
    with tf.GradientTape() as tape:
        tape.watch(batch)
        x = batch
        for l in model.layers[1:pool]:
            x = l(x, training=False)
        maps = x
        for l in model.layers[pool:-1]:
            x = l(x, training=False)
        head = model.layers[-1]
        logit = tf.reduce_sum(x * head.kernel[:, idx], axis=1)
    g = tape.gradient(logit, maps)
    # Grad-CAM++ closed form for an exponential of a locally linear class logit.
    den = 2 * g**2 + tf.reduce_sum(maps, axis=(1, 2), keepdims=True) * g**3
    alpha = tf.math.divide_no_nan(g**2, den)
    for name, weights in [
        ("Grad-CAM", tf.reduce_mean(g, axis=(1, 2), keepdims=True)),
        (
            "Grad-CAM++",
            tf.reduce_sum(alpha * tf.nn.relu(g), axis=(1, 2), keepdims=True),
        ),
    ]:
        heat = tf.nn.relu(tf.reduce_sum(weights * maps, axis=-1))[0].numpy()
        if np.isfinite(heat).all() and heat.max() > 0:
            layers[name] = jpeg(
                overlay(view, unpad(heat / heat.max(), view, size), (255, 189, 30))
            )
    if integrated:
        total = tf.zeros_like(batch)
        for step in range(17):
            sample = batch * (step / 16)
            with tf.GradientTape() as tape:
                tape.watch(sample)
                p = model(sample, training=False)[:, idx]
            total += tape.gradient(p, sample) * (0.5 if step in (0, 16) else 1.0)
        attr = tf.reduce_sum(tf.abs(batch * total / 16), axis=-1)[0].numpy()
        if np.isfinite(attr).all() and attr.max() > 0:
            layers["Integrated gradients"] = jpeg(
                overlay(
                    view,
                    unpad(attr / max(1e-12, np.percentile(attr, 99.5)), view, size),
                    (0, 227, 250),
                )
            )
    return layers


def segmentation(im, path=SEG):
    sha = digest(path)
    meta = load_model_metadata(path.with_name(path.stem + "_metadata.json")) or {}
    net = cached_model(path, sha)
    _, h, w, _ = net.input_shape
    x = np.asarray(im.resize((w, h)), dtype=np.float32)
    if meta and (
        meta.get("sha256") != sha or meta.get("input") not in ("rgb01", "rgb255")
    ):
        raise ValueError("Incompatible segmentation metadata.")
    pred = net(
        (x if meta.get("input") == "rgb255" else x / 255)[None], training=False
    ).numpy()[0]
    if (
        pred.ndim != 3
        or not np.isfinite(pred).all()
        or pred.min() < 0
        or pred.max() > 1
    ):
        raise ValueError("Invalid segmentation tensor.")
    labels = meta.get("channels", [])
    named = (
        len(labels) == pred.shape[-1]
        and set(labels) <= set(LABELS)
        and len(set(labels)) == len(labels)
    )
    masks = {}
    for i in range(pred.shape[-1]):
        label = labels[i] if named else f"U-Net channel {i + 1}"
        masks[label] = cv2.resize(pred[:, :, i], im.size)
    return masks, named, sha[:12]


def mirror_prediction(model, im, temp):
    import tensorflow as tf
    from utils.model_pipeline import check_prediction_reliability

    batch = _image_batch(im, model.input_shape, tf)
    pair = tf.concat([batch, tf.reverse(batch, [2])], axis=0)
    raw = model(pair, training=False).numpy()
    if (
        raw.shape != (2, 5)
        or not np.isfinite(raw).all()
        or (raw < 0).any()
        or not np.allclose(raw.sum(1), 1, atol=1e-4)
        or not 0 < temp < 100
    ):
        raise ValueError("Invalid multi-view prediction.")
    z = np.mean(np.log(np.maximum(raw, 1e-15)), axis=0) / temp
    p = np.exp(z - z.max())
    p /= p.sum()
    i = int(np.argmax(p))
    return dict(
        predicted_index=i,
        predicted_grade=DR_CLASSES[i],
        confidence=float(p[i]),
        probabilities=p,
        reliability=check_prediction_reliability(p),
    )


def analyze_eye(
    im,
    path,
    version,
    detail,
    compact,
    study_masks=False,
    reference=False,
    local_mode=None,
):
    from utils.local28 import LOCAL
    from utils.grading31 import MANIFEST, OPTIONS31
    from utils.blend31 import CONFIG, OPTIONS as CROSS
    from utils.grading30 import GRADING
    from utils.fusion import FUSION
    from utils.studies import GRADER, MIXED, MULTI, SPATIAL, PILOT, ROOT, render_study

    view = im.copy()
    view.thumbnail((600, 600) if compact else (1200, 1200))
    quality = assessment(im)
    layers = {"Original": jpeg(view), "Enhanced": jpeg(enhance(view))}
    result = dict(
        quality=quality, layers=layers, warnings=[], grade=None, uncertain=True
    )
    if not quality["valid"]:
        result["reason"] = " ".join(quality["issues"])
        return result
    scores = fundus_scores(im)
    result["fundus"] = scores
    if np.mean(scores) < 0.70 or np.ptp(scores) > 0.55:
        result["reason"] = (
            "Low fundus score or disagreement between detectors. Check the source and retake."
        )
        return result
    model = (
        None
        if path in (FUSION, LOCAL, GRADING, MANIFEST, CONFIG)
        else cached_model(path, version)
    )
    profile = os.getenv("RETINAAI_DOMAIN_PROFILE")
    if reference and path == GRADER:
        profile = ROOT / "retina/reference.npz"
    if profile:
        if path in (FUSION, LOCAL, GRADING, MANIFEST, CONFIG):
            raise ValueError(
                "Single-model reference profiles cannot be used with the combined grader. Select the matching grader."
            )
        from tools.domain import check_domain

        result["domain"] = check_domain(profile, model, im, version)
        if not result["domain"]["accepted"]:
            result["reason"] = (
                "Outside the configured reference distribution. Review the image source manually."
            )
            return result
    meta = load_model_metadata() if path == MODEL_PATH else None
    if path in (GRADER, MIXED, MULTI, SPATIAL, PILOT):
        meta = load_model_metadata(path.with_name("grader_metadata.json"))
        if not meta or meta.get("sha256") != version:
            raise ValueError("Research grader metadata mismatch.")
        result["warnings"].append(
            "Experimental grader. Performance varies between datasets and clinical accuracy is unknown."
        )
    if (
        meta
        and meta.get("calibration_temperature") is not None
        and meta.get("sha256") != version
    ):
        raise ValueError("Bind calibration metadata to this model checksum before use.")
    if meta and (
        meta.get("sha256", version) != version
        or meta.get("classes", DR_CLASSES) != DR_CLASSES
    ):
        raise ValueError("Model metadata mismatch.")
    temp = (meta or {}).get("calibration_temperature")
    if path in (LOCAL, GRADING, MANIFEST, CONFIG):
        if path in (MANIFEST, CONFIG):
            from utils.grading31 import predict_image
        elif path == GRADING:
            from utils.grading30 import predict_image
        else:
            from utils.local28 import predict_image

        pred, members, disagree, rule = predict_image(im, version, local_mode)
        temp = rule["post_temp"] if path == LOCAL else rule["temp"]
        if path == GRADING:
            result["spot_fusion"] = rule["lesions"]
            result["warnings"].append(
                "Research only. Performance varies across datasets. Tiny red regions can be missed. The high resolution overlays never alter the grade."
            )
        result.update(members=members, disagreement=disagree, local_mode=local_mode)
        if pred.get("mode_grades"):
            result["mode_grades"] = pred["mode_grades"]
        result["warnings"].append(
            "Research only. Weighted class scores can miss mild disease or flag healthy images. Always review independently."
        )
        if disagree:
            result["warnings"].append(
                "The component models disagree by at least two grades or across the grade 2 boundary."
            )
    elif path == FUSION:
        from utils.fusion import predict_image

        pred, members, disagree, params, engine, batch = predict_image(im, version)
        temp = params["temperature"]
        result.update(members=members, disagreement=disagree)
        result["warnings"].append(
            "Combined research grader. Review the original image independently. Mild cases can be missed."
        )
        if disagree:
            result["warnings"].append(
                "The grades differ by two or more levels or cross the grade 2 boundary. Marked uncertain."
            )
    elif path in (MULTI, SPATIAL, PILOT):
        if not meta.get("mirror_logit_average") or not temp:
            raise ValueError("Missing mirror calibration metadata.")
        pred = mirror_prediction(model, im, float(temp))
        result["warnings"].append(
            "The grade combines both horizontal orientations. Explanations illustrate the original orientation only."
        )
    else:
        pred = predict_dr(model, im, 1.0 if temp is None else float(temp))
    p = pred["probabilities"]
    result.update(
        grade=pred["predicted_grade"],
        probabilities=p.tolist(),
        confidence=pred["confidence"],
        temperature=temp,
        uncertain=not pred["reliability"]["reliable"],
        margin=pred["reliability"]["margin"],
        entropy=float(-np.sum(p * np.log(np.maximum(1e-12, p))) / math.log(5)),
    )
    extra, vessels, points = anatomy(view)
    layers.update(extra)
    result["candidates"] = points
    result["vessel_fraction"] = float(vessels.mean())
    try:
        if path in (LOCAL, GRADING, MANIFEST, CONFIG):
            if detail:
                from utils.local28 import occlusion

                layers.update(
                    occlusion(
                        im,
                        view,
                        version,
                        local_mode,
                        pred["predicted_index"],
                        pred["confidence"],
                    )
                )
                result["warnings"].append(
                    "Occlusion shows score changes after hiding coarse blocks. It cannot identify individual lesions."
                )
        elif path == FUSION:
            from utils.fusion import explain

            layers.update(
                explain(engine, params, batch, pred["predicted_index"], view, detail)
            )
        else:
            layers.update(
                explanations(model, im, view, pred["predicted_index"], detail)
            )
        if path not in (LOCAL, GRADING, MANIFEST, CONFIG) and "Grad-CAM" not in layers:
            result["warnings"].append("No positive Grad-CAM signal for this grade.")
    except Exception as exc:
        result["warnings"].append(
            "Explanation unavailable (" + type(exc).__name__ + ")."
        )
    if study_masks and not compact:
        render_study(
            view,
            result,
            im,
            fusion=study_masks in ("fusion", "regions", "regions30"),
            verify=study_masks in ("regions", "regions30"),
            **({"patch30": True} if study_masks == "regions30" else {}),
        )
    elif not compact:
        try:
            masks, named, seg_version = segmentation(view)
            result.update(named=named, seg_version=seg_version, areas={})
            for name, mask in masks.items():
                layers[name] = jpeg(overlay(view, mask, (255, 74, 146)))
                result["areas"][name] = float(np.mean(mask >= 0.5))
            layers["Combined"] = jpeg(
                overlay(
                    overlay(view, vessels, (37, 246, 215)),
                    np.maximum.reduce(list(masks.values())),
                    (255, 74, 146),
                )
            )
        except Exception as exc:
            result["warnings"].append(
                "Segmentation unavailable (" + type(exc).__name__ + ")."
            )
    return result


def summarize(eyes, model):
    if not eyes or not set(eyes) <= {"Left", "Right"}:
        raise ValueError("Supply a right or left image.")
    graded = [r for r in eyes.values() if r["grade"]]
    issue = len(graded) != len(eyes)
    uncertain = any(r["uncertain"] for r in graded)
    worst = max((DR_CLASSES.index(r["grade"]) for r in graded), default=-1)
    status = (
        "Retake required"
        if issue
        else "Uncertain"
        if uncertain
        else "Passed technical checks"
    )
    if issue:
        action = "Repeat rejected images and arrange clinician review. Incomplete examination."
    elif uncertain:
        action = "Review the images manually. Model scores are inconclusive."
    else:
        action = (
            "Clinician review required. "
            + recommend_next_steps(DR_CLASSES[worst], image_quality_status="passed")[
                "action"
            ]
        )
    if worst >= 2:
        action = "Flag for prompt specialist review. " + action
    return dict(
        eyes=eyes,
        model=model,
        status=status,
        action=action,
        priority=max(worst, 2 if issue or uncertain else 0),
        highest=None if worst < 0 else DR_CLASSES[worst],
    )


def screen(
    images,
    lite=False,
    detail=False,
    compact=False,
    study=False,
    study_masks=False,
    reference=False,
):
    from utils.fusion import FUSION
    from utils.studies import GRADER, MIXED, MULTI, SPATIAL, PILOT

    from utils.local28 import LOCAL, OPTIONS
    from utils.grading31 import MANIFEST, OPTIONS31
    from utils.blend31 import CONFIG, OPTIONS as CROSS
    from utils.grading30 import GRADING, OPTIONS30

    if lite and study:
        raise ValueError("Choose only one classifier.")
    if (
        len(images) == 2
        and len({hashlib.sha256(im.tobytes()).digest() for im in images.values()}) == 1
    ):
        raise ValueError(
            "Both eyes contain the same image. Upload two different captures."
        )
    path = (
        CONFIG
        if study in CROSS
        else MANIFEST
        if study in OPTIONS31
        else GRADING
        if study in OPTIONS30
        else LOCAL
        if study in OPTIONS
        else FUSION
        if study == "fusion"
        else PILOT
        if study == "pilot"
        else MULTI
        if study == "multi"
        else SPATIAL
        if study == "spatial"
        else MIXED
        if study == "mixed"
        else GRADER
        if study
        else (LITE if lite else MODEL_PATH)
    )
    version = digest(path)
    eyes = {
        side: analyze_eye(
            im,
            path,
            version,
            detail,
            compact,
            study_masks,
            reference,
            **(
                {"local_mode": study}
                if path in (LOCAL, GRADING, MANIFEST, CONFIG)
                else {}
            ),
        )
        for side, im in images.items()
    }
    return summarize(
        eyes,
        (
            CROSS[study] + " research"
            if path == CONFIG
            else OPTIONS31[study] + " research"
            if path == MANIFEST
            else OPTIONS30[study] + " research"
            if path == GRADING
            else OPTIONS[study] + " research"
            if path == LOCAL
            else "Combined 2.4 research"
            if path == FUSION
            else "DDR CPU pilot research"
            if path == PILOT
            else "Three-source research"
            if path == MULTI
            else "Spatial research"
            if path == SPATIAL
            else "Mixed research"
            if path == MIXED
            else "RetinaMNIST research"
            if study
            else path.stem
        )
        + " / "
        + version[:12],
    )
