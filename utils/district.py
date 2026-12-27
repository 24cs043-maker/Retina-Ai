"""Repeatable discrete-event capacity experiment in working minutes."""

from heapq import heapreplace
import numpy as np
import pandas as pd


def simulate(
    volume=120000,
    days=250,
    stations=12,
    doctors=6,
    capture=8,
    review=4,
    retake=0.08,
    referral=0.15,
    seed=42,
):
    if (
        min(volume, days, stations, doctors, capture, review) <= 0
        or not 0 <= retake <= 1
        or not 0 <= referral <= 1
    ):
        raise ValueError("Invalid district parameters.")
    rng = np.random.default_rng(seed)
    end = days * 480
    arrivals = np.sort(rng.uniform(0, end, volume))
    repeats = rng.random(volume) < retake
    flags = rng.random(volume) < referral
    scans = rng.gamma(9, capture / 9, volume) * (1 + repeats.astype(int))
    reads = rng.gamma(9, review / 9, volume)

    def serve(t, minutes, count):
        available = [0.0] * count
        done = np.empty(volume)
        waits = np.empty(volume)
        for i in np.argsort(t, kind="stable"):
            start = max(available[0], t[i])
            waits[i] = start - t[i]
            done[i] = start + minutes[i]
            heapreplace(available, done[i])
        return done, waits

    scanned, w1 = serve(arrivals, scans, stations)
    done, w2 = serve(scanned, reads, doctors)
    close = np.arange(1, days + 1) * 480
    visits = np.searchsorted(arrivals, close)
    completed = np.searchsorted(np.sort(done), close)
    captured = np.searchsorted(np.sort(scanned), close)
    frame = pd.DataFrame(
        {
            "Day": np.arange(1, days + 1),
            "Arrivals": visits,
            "Captured": captured,
            "Reviewed": completed,
            "Waiting for capture": visits - captured,
            "Waiting for review": captured - completed,
        }
    )
    stats = {
        "arrivals": volume,
        "completed": int(completed[-1]),
        "backlog": int(volume - completed[-1]),
        "repeat_images": int(repeats.sum()),
        "referrals": int(np.sum(flags & (done <= end))),
        "median_wait_min": round(float(np.median(w1 + w2)), 2),
        "p95_wait_min": round(float(np.quantile(w1 + w2, 0.95)), 2),
        "capture_load": round(float(scans.sum() / end / stations), 3),
        "review_load": round(float(reads.sum() / end / doctors), 3),
    }
    return stats, frame


def staffing(volume, days, capture, review, retake, target=0.85):
    """Minimum parallel servers by expected annual workload, ignoring queue variability."""
    from math import ceil

    if (
        min(volume, days, capture, review) <= 0
        or not 0 <= retake <= 1
        or not 0 < target <= 1
    ):
        raise ValueError("Invalid planning parameters.")
    minutes = days * 480 * target
    return {
        "stations": ceil(volume * (1 + retake) * capture / minutes),
        "doctors": ceil(volume * review / minutes),
    }
