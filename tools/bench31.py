"""Write aggregate tables only. No individual images or model parameters."""

import json, csv
from utils.encoder31 import DIR, WEB


def build():
    def read(name):
        return json.loads((DIR / (name + ".json")).read_text())

    a = read("test")
    b = read("external")
    cross = read("cross")
    sites = {
        "all": "Pooled",
        "aptos": "APTOS",
        "retina": "RetinaMNIST+",
        "eye": "EyePACS subset",
        "idrid": "IDRiD",
        "ddr": "DDR",
        "fdr": "FDR26 external",
    }
    names = {
        "local28": "Ensemble",
        "early28": "Ensemble Mild review",
        "focus30": "Balanced",
        "mild30": "Balanced mild review",
        "blend31": "Combined ensemble",
        "early31": "Early review",
        "focus31": "Consensus · portable",
        "mild31": "Mild review · portable",
    }

    # Additional classifiers in the full CSV, outside the shortlist.
    csv_names = {
        **names,
        "fusion24": "Fusion",
        "mild25": "Mild specialist",
        "ordinal27": "Ordinal",
        "2.2 Spatial": "Spatial",
        "2.2 Multi": "Spatial Multi",
        "2.3 Pilot": "DDR pilot",
    }

    def group(k):
        return (
            {**b["all"], **cross["external"]["all"]}
            if k == "fdr"
            else {**a[k], **cross["test"][k]}
        )

    with (WEB / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        fields = [
            "n",
            "correct",
            "accuracy",
            "balanced",
            "mild_correct",
            "mild_total",
            "normal_as_mild",
            "normal_as_dr",
            "mild_precision",
        ]
        writer.writerow(["cohort", "mode", *fields])
        for site, title in sites.items():
            for k, v in group(site).items():
                writer.writerow([title, csv_names.get(k, k), *[v[i] for i in fields]])
    rows = []
    for k, title in names.items():
        r = group("all")[k]
        rows.append(
            [
                title,
                f"{r['accuracy']:.2%}",
                f"{r['mild_correct']} / {r['mild_total']}",
                r["normal_as_mild"],
                r["normal_as_dr"],
                f"{group('fdr')[k]['accuracy']:.2%}",
            ]
        )
    old = read("lesions")
    cap = read("limited")
    tiny = []
    for mode in ["Patch Tiny review", "Refined Recheck", "Refined Recheck + Extended HE"]:
        hits = []
        extra = 0
        for label in ("Microaneurysms", "Haemorrhages"):

            def choose(site):
                if mode.startswith("Patch"):
                    return old[site][label]["before"]
                if "Extended" in mode and label == "Haemorrhages":
                    return old[site][label]["after"]
                return cap[site][label]

            values = [choose(k) for k in old]
            hits.append(
                f"{sum(v['tiny_hits'] for v in values)} / {sum(v['tiny_total'] for v in values)}"
            )
            extra += sum(v["extra"] for v in values)
        tiny.append([mode, *hits, extra])
    (WEB / "bench.json").write_text(
        json.dumps(dict(grading=rows, lesions=tiny), indent=2, ensure_ascii=False)
    )
    print(rows, tiny)


if __name__ == "__main__":
    build()
