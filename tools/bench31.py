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
        "local28": "2.8 / 2.9 Ensemble",
        "early28": "2.8 / 2.9 Mild review",
        "focus30": "3.0 Balanced",
        "mild30": "3.0 Mild review",
        "blend31": "3.1 Cross-version",
        "early31": "3.1 Early review",
        "focus31": "3.1 Consensus · portable",
        "mild31": "3.1 Mild review · portable",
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
                writer.writerow([title, names.get(k, k), *[v[i] for i in fields]])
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
    for mode in ["3.0 Tiny review", "3.1 Recheck", "3.1 Recheck + Extended HE"]:
        hits = []
        extra = 0
        for label in ("Microaneurysms", "Haemorrhages"):

            def choose(site):
                if mode.startswith("3.0"):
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
