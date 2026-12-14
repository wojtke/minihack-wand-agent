"""Learning curves on all 14 levels for the LSTM runs on the new maps (runs/training/7-nowe-mapy).

Points: checkpoint-evals/step-*.json (every 5M steps) and eval.json (final model), win rate on test seeds.
    python tools/night_curves.py [--out runs/viz/agregaty/krzywe-nowe-mapy.html]
"""
import argparse
import json
import pathlib
import re
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from eval_curves import panel  # noqa: E402

from wand_agent.native import ALL_LEVELS  # noqa: E402

STAGE = pathlib.Path("runs/training/7-nowe-mapy")
# (label, colour, {seed: [(run folder, million steps before it started)]}): a run that crashed was
# resumed from its last checkpoint in <run>-cont (weights only: optimizer, SIL buffer and RND restart).
GROUPS = [
    ("LSTM 128 + kd + SIL", "#1baf7a", {"1": [("lstm-kd-sil-30m-s1", 0), ("lstm-kd-sil-30m-s1-cont", 5.50144)],
                                        "2": [("lstm-kd-sil-30m-s2", 0), ("lstm-kd-sil-30m-s2-cont", 15.5008)]}),
    ("LSTM 128 + kd, bez SIL", "#eb6834", {"1": [("lstm-kd-30m-s1", 0)], "2": [("lstm-kd-30m-s2", 0)]}),
]
OLD_LSTM = [f"text-lstm-kd-30m-s{i}" for i in (1, 2, 3, 5, 6, 7, 8)]  # 4 levels only, same network


def rates(path):
    d = json.loads(path.read_text())["levels"]
    return {lv: d[lv]["wins"] / d[lv]["games"] for lv in ALL_LEVELS if lv in d}


def load_run(run, offset=0):
    d = STAGE / run
    if not d.exists():
        return {}
    pts = {}
    for p in (d / "checkpoint-evals").glob("step-*.json"):
        pts[int(re.search(r"step-(\d+)", p.name).group(1)) / 1e6] = rates(p)
    if (d / "eval.json").exists() and (d / "summary.json").exists():
        steps = json.loads((d / "summary.json").read_text())["steps"]
        pts[steps / 1e6] = rates(d / "eval.json")
    return {round(m + offset, 1): r for m, r in pts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/viz/agregaty/krzywe-nowe-mapy.html")
    args = ap.parse_args()
    data = [(label, colour, {seed: {m: r for run, offset in parts for m, r in load_run(run, offset).items()}
                             for seed, parts in seeds.items()}) for label, colour, seeds in GROUPS]
    old = [json.loads(pathlib.Path(f"runs/training/6-tekst/{r}/eval.json").read_text())["levels"] for r in OLD_LSTM]
    old_rate = {lv: statistics.mean(o[lv]["wins"] / o[lv]["games"] for o in old) for lv in ("Easy", "Medium", "Hard", "Pro")}

    def series(level):
        out = []
        for label, colour, seeds in data:
            by_m, by_seed = {}, {}
            for seed, pts in seeds.items():
                by_seed[seed] = {m: r[level] for m, r in pts.items() if level in r}
                for m, v in by_seed[seed].items():
                    by_m.setdefault(m, []).append(v)
            if by_m:
                out.append((label, colour, by_m, by_seed))
        return out

    legend = "".join(f'<span><i class="sw" style="background:{c}"></i>{lab}: seedy {", ".join(sorted(s))}</span>'
                     for lab, c, s in data)
    legend += '<span><i class="sw dash"></i>stary LSTM-kd 30 mln, trenowany tylko na Easy–Pro (średnia z 7 seedów)</span>'
    panels = "".join(f'<div class="card"><h3>{lv}</h3>{panel(lv, series(lv), old_rate.get(lv), 30, per_seed=True)}</div>'
                     for lv in ALL_LEVELS)

    head = "".join(f"<th class=num>{lv}</th>" for lv in ALL_LEVELS)
    rows = []
    for label, _, seeds in data:
        for seed, pts in sorted(seeds.items()):
            if pts:
                m = max(pts)
                rows.append(f"<tr><td>{label}, seed {seed}</td><td class=num>{m:g}</td>"
                            + "".join(f"<td class=num>{pts[m].get(lv, float('nan')):.0%}</td>" for lv in ALL_LEVELS)
                            + "</tr>")
    rows.append("<tr><td>stary LSTM-kd (7 seedów)</td><td class=num>30</td>"
                + "".join(f"<td class=num>{old_rate[lv]:.0%}</td>" if lv in old_rate else "<td class=num>–</td>"
                          for lv in ALL_LEVELS) + "</tr>")

    css = pathlib.Path("tools/eval_curves.py").read_text().split("<style>")[1].split("</style>")[0].replace("{{", "{").replace("}}", "}")
    html = f"""<!doctype html>
<html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Krzywe uczenia: nowe mapy</title><style>{css}</style></head><body><main>
<h1>Krzywe uczenia: LSTM na 14 poziomach</h1>
<p class="sub">Odsetek wygranych, polityka greedy, seedy testowe od 100&nbsp;000&nbsp;000 (każda wygenerowana mapa jest nowa). Checkpointy co 5 mln kroków: 100 gier na poziom; ostatni punkt (model końcowy): 200 gier na poziom.</p>
<div class="legend">{legend}</div>
<div class="grid2">{panels}</div>
<p class="note">Cienkie linie: pojedyncze seedy. Gruba linia: średnia z seedów, które doszły do danego punktu. Run bez SIL, seed 2, zatrzymany po 2 mln kroków; seed 1 doszedł do 30 mln. Runy z SIL przerwał błąd generatora map (seed 1 przy 5,8 mln, seed 2 przy 15,9 mln); wznowione z ostatniego checkpointu (same wagi, learning rate dalej wg harmonogramu 30 mln, bufor SIL i RND od zera). Kd: kill_bonus 0,5, frozen_penalty 0,01, drop_penalty 0,05.</p>
<h2>Wynik ostatniego punktu każdego runu</h2>
<div class="tablewrap"><table><tr><th>Run</th><th class=num>Mln kroków</th>{head}</tr>{"".join(rows)}</table></div>
</main></body></html>"""
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(out)


if __name__ == "__main__":
    main()
