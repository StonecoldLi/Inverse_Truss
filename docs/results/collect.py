"""Optional extraction of aggregate tables from the original research workspace."""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE3 = Path("Phase_3")
INVERSE = PHASE3 / "Inverse_20261228_工况与多解"
FUSION = Path("Phase_4/Fusion_20261227")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def select(rows, names):
    return [{key: row[key] for key in names.split()} for row in rows]


def extract(root):
    tables = {}
    study = root / INVERSE
    score = read(study / "结果/C4.csv")
    action = read(study / "结果/C4_actions.csv")
    # Keep n (cases) and N (force error) distinct in the original case-sensitive header.
    index = {(r["scenario"], r["form"]): r for r in score}
    if len(index) != len(score) or len(score) != 24:
        raise ValueError("Expected six scenarios, each with four structural states")
    data = []
    for r in action:
        if r["policy"] not in ("shared", "width"):
            continue
        s = index[r["scenario"], r["form"]]
        if s["n"] != r["n"]:
            raise ValueError("Position and update counts use different populations")
        data.append(dict(r, target=s["target"], both=s["both"]))
    tables["c4"] = select(data, "scenario form policy n target both writes bad tight")

    counts = []
    for r in read(root / PHASE3 / "多杆组合核查_20261229/组合覆盖汇总.csv"):
        study_name = {"C3 九站": "C3", "C4 九站": "C4", "C3与C4合并去重": "union"}.get(r["试验或合并口径"])
        if study_name and r["结构"] == "G100":
            counts.append(dict(study=study_name, members=r["损伤根数"], cases=r["检验例数"],
                               distinct=r["不同真值杆组"], possible=r["全部可能杆组"],
                               singletons=r["仅出现一次的杆组"]))
    tables["coverage"] = counts
    station = read(study / "附录/单站换载核查/输出/conditional.csv")
    tables["station"] = select([r for r in station if r["scope"] in ("healthy", "overall")],
                               "scope method n success lo hi")
    individual = read(root / PHASE3 / "Inverse_20261226/runs/individual/summary.csv")
    tables["layouts"] = select([r for r in individual if r["family"] == "all"],
                               "arm graphs nh fa nd hits3 point joint X Y Z raw")
    band = read(root / FUSION / "results/band_summary.csv")
    tables["bands"] = select([r for r in band if r["group"] == "all" and
                              r["method"] in ("FE2", "data", "coupled2")],
                             "band method n median mean p90 worst beats_data")
    lab = read(root / FUSION / "lab_transfer/group_scores.csv")
    tables["splits"] = select([r for r in lab if r["method"] == "1NN" and r["subset"] == "all"],
                              "split method conditions exact")
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Root of the complete local research archive")
    cli.add_argument("--out", type=Path, default=HERE)
    args = cli.parse_args()
    data = extract(args.root)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in data.items():
        with (args.out / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))
