"""Clean, deduplicate, link twin papers, freeze the split. Writes data/processed.csv + tables."""
import json
import pandas as pd
from lpbf import ROOT, TAB
from lpbf.data import build
raw, d, twins, dedup = build()
d.to_csv(ROOT / "data" / "processed.csv", index=False)
twins.to_csv(TAB / "twin_papers.csv", index=False)
s = d.groupby("split").agg(rows=("rd", "size"), papers=("paper", "nunique"), groups=("group", "nunique"),
                           defects=("defect", "sum"), critical=("critical", "sum"), median_rd=("rd", "median"))
s.to_csv(TAB / "split_summary.csv")
pd.crosstab([d.split, d.material], d.defect).to_csv(TAB / "split_by_alloy.csv")
t = d[(d.split == "test") & (d.defect == 1)].groupby(["material", "paper"]).size().sort_values(ascending=False)
t.to_csv(TAB / "test_defects_by_paper.csv")
json.dump({"raw_rows": len(raw), "raw_papers": int(raw.paper.nunique()), **dedup, "clean_rows": len(d),
           "moved_to_dev": int(((d.split_draft == "test") & (d.split == "dev")).sum())},
          open(TAB / "cleaning.json", "w"), indent=1)
print(open(TAB / "cleaning.json").read(), twins, s, pd.crosstab([d.split, d.material], d.defect), t, sep="\n")
