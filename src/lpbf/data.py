"""Data pipeline: load -> normalise strings -> deduplicate -> link twin papers -> freeze split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from . import CFG, ROOT, TAU, TAU_C

RENAME = {"No.": "no", "Material": "material", "Density Measurement Method": "density_method",
          "Atmosphere": "atmosphere", "Printed Geom.": "printed_geom", "Laser Power (W)": "P",
          "Scan Speed (mm/s)": "v", "Hatch space (mm)": "hatch", "Layer thickness (mm)": "layer",
          "Spot size (mm)": "spot", "Geometric Factor": "geom_factor", "D50 μm": "d50",
          "RD (%)": "rd", "Printer Model": "printer", "DOI": "doi"}
DEDUP_KEY = ["material", "P", "v", "hatch", "layer", "rd"]
SETTING = ["material", "P", "v", "hatch", "layer"]


def load_raw():
    d = pd.read_excel(ROOT / "data" / "dataset.xlsx", sheet_name="data").rename(columns=RENAME)
    for c in d.select_dtypes(include=["object", "string"]):
        d[c] = d[c].astype(str).str.replace("\xa0", " ").str.strip()
    # One identifier per paper: resolver prefix and case do not distinguish DOIs.
    d["paper"] = (d["doi"].str.lower()
                  .str.replace(r"^https?://(dx\.)?doi\.org/", "", regex=True).str.strip("/ "))
    d["ved"] = d.P / (d.v * d.hatch * d.layer)
    return d


def link_twin_papers(raw, min_shared):
    """Union papers that republish the same specimens (>= min_shared identical records)
    or the same design (>= min_shared identical process settings)."""
    parent = {p: p for p in raw.paper.unique()}

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a
    pairs = []
    for key, kind in ((DEDUP_KEY, "records"), (SETTING, "settings")):
        u = raw[key + ["paper"]].drop_duplicates()
        m = u.merge(u, on=key)
        m = m[m.paper_x < m.paper_y].groupby(["paper_x", "paper_y"]).size()
        for (a, b), n in m.items():
            if n >= min_shared:
                pairs.append({"paper_a": a, "paper_b": b, "shared": kind, "n": int(n)})
                parent[find(b)] = find(a)
    return raw.paper.map(find), pd.DataFrame(pairs)


def build():
    raw = load_raw()
    group, twins = link_twin_papers(raw, CFG["twin_min_shared_settings"])
    raw["group"] = group
    dup = raw.duplicated(DEDUP_KEY, keep="first")
    first = raw.groupby(DEDUP_KEY)["paper"].transform("first")
    dedup = {"removed": int(dup.sum()), "cross_paper": int((dup & (first != raw.paper)).sum()),
             "within_paper": int((dup & (first == raw.paper)).sum())}
    d = raw[~dup].reset_index(drop=True)
    d["defect"] = (d.rd < TAU).astype(int)
    d["critical"] = (d.rd < TAU_C).astype(int)
    # The split of the Phase 2 draft is reproduced exactly (same seed, same strings) ...
    bins = pd.cut(d.rd, [-1, 90, 95, 99, 101], labels=False)
    folds = list(StratifiedGroupKFold(CFG["split_folds"], shuffle=True,
                 random_state=CFG["split_seed"]).split(d, bins, d.doi))
    d["split"] = "dev"
    d.loc[folds[CFG["split_test_fold"]][1], "split"] = "test"
    d["split_draft"] = d["split"]
    # ... then repaired: a twin group that straddles the boundary is moved wholly to dev.
    straddle = d.groupby("group").split.transform("nunique") > 1
    d.loc[straddle, "split"] = "dev"
    return raw, d, twins, dedup


def load(split=None):
    d = pd.read_csv(ROOT / "data" / "processed.csv")
    return d if split is None else d[d.split == split].reset_index(drop=True)
