"""Cross-check Figures 1h and 3h using the released records."""
import pandas as pd
import numpy as np

groups = pd.read_csv("visualization/source/F1_groups.csv")
shuffle = pd.read_csv("visualization/source/F1_shuffle.csv")
for arch in ("gru", "lstm"):
    g = groups[(groups.architecture == arch)]
    ref = shuffle[(shuffle.scope == "all") & (shuffle.architecture == arch)].iloc[0]
    assert len(g) == ref.groups
    np.testing.assert_allclose(g.D_NA.mean(), ref.intact, atol=1e-9, rtol=0)
    print(arch, "duration, median shuffle, intact:", g.D.mean(), ref["median"], ref.intact)
    if arch == "lstm":
        assert ref.intact < ref["median"] < g.D.mean()

raw = pd.read_csv("data/rate-tau.tsv", sep="\t")
panel = pd.read_csv("visualization/source/F4_cells.csv")
focus = "N4_A0_T1.312_Hhomogeneous"
cells = raw[raw.multiplier == 1.2].groupby("demand_cell_id").change_sequentiality
assert len(cells) == 12 and cells.count().eq(5).all()
means = cells.mean().sort_index()
shown = panel[panel.tau == 1.2].set_index("cell").change_sequentiality.sort_index()
assert means.index.equals(shown.index)
np.testing.assert_allclose(means, shown, rtol=0, atol=1e-10)
effects = [means.mean(), means.drop(focus).mean()]
np.testing.assert_allclose(effects, [0.017945081545513237, 0.007259519785953006], rtol=0, atol=1e-10)
print("120 ms, all tasks and excluding", focus, effects)
