"""Submitted MegaLoc model, minus the stops flagged in suspect_stops.csv."""
import pandas as pd
from package_mega import *
m = pd.read_csv(R / "my_data_v2/metadata.csv")
bad = pd.read_csv(HERE / "suspect_stops.csv").location_id
keep = torch.tensor(~m.location_id.isin(bad).values)
assert keep[:64].all()
_, y = common.load_data()
db = torch.load(HERE / "megaloc.pt", weights_only=True)["clean"]
print("database:", int(keep.sum()), "of", len(m), "photos; removed stops:", list(bad))
package(mega().eval(), db[keep], y[keep], "submission_megaloc_clean", 5, 0.05)
