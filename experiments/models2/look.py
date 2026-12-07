from frozen import *
import pandas as pd
from PIL import Image, ImageDraw
m = pd.read_csv(R / "my_data_v2/metadata.csv")
_, y = common.load_data()
Z = torch.load(HERE / "mega_tta.pt", weights_only=True)["up322"]["clean"]
loc = m.location_id.values
S = (Z @ Z.T).numpy()
S[loc[:, None] == loc[None]] = -9
rows = []
for l in ("new_0025", "new_0016"):
    for i in np.where(loc == l)[0][:3]:
        j = np.argsort(-S[i])[:3]
        rows.append([i, *j])
        d = common.haversine_m(np.repeat(y[i:i+1].numpy(), 3, 0), y[j].numpy())
        print(l, m.file_name[i], [(m.file_name[a], loc[a], round(float(S[i, a]), 2), f"{b:.0f}m") for a, b in zip(j, d)])
W, H = 240, 320
im = Image.new("RGB", (4 * W, len(rows) * H))
dr = ImageDraw.Draw(im)
for r, row in enumerate(rows):
    for c, i in enumerate(row):
        im.paste(Image.open(R / "my_data_v2" / m.file_name[i]).convert("RGB").resize((W, H)), (c * W, r * H))
        dr.text((c * W + 4, r * H + 4), f"{loc[i]} {m.file_name[i]}", fill="red")
im.save(HERE / "look.jpg")
for l in ("new_0025", "new_0016"):
    print(m[m.location_id == l].to_string())
