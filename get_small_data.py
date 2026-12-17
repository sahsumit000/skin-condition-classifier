from pathlib import Path
from medmnist import DermaMNIST

for split, folder in [("train", "train"), ("val", "val"), ("test", "test")]:
    ds = DermaMNIST(split=split, download=True, size=64)
    count = {}
    for i in range(len(ds)):
        image, label = ds[i]
        key = str(int(label[0]))
        count[key] = count.get(key, 0) + 1
        if count[key] > 100:
            continue
        dest = Path("data") / folder / ds.info["label"][key]
        dest.mkdir(parents=True, exist_ok=True)
        image.save(dest / f"{i}.png")
    print(split, "done")
