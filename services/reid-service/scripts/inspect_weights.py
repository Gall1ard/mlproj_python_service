# inspect_weights.py — запуск: python inspect_weights.py путь/к/файлу.pt
# inspect_weights2.py
import sys, torch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
for k in ("embedding_dim", "side", "mean", "std", "epoch", "training_stage", "photos_per_epoch"):
    print(k, "=", ckpt.get(k))
sd = ckpt["model_state_dict"]
items = [(k, tuple(v.shape)) for k, v in sd.items() if hasattr(v, "shape")]
print("тензоров в model_state_dict:", len(items))
print("префиксы:", sorted({k.split(".")[0] for k, _ in items}))
for k, s in items[:4] + items[-4:]:
    print(k, s)