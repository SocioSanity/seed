import torch,sys
c=torch.load(r"D:\seed_v2\eng1\archive\latest_step7500.pt.crash1",map_location="cpu",weights_only=False)
b=torch.load(r"D:\seed_v2\eng1\archive\best_ce_step8750.pt.crash1",map_location="cpu",weights_only=False)
print(c.keys()); print(b.keys())
print({k:(v if k!="hist" else v[-3:]) for k,v in c["S"].items()})
print(b["step"],b["metrics"]["shape"],b["structure"]==c["structure"] if "structure" in b else None, b["structure"], c["structure"])
