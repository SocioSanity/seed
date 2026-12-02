import torch, csv, copy
A=r"D:\seed_v2\eng1\archive"
c=torch.load(A+r"\latest_step7500.pt.crash1",map_location="cpu",weights_only=False)
b=torch.load(A+r"\best_ce_step8750.pt.crash1",map_location="cpu",weights_only=False)
assert b["structure"]==c["structure"]
h=copy.deepcopy(c["S"]["hist"])
for r in csv.DictReader(open(A+r"\metrics.csv.crash1")):
    s=int(r["step"])
    if s>7500: h.append((s,float(r["val_ce"])))
h=sorted(set(h))
S=c["S"]; S.update(step=8750,tokens=143360000,hist=h[-200:],t_offset=279.65*60,best_ce=b["metrics"]["val_ce_ema"],best_ce_step=8750,
  best_bpb=min(S["best_bpb"],b["metrics"]["val_bpb_ema"]),best_bpb_step=8750,phase="rewarm",phase_start=8750)
c["model"]=b["model"]; c["ema"]=b["ema"]
print(S["best_ce"],S["best_bpb"],h[-8:])
torch.save(c,r"D:\seed_v2\eng1\latest_hybrid.tmp")
