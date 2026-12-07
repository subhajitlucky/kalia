import hashlib, json, subprocess, sys
from pathlib import Path
import torch
COMMIT = "9100de3579435d5a8f29ae43a8742921b1473b62"
HASHES = {'model.py': '026b06d15e92e6d8427a5414527577ec98e1b1b09f315db1f1274609ae2a1d87', 'kalia_lm.py': '56b5abf618c336222358d7af798c56dc04341f1650cbc1b9a4dd3a6b54e9b499', 'eval_reversibility.py': 'e0a9d7fc1c67ae337ba55d218951b18ded73fe8624a107e3325b5ebd1736430e', 'eval_bench.py': '58a16e13355906aafa840528394431e0ad8f55bc7e71aaae28fdbf6a6aa74c14'}
TASKS = ["arc_easy", "arc_challenge", "boolq", "hellaswag", "lambada_openai", "openbookqa", "piqa", "sciq", "winogrande"]
root = Path("/kaggle/working/kalia")
root.mkdir(parents=True, exist_ok=True)
for name, expected in HASHES.items():
    target = root / name
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(target), f"https://raw.githubusercontent.com/subhajitlucky/kalia/{COMMIT}/{name}"], check=True)
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Code hash mismatch {name}")
paths = [p for p in Path("/kaggle/input").rglob("ckpt.pt") if "kalia-n4-train-b" in p.parts and str(p).endswith("/n4out/ckpt.pt")]
if len(paths) != 1: raise SystemExit(f"expected one N4 checkpoint, found {len(paths)}")
with paths[0].open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
if digest != "b9f6dff3c3cbce534cfb54f8c3fc04b41aadd08914471d1841934f681a03ecf5": raise SystemExit("N4 hash mismatch")
if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable")
print("verified checkpoint",digest,"device",torch.cuda.get_device_name(),"torch",torch.__version__,flush=True)
subprocess.run([sys.executable,"-m","pip","install","-q","lm-eval==0.4.9","transformers<5"],check=True)
manifest={"checkpoint_sha256":digest,"code_commit":COMMIT,"code_hashes":HASHES,"torch":torch.__version__,"gpu":torch.cuda.get_device_name(),"precision":"fp32","limit":2000,"tasks":TASKS,"lm_eval":"0.4.9"}
out=Path("/kaggle/working/n4-regression");out.mkdir(exist_ok=True)
(out/"manifest.json").write_text(json.dumps(manifest,indent=2))
for task in TASKS:
    print("START TASK",task,flush=True)
    subprocess.run([sys.executable,str(root/"eval_bench.py"),"--ckpt",str(paths[0]),"--tasks",task,"--limit","2000","--device","cuda","--out",str(out/(task+".json"))],check=True,cwd=root)
    print("FINISHED TASK",task,flush=True)
print("REGRESSION COMPLETE",flush=True)
