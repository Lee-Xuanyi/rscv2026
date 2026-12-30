"""Run from the unpacked kit. Use --target only with a verified DPU target."""
import argparse, sys, shutil, hashlib, json
from pathlib import Path
root = Path(__file__).resolve().parent
arg = argparse.ArgumentParser()
arg.add_argument('--target', help='Confirmed DPU fingerprint or Vitis AI target name')
arg.add_argument('--files-only', action='store_true')
opt = arg.parse_args()
for line in (root/'SHA256SUMS').read_text().splitlines():
    expected, path = line.split('  ', 1)
    if hashlib.sha256((root/path).read_bytes()).hexdigest() != expected:
        sys.exit('File mismatch: '+path)
files = (root/'calibration.txt').read_text().splitlines()
assert len(files)==len(set(files))==201
assert all(f.startswith('dataset/train/images/') and (root/f).is_file() for f in files)
print('Files OK. Calibration: 201 train images. Python:',sys.version)
print('Compiler:', shutil.which('vai_c_xir'))
if opt.files_only:
    sys.exit(0)
try:
    import numpy as np
    import torch
    from raw_model import Coins
except ImportError as err:
    sys.exit(str(err)+' | Activate vitis-ai-pytorch first.')
print('PyTorch:', torch.__version__)
model = Coins().eval()
with np.load(str(root/'model/fused.npz'),allow_pickle=False) as data:
    model.load_state_dict({k:torch.from_numpy(data[k]) for k in data},strict=True)
with np.load(str(root/'model/reference.npz'),allow_pickle=False) as ref:
    x = torch.from_numpy(ref['inp'])
    with torch.no_grad():
        outputs = model(x)
    assert len(outputs)==6
    for i,out in enumerate(outputs):
        expected = ref['out'+str(i)]
        assert tuple(out.shape)==expected.shape
        diff = np.abs(out.numpy()-expected)
        print('Head',i,tuple(out.shape),'max absolute difference',diff.max())
        if not np.isfinite(diff).all() or diff.max()>0.01:
            sys.exit('Reference mismatch. Stop before quantization.')
print('Float smoke test passed (one image, raw logits only).')
try:
    from pytorch_nndct.apis import Inspector
except ImportError as err:
    sys.exit('Vitis AI Inspector not available: '+str(err))
print('Inspector import OK')
if opt.target:
    Inspector(opt.target).inspect(model,x,device=torch.device('cpu'))
else:
    print('No DPU selected. Inspection skipped.')
