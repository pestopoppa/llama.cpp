"""CPU F32 oracle for S4 RealBifocalDrafter.block_hidden and BifocalAnchorResidual.forward."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
from gguf import GGUFReader

torch.set_num_threads(4)
torch.manual_seed(197)
weights = {t.name: torch.from_numpy(t.data.copy()).view(torch.bfloat16).float()
           for t in GGUFReader(sys.argv[1]).tensors}
adapter = weights["bifocal.anchor.k_adapter"]
projection = weights["bifocal.anchor.res_out"]
q = torch.randn(7, 16, 256)
k = torch.randn(3075, 2, 256)
v = torch.randn_like(k)


def emit(x):
    sys.stdout.buffer.write(x.contiguous().numpy().tobytes())


emit(q)
emit(k)
emit(v)
positions = torch.arange(3072)
scores = torch.einsum("ahgd,thd->ahgt", q[:4].reshape(4, 2, 8, 256), k[:3072]) / 16
scores.masked_fill_(positions > positions[-4:, None, None, None], -torch.inf)
mass = scores.softmax(-1).sum((0, 1, 2))
idx = mass[:1024].topk(496).indices.sort().values
emit(idx.int())
fk = torch.einsum("tkd,kde->tke", k[idx], adapter).repeat_interleave(8, 1)
fv = v[idx].repeat_interleave(8, 1)
for length in (2048, 3072, 3075):
    if length <= 2048:
        emit(torch.zeros(2048))
        continue
    query = q[length - 3069]
    nk = k[length - 2048:length].repeat_interleave(8, 1)
    logits = torch.einsum("hd,thd->ht", query, torch.cat([nk, fk])) / 16
    far = torch.einsum("ht,thd->hd", torch.exp(logits[:, 2048:] - logits.logsumexp(-1, keepdim=True)), fv)
    emit(projection @ far.flatten())
