"""EXL3 K4 (mcg) copies of DeepSeek-V4.1-Flash's DSpark drafter experts (research/21): the 3 mtp stages' 128 routed
experts each, from the original MXFP4 (as dsv41_quant.py), without a Hessian (no calibration data for the drafter
exists before it runs; its error only moves the acceptance rate, never the output). Written per rank as
convert_dsv41.py slices the main experts (gate / up: this rank's half of the intermediate as tile columns + svh;
down: tile rows + suh).

    python dsv41_mtp_quant.py <shards> <out_dir> [bits=4]

Out: <out>/mtp_r<k>.safetensors, "mtp.<s>.experts.<e>.{gate,up,down}.{trellis,suh,svh}". Run in the pytorch image
with exllamav3_ext (as dsv41_quant_run.sh).
"""
import os
import sys
import time

D, I, TP = 5120, 2304, 2
SRC = {"gate": "w1", "up": "w3", "down": "w2"}


def main():
    import torch
    from safetensors.torch import save_file
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import exl3_quant as xq
    from dsv41_quant import FP4, Shards
    src, out = sys.argv[1], sys.argv[2]
    bits = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    dev = "cuda"
    os.makedirs(out, exist_ok=True)
    sh = Shards(src)
    lut = torch.tensor(FP4, device=dev)
    n_stage = len({k.split(".")[1] for k in sh.index if k.startswith("mtp.") and ".experts." in k})
    n_exp = len({k.split(".")[4] for k in sh.index if k.startswith("mtp.0.ffn.experts.")})

    def fp4_weight(name):   # [N, K] fp32 from e2m1 pairs [N, K/2] + UE8M0 [N, K/32]
        u, _, shape = sh.raw(name + ".weight")
        q = torch.from_numpy(u.copy()).to(dev).view(torch.uint8).reshape(shape)
        su, _, sshape = sh.raw(name + ".scale")
        s = torch.from_numpy(su.copy()).to(dev).view(torch.uint8).reshape(sshape)
        v = torch.stack([lut[(q & 15).long()], lut[(q >> 4).long()]], -1).flatten(-2)
        return v * torch.exp2(s.float() - 127.0).repeat_interleave(32, 1)

    parts = [{} for _ in range(TP)]
    Ir = I // TP
    t0 = time.time()
    eye = {K: torch.eye(K, device=dev) for K in (D, I)}
    for s in range(n_stage):
        for e0 in range(0, n_exp, 8):
            es = list(range(e0, min(e0 + 8, n_exp)))
            W = {e: {m: fp4_weight(f"mtp.{s}.ffn.experts.{e}.{w}") for m, w in SRC.items()} for e in es}
            gu = xq.quantize_many([W[e][m] for e in es for m in ("gate", "up")], eye[D],
                                  [(40 + s) * 1000 + e for e in es for _ in (0, 1)], bits=bits)
            dn = xq.quantize_many([W[e]["down"] for e in es], eye[I], [(40 + s) * 1000 + 500 + e for e in es], bits=bits)
            res = {(e, m): gu[2 * j + (m == "up")][0] for j, e in enumerate(es) for m in ("gate", "up")}
            res.update({(e, "down"): dn[j][0] for j, e in enumerate(es)})
            for (e, m), tens in res.items():
                tr, su, sv = tens["trellis"], tens["suh"], tens["svh"]
                for r in range(TP):
                    if m == "down":   # K (inter) split
                        x = {"trellis": tr[r * Ir // 16:(r + 1) * Ir // 16], "suh": su[r * Ir:(r + 1) * Ir], "svh": sv}
                    else:             # N (inter) split
                        x = {"trellis": tr[:, r * Ir // 16:(r + 1) * Ir // 16], "suh": su, "svh": sv[r * Ir:(r + 1) * Ir]}
                    for k, v in x.items():
                        parts[r][f"mtp.{s}.experts.{e}.{m}.{k}"] = v.contiguous().clone()
            print(f"stage {s} experts {es[0]}..{es[-1]}: {time.time() - t0:.0f} s", flush=True)
    for r in range(TP):
        save_file(parts[r], f"{out}/mtp_r{r}.safetensors.tmp")
        os.replace(f"{out}/mtp_r{r}.safetensors.tmp", f"{out}/mtp_r{r}.safetensors")
    print(f"ALL_DONE mtp: {n_stage} stages x {n_exp} experts, K{bits}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
