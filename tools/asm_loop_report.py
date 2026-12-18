"""Purpose: read a gfx1201 assembly file and report, per kernel, the registers, the spill bytes and the instruction mix of its hot loop (the smallest loop that holds every instruction matching --marker), so kernel variants can be compared without the card.
Inputs: one or more AMDGPU assembly files (hipcc --cuda-device-only -S, or Triton's compiled kernel .asm["amdgcn"] written to a file); --marker, a regular expression for the hot loop's characteristic instruction (default v_dot4|v_wmma); --weights, weights one loop iteration of one wave handles, to print counts per weight.
Outputs: one line per kernel on stdout: vector registers, scratch bytes per lane, loop instructions without dependency hints (s_wait_alu, s_delay_alu, s_nop), and vector, scalar, memory, shared-memory and marker counts.
Notes: counts are static; a kernel without a loop around the marker is reported as such.
"""
import argparse
import re


def kernels(text: str):
    for name in re.findall(r"\.type\s+(\S+),@function", text):
        start = text.find(f"\n{name}:")
        end = text.find(".Lfunc_end", start)
        if start < 0 or end < 0:
            continue
        kd = re.search(rf"\.amdhsa_kernel {re.escape(name)}(.*?)\.end_amdhsa_kernel", text, re.S)
        meta = {}
        if kd:
            for key in ("next_free_vgpr", "private_segment_fixed_size"):
                m = re.search(rf"\.amdhsa_{key}\s+(\d+)", kd.group(1))
                meta[key] = int(m.group(1)) if m else None
        yield name, text[start:end].splitlines(), meta


def hot_loop(body: list[str], marker: str):
    hits = [i for i, line in enumerate(body) if re.search(marker, line)]
    if not hits:
        return None
    labels, regions = {}, []
    for i, line in enumerate(body):
        m = re.match(r"^(\.LBB\d+_\d+):", line)
        if m:
            labels[m.group(1)] = i
        m = re.match(r"^\s+s_(?:cbranch_\w+|branch)\s+(\.LBB\d+_\d+)", line)
        if m and m.group(1) in labels and labels[m.group(1)] < i:
            regions.append((labels[m.group(1)], i))
    inside = [(a, b) for a, b in regions if a <= hits[0] and b >= hits[-1]]
    if not inside:
        return None
    a, b = min(inside, key=lambda t: t[1] - t[0])
    return [re.match(r"^\s+([a-z0-9_]+)", x).group(1) for x in body[a:b + 1] if re.match(r"^\s+[a-z]", x)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--marker", default=r"v_dot4|v_wmma")
    ap.add_argument("--weights", type=float, default=0, help="weights per loop iteration of one wave, for per-weight counts")
    args = ap.parse_args()
    for path in args.files:
        text = open(path).read()
        for name, body, meta in kernels(text):
            ops = hot_loop(body, args.marker)
            head = f"{path.split('/')[-1]} {name[:60]} vgpr={meta.get('next_free_vgpr')} scratch={meta.get('private_segment_fixed_size')}"
            if ops is None:
                print(head, "no loop around the marker")
                continue
            real = [o for o in ops if o not in ("s_wait_alu", "s_delay_alu", "s_nop")]
            counts = {"instr": len(real), "hints": len(ops) - len(real), "valu": sum(o.startswith("v_") for o in real),
                      "salu": sum(o.startswith("s_") for o in real), "vmem": sum(o.startswith(("global_", "buffer_")) for o in real),
                      "lds": sum(o.startswith("ds_") for o in real), "marker": sum(bool(re.match(args.marker, o)) for o in real),
                      "scratch_ops": sum(o.startswith("scratch_") for o in real)}
            if args.weights:
                counts["instr_per_weight"] = round(len(real) / args.weights, 4)
                counts["valu_per_weight"] = round(counts["valu"] / args.weights, 4)
            print(head, counts)


if __name__ == "__main__":
    main()
