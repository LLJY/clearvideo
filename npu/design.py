#!/usr/bin/env python3
"""ClearVideo's resident NPU design: one xclbin holding both networks, each network one or more runtime-sequence entries.

Layout:

* One xclbin compiled for the whole 8-column partition (`from_name("npu2", n_cols=None)`), loaded once per process
  into one `xrt::hw_context` and never swapped. Each network owns whole columns, every tile in them (cores in rows
  2-5, the memtile in row 1, the shim tile in row 0) and nothing outside them:
      backbone (ResNet-18, `npu/resnet18.py`)  columns 0-4   20 cores, 5 memtiles, 10 shim MM2S / 10 S2MM channels
      YuNet    (`npu/yunet.py`)                columns 5-7   12 cores, 3 memtiles,  6 shim MM2S /  6 S2MM channels
  So the two networks never share a lock, buffer, DMA channel or core, and either can run while the other is idle.
* Each network is one or more runtime-sequence entries of the same Program (IRON `Program(device, [entries...], ...)`),
  each compiled to its own instruction stream. The host runs an entry by passing that stream to the one kernel; one
  dispatch is one entry. The backbone is two entries, backbone_a (stem to layer 2) and backbone_b (layer 3 to the
  pool), dispatched back to back, so no single dispatch holds the array for the whole network and another context
  (ClearVoice, HIGH priority) can run between them; YuNet is one, yunet. Every entry takes the same argument list:
  the backbone's buffers first, then YuNet's:
      backbone: X (RGBX rows), W (backbone.weights), S (DDR scratch: activations between layers + the features)
      yunet:    in (the 640x360 stretched gray, 230,400 B), out (the int16 heads, 134,400 B); its weights are core
                memory initial values, so it has no weights argument
  An entry touches only its own arguments; the host binds every argument of a run (the other network's BOs too).

Composition interface. A network is built by a function of the columns it may use, returning `Parts`:

    def build(cols: tuple[int, ...]) -> design.Parts          # resnet18.build((0, 1, 2, 3, 4)), yunet.build((5, 6, 7))

    Parts.name       the network's name ("backbone" | "yunet"); also its instruction-stream file name when it is one entry
    Parts.workers    every Worker, each pinned with `tile=Tile(c, r)` (c in cols, r in 2..5)
    Parts.arg_types  its runtime buffers, in order, as 1-D int8 ndarray types (`np.ndarray[(n,), np.dtype[np.int8]]`;
                     memref.view only accepts i8, so every buffer and fifo element type is int8)
    Parts.handles    the runtime ends of its ObjectFifos (any nesting of lists), each pinned to a shim tile of its own
                     columns: `fifo.prod(tile=Tile(c, 0))` for fills, `fifo.cons(tile=Tile(c, 0))` for drains;
                     memtile links (`split`/`join`/`forward`) get `tile=Tile(c, 1)`
    Parts.sequence   sequence(bufs, handles): issues one dispatch's transfers; `bufs` are its own runtime buffers in
                     `arg_types` order, `handles` is `Parts.handles` as given. Rules (npu-notes.md): one TaskGroup per
                     phase whose fills and drains are awaited, `finish()` before a phase reads what the previous one
                     drained; fills issued round-robin across fifos so no shim queue blocks the command processor
    Parts.entries    instead of `sequence`: {entry name: sequence} for a network dispatched in several steps, in
                     dispatch order (the backbone: backbone_a, backbone_b). Every dispatch must be self-contained:
                     another context's dispatch in between reloads the array, restarting every core program from its
                     start (and the fifos' state), so a core program must not resume mid-network across dispatches.
                     The backbone's cores read the op range of each dispatch from a control object at its start
    Parts.key        a digest of every value the generator captures that is not in a source file (calibrated shifts,
                     weight layouts, schedules): IRON's own cache cannot see them, so builds are keyed by it
    Parts.sources    the kernel sources it compiles (they key the build too)

  Kernel symbols carry the network's prefix (`rn_` backbone, `yn_` YuNet), so the two sets of objects link into one
  design without clashes. Nothing may rely on core data memory surviving between dispatches beyond what the xclbin
  loads (program memory and `Buffer(initial_value=...)`, which the driver reloads when it resumes the context after
  autosuspend): anything a dispatch writes and a later dispatch reads lives in a DDR argument.

`compose(parts)` builds the Program; `export(out_dir)` compiles it and writes the installable artifacts:
    clearvideo.xclbin, <entry>.insts (backbone_a, backbone_b, yunet), backbone.weights, cvv_layout.h (the shim's
    sizes, offsets and scales)
`build-npu.sh` adds svdlut_heads.bin (npu/export_heads.py) and the artifact hash over all of them, which the shim
compiles in and checks at open.

    . ~/.cache/clearvoice/npu/iron_env.sh
    python npu/design.py --export <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BUILD = Path.home() / ".cache/clearvideo/npu-build/design"
BACKBONE_COLS = (0, 1, 2, 3, 4)
YUNET_COLS = (5, 6, 7)


@dataclass
class Parts:
    """One network's share of the resident design (see the module docstring)."""

    name: str
    workers: list
    arg_types: list
    handles: list
    sequence: Callable[[list, list], None] | None
    key: str
    sources: list[Path] = field(default_factory=list)
    layout: dict[str, int] = field(default_factory=dict)   # constants the host shim needs (cvv_layout.h)
    entries: dict[str, Callable[[list, list], None]] = field(default_factory=dict)

    def runs(self) -> dict[str, Callable[[list, list], None]]:
        """Entry name -> sequence, in dispatch order."""
        return self.entries or {self.name: self.sequence}


def compose(parts: list[Parts]):
    """The Program: every network's workers, one runtime entry per network over the shared argument list."""
    import aie.iron as iron
    from aie.iron import Program, Runtime

    types = [t for p in parts for t in p.arg_types]
    entries, first = [], 0
    for p in parts:
        n = len(p.arg_types)
        for name, sequence in p.runs().items():

            def seq(*args, sequence=sequence, first=first, n=n):
                sequence(list(args[first:first + n]), args[len(types)])

            entries.append(Runtime(seq, [*types, p.handles], name=name))
        first += n
    return Program(iron.get_current_device(), entries, workers=[w for p in parts for w in p.workers])


def build_parts() -> list[Parts]:
    import resnet18
    import yunet

    return [resnet18.build(BACKBONE_COLS), yunet.build(YUNET_COLS)]


def compile_parts(parts: list[Parts], tag: str) -> Path:
    """Compile the composed design into BUILD/<tag>-<key>/ (reused while the key and the sources are unchanged).
    Returns that directory, holding final.xclbin and insts_<entry>.bin per entry."""
    import aie.iron as iron
    import aie.utils.compile.jit.compilabledesign as cd
    from aie.iron.device import from_name

    h = hashlib.sha256()
    for p in parts:
        h.update(p.name.encode() + p.key.encode())
        for s in sorted(set(p.sources)) + [HERE / "design.py"]:
            h.update(s.read_bytes())
    out = BUILD / f"{tag}-{h.hexdigest()[:16]}"
    done = out / "done"
    if done.exists():
        return out
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    iron.set_current_device(from_name("npu2", n_cols=None))
    # IRON compiles into <NPU_CACHE_HOME>/<hash of the generator's bytecode>; captured values are not in that hash,
    # so every build gets a cache home of its own (no stale objects from a design that differs only in them).
    cd.NPU_CACHE_HOME = out / "cache"
    design = cd.CompilableDesign(lambda: compose(parts).resolve_program(), use_cache=False)
    xclbin, insts = design.compile()
    kdir = Path(xclbin).parent
    shutil.copyfile(xclbin, out / "final.xclbin")
    names = [e for p in parts for e in p.runs()]
    if len(names) == 1:
        shutil.copyfile(insts, out / f"insts_{names[0]}.bin")
    else:
        for e in names:
            (src,) = kdir.glob(f"insts_*_{e}.bin")
            shutil.copyfile(src, out / f"insts_{e}.bin")
    done.write_text("")
    return out


def export(out_dir: Path) -> None:
    """Write the install artifacts (all but svdlut_heads.bin and the shim) into out_dir."""
    import resnet18

    out_dir.mkdir(parents=True, exist_ok=True)
    parts = build_parts()
    built = compile_parts(parts, "resident")
    shutil.copyfile(built / "final.xclbin", out_dir / "clearvideo.xclbin")
    for e in [e for p in parts for e in p.runs()]:
        shutil.copyfile(built / f"insts_{e}.bin", out_dir / f"{e}.insts")
    (out_dir / "backbone.weights").write_bytes(resnet18.weights_blob().tobytes())
    lines = ["// Generated by npu/design.py --export; matches clearvideo.xclbin and backbone.weights.", "#pragma once",
             "#include <cstddef>", "#include <cstdint>", "namespace cvv {"]
    for p in parts:
        for k, v in p.layout.items():
            lines.append(f"constexpr {'float' if isinstance(v, float) else 'size_t'} {k} = {v!r}{'f' if isinstance(v, float) else ''};")
    lines.append("}  // namespace cvv")
    (out_dir / "cvv_layout.h").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, required=True, help="output directory")
    a = ap.parse_args()
    export(a.export)


if __name__ == "__main__":
    main()
