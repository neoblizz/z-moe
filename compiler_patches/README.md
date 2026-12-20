# A patch for the LLVM spiller defect that two builds of this kernel hit

`inline-spiller-partial-sibling-spill.patch` changes one file of LLVM, `lib/CodeGen/InlineSpiller.cpp`, by 81 added and
5 removed lines, and carries a lit test. It applies to the LLVM that FlyDSL pins: llvm-project `e2ce52c885` with the
eight patches of FlyDSL's `thirdparty/llvm-extensions`. `llvm-build-info.entry.json` is the patch's entry for FlyDSL's
list of patches, and `tests/` holds the lit test as a file of its own.

Every number in this repository was measured with the unpatched compiler. The patch changes the instructions of every
compute kernel, so times and ISA hashes from the two compilers do not compare. You do not need the patch to run the
kernel. With either compiler the miscompile detector reads the final ISA of every build before its first launch, and a
build it flags is not launched (`zmoe/kernel/checks/guard.py`).

## The defect

A spilled scalar register can come back with lanes that were never stored. The upstream reports are
llvm/llvm-project#225054 and ROCm/FlyDSL#1344; both were open when this was written.

The register allocator splits one wide virtual register into several, called siblings. All siblings share one stack
slot, and a spill stores the whole register. With sub-register liveness the splitter copies only the lanes (the 32-bit
sub-registers) that are live in the register it splits, so a sibling can hold a part of the original value:

```
undef %new.sub0_sub1:sgpr_128 = lr-split COPY %sib.sub0_sub1      ; sub2 and sub3 of %new are undefined
```

Three places in `InlineSpiller.cpp` treat such a sibling as if it held the whole value:

1. `spillAroundUses` and `insertSpill`: the spill behind that copy stores all four lanes into the shared slot, and the
   store is handed to the spill-hoisting helper as a spill of the original value.
2. `HoistSpillHelper::rmRedundantSpills` runs at the end of the allocation. It keeps the earliest spill of a value in a
   block and deletes the others. If the earliest is the partial one, the full spill is deleted.
3. `hoistSpillInsideBB` moves the spill of a sibling to the definition of its copy source and stores that source whole,
   even if the source holds only some lanes. `HoistSpillHelper::isSpillCandBB` picks any live sibling as the source of
   a hoisted spill.

## How it showed

Two builds of the kernel with optional features switched on faulted on the device. LLVM merges the loads of kernel
arguments into wide scalar registers, two to eight arguments in one. In the first build the register that held the
address of the flags and the address of the output y was split, and one sibling kept `sub0_sub1` only. The allocator
put a whole-register store of that sibling in front of the correct store of its source and then deleted the correct
one as redundant (place 2 above). After that, 23 reloads read `sub2` and `sub3`, the address of y, from a slot that
never got them. The second build lost a lane in the same way. The function in the lit test is the upstream reproducer
of place 3: a buffer resource that lives across a loop is overwritten in its slot by the spill of a sibling that holds
only `sub3`.

We worked around the two faults in the source before we had the patch. `ZMoeConfig.arg_gap` puts an unused 8-byte
argument behind every argument of the compute kernel, so no two argument loads are adjacent and LLVM cannot merge them.
The results are the same bit for bit. The property `ZMoeConfig.GAP` says which builds have the gaps: those with a
half-size slab, the fast variant among them, and those with one of six other optional features. The seven default
builds (MXFP4 weights at 16, 32, 64 and 128 rows, bf16 weights at 16, 32 and 64) have none and pass the detector at
the pinned FlyDSL and LLVM. Any build outside those seven, and any build made by another compiler, is unchecked until
the detector has read it, which is why the guard runs by default.

## The fix

- A spill behind a definition that leaves live lanes of the original value unheld: the slot is reloaded in front of
  the definition, and the definition updates the reloaded register (its `undef` flag is dropped), so the store writes
  the other lanes back unchanged. The definition is not folded into a store, and the store is not registered with the
  hoisting helper, because it is not a spill of the whole value.
- `hoistSpillInsideBB` refuses to move the spill to a copy source that does not hold every lane in which the original
  value is live at the store.
- `HoistSpillHelper` keeps the sub-ranges of the original interval, and `isSpillCandBB` skips a sibling that does not
  hold every live lane of the original value.

After the patch every store into the shared slot either comes from a register that holds all live lanes of the
original value or preserves the lanes it does not hold, and only stores of the first kind take part in the reasoning
about equal values. The price is one more reload (four `v_readlane` for a 128-bit scalar register) per spilled partial
definition: typically 1 to 9 more reloads on 118 to 441 in a compute kernel, and 285 more in one build without
argument gaps. The extra register also moves the assignment of the scalar registers, which is why the instructions of
every compute kernel change. The plan kernels come out byte for byte the same.

## How to apply it

FlyDSL builds its LLVM from the pin and a list of patches, so the patch goes in as one more member of that list.

```
# 1. the patch and its entry
cp compiler_patches/inline-spiller-partial-sibling-spill.patch <FlyDSL>/thirdparty/llvm-extensions/
#    append the object in compiler_patches/llvm-build-info.entry.json to upstream.required_patches
#    in <FlyDSL>/thirdparty/llvm-build-info.json (last in the list)
# 2. build LLVM and FlyDSL with FlyDSL's own scripts, into a new prefix
cd <FlyDSL>
LLVM_INSTALL_DIR=<prefix> bash scripts/build_llvm.sh
MLIR_PATH=<prefix> bash scripts/build.sh
# 3. give the patched build its own kernel cache
export FLYDSL_RUNTIME_CACHE_DIR=<a new directory>
```

We did not check whether FlyDSL's cache key tells the two compilers apart, hence step 3.

## How to check it

The lit test passes with the patched LLVM and fails with the unpatched one:

```
<prefix>/bin/llc -mtriple=amdgpu9.50-amd-amdhsa -verify-machineinstrs -stop-after=greedy -o repro.mir \
    compiler_patches/tests/inline-spiller-partial-sibling-spill.ll
<prefix>/bin/FileCheck compiler_patches/tests/inline-spiller-partial-sibling-spill.ll < repro.mir
```

`zmoe/kernel/checks/lanecheck.py` reads the same machine IR and reports every use of a lane that some path did not
define. It exits with status 1 on the output of the unpatched compiler and with 0 on the patched one:

```
python -m zmoe.kernel.checks.lanecheck repro.mir
```

`zmoe/kernel/checks/halfcopy.py` is the detector that the guard runs on the final ISA. The lane check sees more: on two
compilers that had only a part of this patch the detector confirmed nothing, and the lane check found 7 and 16 uses of
a lost lane.

## What we tested, and what we did not

We tested the patched compiler on the first system, with the kernel as it was on day 4. The test suite of that day
passed (4,136 passed, 94 skipped, 0 failed), and every compute kernel was read by the detector before its first launch:
267 configurations, none flagged. The default build gave the same output bits in 94 of 94 reference calls. The build
that had faulted ran and stayed inside the tolerance. The detector and the lane check found nothing in 43 builds, the
builds with optional features compiled without argument gaps among them.

We did not run LLVM's own lit suite against the patch. The change to `isSpillCandBB` has no reproducer of ours. We did
not submit the patch upstream; the issue links other proposed fixes, among them stores masked by lane, which is a
different design from ours. Read it as a fix that was tested on this kernel.

## License of this folder

The patch changes LLVM's `InlineSpiller.cpp` and carries lines of it as context, and the function of the lit test is
the reproducer of llvm/llvm-project#225054 as it was reduced for llvm/llvm-project pull request 238213. Both files
are therefore offered under LLVM's terms, the Apache License 2.0 with LLVM Exceptions, and not under the MIT
License of the rest of this repository ([THIRD-PARTY-NOTICES.md](../THIRD-PARTY-NOTICES.md)).
