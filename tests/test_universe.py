"""Universe building on tiny synthetic coverage tracks.

These cover failures that are silent or leave wrong output behind: coverage sums
that overflow, chromosomes without signal, and track values that cannot be read
as whole-number counts.
"""

import os

import numpy as np
import pyBigWig
import pytest

from geniml.universe.cc_universe import cc_universe
from geniml.universe.ccf_universe import ccf_universe
from geniml.universe.hmm_universe import hmm_universe
from geniml.universe.utils import find_full
from geniml.utils import read_chromosome_from_bw

SIZE = 20_000


def write_bigwig(path, sizes, values):
    """Write a bigWig whose header lists every chromosome in ``sizes``.

    ``values`` maps a chromosome to one value per base. Runs of zero are left out,
    as coverage tools do; a chromosome missing from ``values`` gets no entries.
    """
    bw = pyBigWig.open(str(path), "w")
    bw.addHeader(list(sizes.items()))
    for chrom in sizes:
        if chrom not in values:
            continue
        track = np.asarray(values[chrom], dtype=float)
        change = np.flatnonzero(np.diff(track)) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(track)]))
        keep = track[starts] != 0
        if keep.any():
            bw.addEntries(
                [chrom] * int(keep.sum()),
                starts[keep].tolist(),
                ends=ends[keep].tolist(),
                values=track[starts][keep].tolist(),
            )
    bw.close()


def write_coverage(folder, sizes, tracks):
    """Write ``all_{start,core,end}.bw``; ``tracks`` maps chromosome to (start, core, end)."""
    os.makedirs(folder, exist_ok=True)
    for i, name in enumerate(("start", "core", "end")):
        values = {chrom: t[i] for chrom, t in tracks.items()}
        write_bigwig(os.path.join(folder, f"all_{name}.bw"), sizes, values)
    return str(folder)


def peak_tracks(size=SIZE):
    """Start, core and end coverage of a few stacks of slightly shifted peaks."""
    start, core, end = np.zeros(size), np.zeros(size), np.zeros(size)
    for locus, depth in ((2_000, 3), (6_000, 6), (9_000, 12), (15_000, 20)):
        for k in range(depth):
            s, e = locus + 3 * k, locus + 300 + 5 * k
            core[s:e] += 1
            start[s - 5 : s + 6] += 1
            end[e - 6 : e + 5] += 1
    return start, core, end


def block_tracks(core_value, size=SIZE):
    """One 6,000-base block of constant core coverage with a start and an end bump."""
    start, core, end = np.zeros(size), np.zeros(size), np.zeros(size)
    start[5_000:5_011] = 5
    core[5_000:11_001] = core_value
    end[10_990:11_001] = 5
    return start, core, end


def read_lines(path):
    with open(path) as f:
        return f.readlines()


CALLERS = {
    "hmm": lambda cove, out: hmm_universe(cove, out),
    "hmm_raw": lambda cove, out: hmm_universe(cove, out, normalize=False),
    "ccf": lambda cove, out: ccf_universe(cove, out),
    "cc_default_cutoff": lambda cove, out: cc_universe(cove, out),
    "cc_cutoff": lambda cove, out: cc_universe(cove, out, cutoff=2),
    "cc_cutoff_merge_filter": lambda cove, out: cc_universe(
        cove, out, cutoff=2, merge=50, filter_size=10
    ),
}


@pytest.mark.parametrize("core_value", [255, 256, 257, 512])
def test_find_full_does_not_overflow(core_value):
    seq = np.stack(block_tracks(core_value), axis=1).astype(np.uint16)
    assert find_full(seq) == ([4_500], [11_500])


def test_hmm_keeps_region_with_core_of_256(tmp_path):
    lines = {}
    for core_value in (255, 256):
        cove = write_coverage(
            tmp_path / str(core_value), {"chr1": SIZE}, {"chr1": block_tracks(core_value)}
        )
        out = tmp_path / f"hmm_{core_value}.bed"
        hmm_universe(cove, str(out), normalize=False)
        lines[core_value] = read_lines(out)
    assert lines[255] == ["chr1\t4999\t11002\tuniverse\t0\t.\t5000\t11001\t0,0,255\n"]
    assert lines[256] == lines[255]


@pytest.mark.parametrize("caller", CALLERS.values(), ids=CALLERS.keys())
def test_chromosome_without_signal(tmp_path, caller):
    signal = peak_tracks()
    # chr1 is in the header but has no entries, and it is processed first.
    both = write_coverage(tmp_path / "both", {"chr1": SIZE, "chr2": SIZE}, {"chr2": signal})
    only = write_coverage(tmp_path / "only", {"chr2": SIZE}, {"chr2": signal})
    caller(both, str(tmp_path / "both.bed"))
    caller(only, str(tmp_path / "only.bed"))
    expected = read_lines(tmp_path / "only.bed")
    assert expected
    assert read_lines(tmp_path / "both.bed") == expected


@pytest.mark.parametrize("name", ["hmm", "ccf", "cc_cutoff"])
def test_failed_run_leaves_no_output(tmp_path, name):
    bad = peak_tracks()
    bad[1][100] = 0.5
    cove = write_coverage(
        tmp_path / "cove", {"chr1": SIZE, "chr2": SIZE}, {"chr1": peak_tracks(), "chr2": bad}
    )
    out = tmp_path / "out.bed"
    with pytest.raises(ValueError, match="whole numbers"):
        CALLERS[name](cove, str(out))
    assert os.listdir(tmp_path) == ["cove"]


def test_read_chromosome_keeps_whole_numbers(tmp_path):
    path = tmp_path / "t.bw"
    write_bigwig(path, {"chr1": 6}, {"chr1": [0, 1, 7, 65_535, 3, 0]})
    track = read_chromosome_from_bw(str(path), "chr1")
    assert track.dtype == np.uint16
    assert track.tolist() == [0, 1, 7, 65_535, 3, 0]


@pytest.mark.parametrize("value", [0.9, 1.7, 70_000, -1])
def test_read_chromosome_rejects_values_that_are_not_counts(tmp_path, value):
    path = tmp_path / "t.bw"
    write_bigwig(path, {"chr1": 4}, {"chr1": [1, value, 2, 0]})
    with pytest.raises(ValueError, match="whole numbers"):
        read_chromosome_from_bw(str(path), "chr1")


def test_read_chromosome_missing_from_header(tmp_path):
    path = tmp_path / "t.bw"
    write_bigwig(path, {"chr1": 4}, {"chr1": [1, 1, 2, 0]})
    with pytest.raises(ValueError, match="chr2"):
        read_chromosome_from_bw(str(path), "chr2")
