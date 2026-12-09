#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from functools import cmp_to_key

import numpy as np
import pyBigWig

from geniml.utils import natural_chr_sort, read_chromosome_from_bw

from .utils import partial_output


def get_uni(file, chrom, cutoff=None):
    """For each position check if coverage is bigger than cut-off.

    If cut-off not provided, calculate value that gives maximum likelihood universe.
    Positions without coverage are never included.

    Args:
        file (str): Coverage file.
        chrom (str): Chromosome to analyse.
        cutoff (int): Base pairs with values greater than or equal to cut-off can be
            included in universe.

    Returns:
        ndarray: Vector with universes states; 0 - background, 1 - universe.
    """
    track = read_chromosome_from_bw(file, chrom)
    if cutoff is None:
        cutoff = np.sum(track) / len(track)
    # Without the second test, a chromosome with no coverage has a mean of 0, so
    # every base would pass the default cut-off and the whole chromosome would be
    # reported as one region.
    inter_pos = (track >= cutoff) & (track > 0)
    return inter_pos


def save_simple(file_out, inter_pos, chrom):
    """Save cut-off universe to a file without any processing.

    Args:
        file_out (str): Output file.
        inter_pos (ndarray): Boolean vector indicating whether each position should be
            included in universe.
        chrom (str): Chromosome to analyse.
    """
    inter_pos_uni = np.argwhere(inter_pos)
    if len(inter_pos_uni) == 0:
        return
    start = inter_pos_uni[0][0]
    with open(file_out, "a") as f:
        for i in range(1, len(inter_pos_uni)):
            if inter_pos_uni[i] - inter_pos_uni[i - 1] != 1:
                end = inter_pos_uni[i - 1][0] + 1
                f.write(f"{chrom}\t{start}\t{end}\n")
                start = inter_pos_uni[i][0]
        end = inter_pos_uni[-1][0] + 1
        f.write(f"{chrom}\t{start}\t{end}\n")


def marge_filter(file_out, inter_pos, chrom, merge_dist=100, size_flt=1000):
    """Save cut-off universe to a file with filtering region size and merging close regions.

    Args:
        file_out (str): Output file.
        inter_pos (ndarray): Boolean vector indicating whether each position should be
            included in universe.
        chrom (str): Chromosome to analyse.
        merge_dist (int): Regions closer than merge_dist will be merged into one.
        size_flt (int): Regions smaller than size_flt will not be reported.
    """
    inter_pos_uni = np.argwhere(inter_pos)
    if len(inter_pos_uni) == 0:
        return
    start = inter_pos_uni[0][0]
    with open(file_out, "a") as f:
        for i in range(1, len(inter_pos_uni)):
            if inter_pos_uni[i] - inter_pos_uni[i - 1] >= merge_dist:
                end = inter_pos_uni[i - 1][0] + 1
                if end - start >= size_flt:
                    f.write(f"{chrom}\t{start}\t{end}\n")
                start = inter_pos_uni[i][0]
        end = inter_pos_uni[-1][0] + 1
        if end - start >= size_flt:
            f.write(f"{chrom}\t{start}\t{end}\n")


def cc_universe(cove, file_out, cove_prefix="all", merge=0, filter_size=0, cutoff=None):
    """Create cut-off coverage universe based on coverage track.

    Args:
        cove (str): Path to coverage folder.
        file_out (str): Output file.
        cove_prefix (str): Prefix of the coverage file.
        merge (int): Regions closer than this value will be merged into one.
        filter_size (int): Regions smaller than this value will not be reported.
        cutoff (int): Base pairs with coverage equal to or greater than this value will
            be included in the universe.
    """
    if os.path.isfile(file_out):
        raise Exception(f"File : {file_out} exists")
    file = os.path.join(cove, f"{cove_prefix}_core.bw")
    bw_start = pyBigWig.open(file)
    chroms = bw_start.chroms()
    bw_start.close()
    chroms_key = list(chroms.keys())
    chroms_key = sorted(chroms_key, key=cmp_to_key(natural_chr_sort))
    chroms = {i: chroms[i] for i in chroms_key}
    with partial_output(file_out) as tmp_out:
        for chrom in chroms:
            if chroms[chrom] > 0:
                inter_pos = get_uni(file, chrom, cutoff)
                if merge == 0 and filter_size == 0:
                    save_simple(tmp_out, inter_pos, chrom)
                else:
                    marge_filter(tmp_out, inter_pos, chrom, merge, filter_size)
