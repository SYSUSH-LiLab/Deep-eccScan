#!/usr/bin/env python3
"""Shared utility functions for the Deep-eccScan pipeline.

Centralizes functions that were previously duplicated across
Deep_eccScan.py, get_SR_eccDNA_bed.py, bed2image.py, and predict.py,
so that behavior and bug fixes stay consistent in a single place.
"""

import os
import re


def get_peak_memory():
    """Get peak memory usage of the current process in MB.

    Returns:
        float: Peak memory usage in megabytes (0.0 if psutil is unavailable).
    """
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024  # Convert to MB
    except ImportError:
        print("Warning: psutil not installed, memory tracking disabled")
        return 0.0


def is_hard_clipped(read):
    """Return True if the read's CIGAR string contains a hard clip (H).

    Args:
        read (pysam.AlignedSegment): SAM/BAM read object.

    Returns:
        bool: True if any CIGAR operation is hard clipping.
    """
    if read.cigartuples is None:
        return False
    for operation, length in read.cigartuples:
        if operation == 5:  # 5 corresponds to H (hard clip) in pysam
            return True
    return False


def is_soft_clipped(read):
    """Return True if the read's CIGAR string contains a soft clip (S).

    Args:
        read (pysam.AlignedSegment): SAM/BAM read object.

    Returns:
        bool: True if any CIGAR operation is soft clipping.
    """
    if read.cigartuples is None:
        return False
    for operation, length in read.cigartuples:
        if operation == 4:  # 4 corresponds to S (soft clip) in pysam
            return True
    return False


def analyze_cigar_complementarity(primary_cigar, primary_strand, sa_cigar, sa_strand, max_mismatch=10):
    """Analyze CIGAR string complementarity between primary and supplementary alignments.

    Args:
        primary_cigar (str): CIGAR string of the primary alignment.
        primary_strand (str): Strand of the primary alignment ('+' or '-').
        sa_cigar (str): CIGAR string of the supplementary alignment.
        sa_strand (str): Strand of the supplementary alignment ('+' or '-').
        max_mismatch (int): Maximum allowed mismatch between complementary regions.

    Returns:
        tuple: (pattern_name, sa_match_length, primary_match_length, total_mismatch).
               Returns ("No_complementary_pattern", 0, 0, 0) if no valid pattern found.
    """
    same_strand = (primary_strand == sa_strand)

    def get_mismatch(v1, v2):
        """Calculate absolute difference between two values."""
        return abs(v1 - v2)

    # Parse CIGAR operation sequences
    primary_ops = re.findall(r'(\d+)([A-Z])', primary_cigar) if primary_cigar else []
    sa_ops = re.findall(r'(\d+)([A-Z])', sa_cigar) if sa_cigar else []

    if not primary_ops or not sa_ops:
        return "Invalid_CIGAR", 0, 0, 0

    # Define complementary CIGAR patterns
    patterns = [
        # Pattern 1: S/H...M ↔ M...S (same strand)
        {
            'condition': lambda: (same_strand and
                                 len(primary_ops) >= 2 and len(sa_ops) >= 2 and
                                 primary_ops[0][1] in ['H', 'S'] and primary_ops[-1][1] == 'M' and
                                 sa_ops[0][1] == 'M' and sa_ops[-1][1] == 'S'),
            'pattern': "S...M ↔ M...S (same strand)",
            'length': int(sa_ops[0][0]),
            'primary_len': int(primary_ops[-1][0]),
            'mismatch': lambda: get_mismatch(int(primary_ops[0][0]), int(sa_ops[0][0])) +
                               get_mismatch(int(primary_ops[-1][0]), int(sa_ops[-1][0]))
        },
        # Pattern 2: M...S/H ↔ S...M (same strand)
        {
            'condition': lambda: (same_strand and
                                 len(primary_ops) >= 2 and len(sa_ops) >= 2 and
                                 primary_ops[0][1] == 'M' and primary_ops[-1][1] in ['H', 'S'] and
                                 sa_ops[0][1] == 'S' and sa_ops[-1][1] == 'M'),
            'pattern': "M...S ↔ S...M (same strand)",
            'length': int(sa_ops[-1][0]),
            'primary_len': int(primary_ops[0][0]),
            'mismatch': lambda: get_mismatch(int(primary_ops[0][0]), int(sa_ops[0][0])) +
                               get_mismatch(int(primary_ops[-1][0]), int(sa_ops[-1][0]))
        },
        # Pattern 3: S/H...M ↔ S...M (opposite strands)
        {
            'condition': lambda: (not same_strand and
                                 len(primary_ops) >= 2 and len(sa_ops) >= 2 and
                                 primary_ops[0][1] in ['H', 'S'] and primary_ops[-1][1] == 'M' and
                                 sa_ops[0][1] == 'S' and sa_ops[-1][1] == 'M'),
            'pattern': "S...M ↔ S...M (opposite strand)",
            'length': int(sa_ops[-1][0]),
            'primary_len': int(primary_ops[-1][0]),
            'mismatch': lambda: get_mismatch(int(primary_ops[0][0]), int(sa_ops[-1][0])) +
                               get_mismatch(int(primary_ops[-1][0]), int(sa_ops[0][0]))
        },
        # Pattern 4: M...S/H ↔ M...S (opposite strands)
        {
            'condition': lambda: (not same_strand and
                                 len(primary_ops) >= 2 and len(sa_ops) >= 2 and
                                 primary_ops[0][1] == 'M' and primary_ops[-1][1] in ['H', 'S'] and
                                 sa_ops[0][1] == 'M' and sa_ops[-1][1] == 'S'),
            'pattern': "M...S ↔ M...S (opposite strand)",
            'length': int(sa_ops[0][0]),
            'primary_len': int(primary_ops[0][0]),
            'mismatch': lambda: get_mismatch(int(primary_ops[0][0]), int(sa_ops[-1][0])) +
                               get_mismatch(int(primary_ops[-1][0]), int(sa_ops[0][0]))
        }
    ]

    # Check each pattern
    for pattern in patterns:
        if pattern['condition']():
            total_mismatch = pattern['mismatch']()
            if total_mismatch <= max_mismatch:
                return pattern['pattern'], pattern['length'], pattern['primary_len'], total_mismatch

    return "No_complementary_pattern", 0, 0, 0
