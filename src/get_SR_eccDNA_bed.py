import os,sys,re,time,subprocess
import pysam
import multiprocessing as mp
from functools import partial
import psutil
from tqdm import tqdm
from argparse import ArgumentParser
from collections import defaultdict,Counter

def get_peak_memory():
    """
    Get peak memory usage of the current process in MB.
    
    Returns:
        float: Peak memory usage in megabytes
    """
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024  # Convert to MB


def is_hard_clipped(read):
    """
    Check if a read is hard-clipped by examining its CIGAR string.
    
    Args:
        read (pysam.AlignedSegment): SAM/BAM read object
        
    Returns:
        bool: True if the read is hard-clipped, False otherwise
    """
    if read.cigartuples is None:
        return False
    for operation, length in read.cigartuples:
        if operation == 5:  # 5 corresponds to H (hard clip) in pysam
            return True
    return False


def is_soft_clipped(read):
    """
    Check if a read is soft-clipped by examining its CIGAR string.
    
    Args:
        read (pysam.AlignedSegment): SAM/BAM read object
        
    Returns:
        bool: True if the read is soft-clipped, False otherwise
    """
    if read.cigartuples is None:
        return False
    for operation, length in read.cigartuples:
        if operation == 4:  # 4 corresponds to S (soft clip) in pysam
            return True
    return False


def analyze_cigar_complementarity(primary_cigar, primary_strand, sa_cigar, sa_strand, max_mismatch=20):
    """
    Analyze CIGAR string complementarity between primary and supplementary alignments.
    
    Args:
        primary_cigar (str): CIGAR string of the primary alignment
        primary_strand (str): Strand of the primary alignment ('+' or '-')
        sa_cigar (str): CIGAR string of the supplementary alignment
        sa_strand (str): Strand of the supplementary alignment ('+' or '-')
        max_mismatch (int): Maximum allowed mismatch between complementary regions
        
    Returns:
        tuple: (pattern_name, sa_match_length, primary_match_length, total_mismatch)
    """
    same_strand = (primary_strand == sa_strand)
    
    def get_mismatch(v1, v2):
        """Helper function to calculate absolute difference between two values."""
        return abs(v1 - v2)
    
    # Parse CIGAR operation sequences
    primary_ops = re.findall(r'(\d+)([A-Z])', primary_cigar) if primary_cigar else []
    sa_ops = re.findall(r'(\d+)([A-Z])', sa_cigar) if sa_cigar else []
    
    if not primary_ops or not sa_ops:
        return "Invalid_CIGAR", 0, 0, 0
    
    # Define complementary CIGAR patterns
    patterns = [
        # Pattern 1: S...M ↔ M...S (same strand)
        {
            'condition': lambda: (same_strand and 
                                 len(primary_ops) >= 2 and len(sa_ops) >= 2 and
                                 primary_ops[0][1] in ['H','S'] and primary_ops[-1][1] == 'M' and
                                 sa_ops[0][1] == 'M' and sa_ops[-1][1] == 'S'),
            'pattern': "S...M ↔ M...S (same strand)",
            'length': int(sa_ops[0][0]),
            'primary_len': int(primary_ops[-1][0]),
            'mismatch': lambda: get_mismatch(int(primary_ops[0][0]), int(sa_ops[0][0])) + 
                               get_mismatch(int(primary_ops[-1][0]), int(sa_ops[-1][0]))
        },
        # Pattern 2: M...S ↔ S...M (same strand)
        {
            'condition': lambda: (same_strand and 
                                 len(primary_ops) >= 2 and len(sa_ops) >= 2 and
                                 primary_ops[0][1] == 'M' and primary_ops[-1][1] in ['H','S'] and
                                 sa_ops[0][1] == 'S' and sa_ops[-1][1] == 'M'),
            'pattern': "M...S ↔ S...M (same strand)",
            'length': int(sa_ops[-1][0]),
            'primary_len': int(primary_ops[0][0]),
            'mismatch': lambda: get_mismatch(int(primary_ops[0][0]), int(sa_ops[0][0])) + 
                               get_mismatch(int(primary_ops[-1][0]), int(sa_ops[-1][0]))
        },
        # Pattern 3: S...M ↔ S...M (opposite strand)
        {
            'condition': lambda: (not same_strand and 
                                 len(primary_ops) >= 2 and len(sa_ops) >= 2 and
                                 primary_ops[0][1] in ['H','S'] and primary_ops[-1][1] == 'M' and
                                 sa_ops[0][1] == 'S' and sa_ops[-1][1] == 'M'),
            'pattern': "S...M ↔ S...M (opposite strand)",
            'length': int(sa_ops[-1][0]),
            'primary_len': int(primary_ops[-1][0]),
            'mismatch': lambda: get_mismatch(int(primary_ops[0][0]), int(sa_ops[-1][0])) + 
                               get_mismatch(int(primary_ops[-1][0]), int(sa_ops[0][0]))
        },
        # Pattern 4: M...S ↔ M...S (opposite strand)
        {
            'condition': lambda: (not same_strand and 
                                 len(primary_ops) >= 2 and len(sa_ops) >= 2 and
                                 primary_ops[0][1] == 'M' and primary_ops[-1][1] in ['H','S'] and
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


def process_chromosome_chunk(chromosome, bam_file, min_mapq, max_mismatch, max_size):
    """
    Process a single chromosome to extract eccDNA candidates in parallel.
    
    Args:
        chromosome (str): Chromosome name to process
        bam_file (str): Path to input BAM file
        min_mapq (int): Minimum mapping quality threshold
        max_mismatch (int): Maximum allowed mismatch for CIGAR complementarity
        max_size (int): Maximum eccDNA size in base pairs
        
    Returns:
        dict: eccDNA candidate dictionary with keys as ecc_id and values as 
              [chrom, start, end, count]
    """
    eccDNA_dict = {}
    Hard_clipped_SR_read_set = set()
    
    bam = pysam.AlignmentFile(bam_file, "rb")
    
    # Process hard-clipped reads
    for read in bam.fetch(chromosome):
        # Skip duplicate reads or reads without SA tag
        if read.is_duplicate or not read.has_tag("SA"):
            continue
        
        primary_cigar = read.cigarstring or ""
        primary_strand = '-' if read.is_reverse else '+'
        
        # Process hard-clipped reads
        if is_hard_clipped(read) and read.mapping_quality >= min_mapq:
            sa_tag = read.get_tag("SA")
            fields = sa_tag.rstrip(';').split(',')
            sa_chr = fields[0]
            sa_pos = int(fields[1])
            sa_strand = fields[2]
            sa_cigar = fields[3]
            # Check complementarity between SA and primary alignment
            if sa_chr == read.reference_name:
                pattern, sa_match, primary_match, mismatch = analyze_cigar_complementarity(
                    primary_cigar, primary_strand, sa_cigar, sa_strand, max_mismatch
                )
                if pattern != "No_complementary_pattern":
                    Hard_clipped_SR_read_set.add(read.query_name)
                    
    for read in bam.fetch(chromosome):
        # Skip duplicate reads or reads without SA tag
        if read.is_duplicate or not read.has_tag("SA"):
            continue
        
        primary_cigar = read.cigarstring or ""
        primary_strand = '-' if read.is_reverse else '+'
        
        # Process soft-clipped reads with sufficient mapping quality
        if read.mapping_quality >= min_mapq and is_soft_clipped(read):
            sa_tag = read.get_tag("SA")
            sa_alignments = sa_tag.rstrip(';').split(';')
            for alignment in sa_alignments:
                fields = alignment.split(',')
                sa_chr = fields[0]
                sa_cigar = fields[3]
                sa_strand = fields[2]
                
                if sa_chr == read.reference_name:
                    pattern, sa_match, primary_match, mismatch = analyze_cigar_complementarity(
                        primary_cigar, primary_strand, sa_cigar, sa_strand, max_mismatch
                    )
                    if pattern != "No_complementary_pattern":
                        sa_pos = int(fields[1])
                        if primary_strand == sa_strand and abs(read.reference_start - (sa_pos - 1)) < max_size:
                            if read.reference_start < (sa_pos - 1):
                                ecc_id = f"{read.reference_name}_{read.reference_start}_{sa_pos + sa_match - 1}"
                                if ecc_id in eccDNA_dict:
                                    eccDNA_dict[ecc_id][3] += 1
                                else:
                                    eccDNA_dict[ecc_id] = [read.reference_name, read.reference_start, 
                                                           sa_pos + sa_match - 1, 1]
                            else:
                                ecc_id = f"{read.reference_name}_{sa_pos - 1}_{read.reference_end}"
                                if ecc_id in eccDNA_dict:
                                    eccDNA_dict[ecc_id][3] += 1
                                else:
                                    eccDNA_dict[ecc_id] = [read.reference_name, sa_pos - 1, 
                                                           read.reference_end, 1]
        
        # Process soft-clips in hard-clipped split reads
        elif read.query_name in Hard_clipped_SR_read_set and is_soft_clipped(read):
            sa_tag = read.get_tag("SA")
            sa_alignments = sa_tag.rstrip(';').split(';')
            for alignment in sa_alignments:
                fields = alignment.split(',')
                sa_chr = fields[0]
                sa_cigar = fields[3]
                sa_strand = fields[2]
                
                if sa_chr == read.reference_name:
                    pattern, sa_match, primary_match, mismatch = analyze_cigar_complementarity(
                        primary_cigar, primary_strand, sa_cigar, sa_strand, max_mismatch
                    )
                    if pattern != "No_complementary_pattern":
                        sa_pos = int(fields[1])
                        if primary_strand == sa_strand and abs(read.reference_start - (sa_pos - 1)) < max_size:
                            if read.reference_start < (sa_pos - 1):
                                ecc_id = f"{read.reference_name}_{read.reference_start}_{sa_pos + sa_match - 1}"
                                if ecc_id in eccDNA_dict:
                                    eccDNA_dict[ecc_id][3] += 1
                                else:
                                    eccDNA_dict[ecc_id] = [read.reference_name, read.reference_start, 
                                                           sa_pos + sa_match - 1, 1]
                            else:
                                ecc_id = f"{read.reference_name}_{sa_pos - 1}_{read.reference_end}"
                                if ecc_id in eccDNA_dict:
                                    eccDNA_dict[ecc_id][3] += 1
                                else:
                                    eccDNA_dict[ecc_id] = [read.reference_name, sa_pos - 1, 
                                                           read.reference_end, 1]
        # Process reads with multiple alignments (XA tag)
        elif read.has_tag("XA"):
            sa_tag = read.get_tag("SA")
            sa_alignments = sa_tag.rstrip(';').split(';')

            # Parse all XA (alternative alignment) entries: "chr,pos,cigar,NM;..."
            xa_tag = read.get_tag("XA")
            xa_alignments = []
            for entry in xa_tag.rstrip(';').split(';'):
                if not entry:
                    continue
                xa_fields = entry.split(',')
                if len(xa_fields) < 4:
                    continue
                xa_alignments.append(xa_fields)

            for alignment in sa_alignments:
                fields = alignment.split(',')
                if len(fields) < 4:
                    continue
                sa_chr = fields[0]
                sa_pos = int(fields[1])
                sa_strand = fields[2]
                sa_cigar = fields[3]

                # Check complementarity between SA and primary alignment
                if sa_chr == read.reference_name:
                    pattern, sa_match, primary_match, mismatch = analyze_cigar_complementarity(
                        primary_cigar, primary_strand, sa_cigar, sa_strand, max_mismatch
                    )
                    if pattern != "No_complementary_pattern":
                        if primary_strand == sa_strand and abs(read.reference_start - (sa_pos - 1)) < max_size:
                            if read.reference_start < (sa_pos - 1):
                                ecc_id = f"{read.reference_name}_{read.reference_start}_{sa_pos + sa_match - 1}"
                                if ecc_id in eccDNA_dict:
                                    eccDNA_dict[ecc_id][3] += 1
                                else:
                                    eccDNA_dict[ecc_id] = [read.reference_name, read.reference_start,
                                                           sa_pos + sa_match - 1, 1]
                            else:
                                ecc_id = f"{read.reference_name}_{sa_pos - 1}_{read.reference_end}"
                                if ecc_id in eccDNA_dict:
                                    eccDNA_dict[ecc_id][3] += 1
                                else:
                                    eccDNA_dict[ecc_id] = [read.reference_name, sa_pos - 1,
                                                           read.reference_end, 1]

                # Check complementarity between SA and XA alignments
                for xa_fields in xa_alignments:
                    xa_chr = xa_fields[0]
                    xa_pos_str = xa_fields[1]
                    xa_cigar = xa_fields[2]
                    xa_strand = '-' if xa_pos_str.startswith('-') else '+'
                    try:
                        xa_pos = int(xa_pos_str.lstrip('+-'))
                    except ValueError:
                        continue

                    if xa_chr == sa_chr:
                        pattern, xa_match, sa_match, mismatch = analyze_cigar_complementarity(
                            sa_cigar, sa_strand, xa_cigar, xa_strand, max_mismatch
                        )
                        if pattern != "No_complementary_pattern":
                            if sa_strand == xa_strand and abs((sa_pos - 1) - (xa_pos - 1)) < max_size:
                                if (sa_pos - 1) < (xa_pos - 1):
                                    ecc_id = f"{sa_chr}_{sa_pos - 1}_{xa_pos + xa_match - 1}"
                                    if ecc_id in eccDNA_dict:
                                        eccDNA_dict[ecc_id][3] += 1
                                    else:
                                        eccDNA_dict[ecc_id] = [sa_chr, sa_pos - 1,
                                                               xa_pos + xa_match - 1, 1]
                                else:
                                    ecc_id = f"{sa_chr}_{xa_pos - 1}_{sa_pos + sa_match - 1}"
                                    if ecc_id in eccDNA_dict:
                                        eccDNA_dict[ecc_id][3] += 1
                                    else:
                                        eccDNA_dict[ecc_id] = [sa_chr, xa_pos - 1,
                                                               sa_pos + sa_match - 1, 1]
    bam.close()
    return eccDNA_dict


def extract_eccDNA_candidates_parallel(bam_file, min_mapq=10, max_mismatch=50, max_size=500000, num_processes=None, keep_MT=False):
    """
    Extract eccDNA candidates from BAM file using parallel processing.
    
    Args:
        bam_file (str): Path to input BAM file
        min_mapq (int): Minimum mapping quality threshold
        max_mismatch (int): Maximum allowed mismatch for CIGAR complementarity
        max_size (int): Maximum eccDNA size in base pairs
        num_processes (int, optional): Number of processes to use. Defaults to CPU count
        keepMT (bool): keep the subtype circle of mitochondrial (default: False).
        
    Returns:
        dict: Combined eccDNA candidate dictionary from all chromosomes
    """
    if num_processes is None:
        num_processes = mp.cpu_count()
    print(f"Using {num_processes} processes for parallel processing")
    
    bam = pysam.AlignmentFile(bam_file, "rb")
    chromosomes = bam.references
    bam.close()

    # Remove Mitochondrial
    mitochondrial_names = {
            "chrM", "M", "MT", "chrMT", "mitochondrion",
            "mito", "chrmt", "ChrM", "ChrMT", "chrMito",
            "mitochondria", "Mitochondria", "mitochondrial",
            "chrMitochondria", "ChrMitochondria"}
    if keep_MT == False:
        chromosomes = [c for c in chromosomes if c not in mitochondrial_names]

    # Create partial function with fixed parameters
    process_func = partial(
        process_chromosome_chunk,
        bam_file=bam_file,
        min_mapq=min_mapq,
        max_mismatch=max_mismatch,
        max_size=max_size
    )
    
    # Process chromosomes in parallel
    all_eccDNA_dict = {}
    with mp.Pool(processes=num_processes) as pool:
        results = list(tqdm(pool.imap_unordered(process_func, chromosomes), 
                           total=len(chromosomes),
                           desc="Processing chromosomes",
                           ncols=100))
    
    # Merge results from all processes
    for eccDNA_dict in results:
        for ecc_id, (chrom, start, end, count) in eccDNA_dict.items():
            if ecc_id in all_eccDNA_dict:
                all_eccDNA_dict[ecc_id][3] += count
            else:
                all_eccDNA_dict[ecc_id] = [chrom, start, end, count]
    
    return all_eccDNA_dict

def merge_and_adjust_intervals(eccDNA_dict, start_threshold=10, end_threshold=10):
    """
    Disjoint Set Union 使用并查集优化内存
    """
    if not eccDNA_dict:
        return []
    
    # 按染色体处理
    chromosomes = defaultdict(list)
    for ecc_id, (chrom, start, end, count) in eccDNA_dict.items():
        chromosomes[chrom].append((start, end, count, ecc_id))
    
    final_results = []
    
    for chrom, intervals in chromosomes.items():
        # 按起始位置排序
        intervals.sort(key=lambda x: x[0])
        n = len(intervals)
        
        # 初始化并查集
        parent = list(range(n))
        
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]  # 路径压缩
                x = parent[x]
            return x
        
        def union(x, y):
            root_x = find(x)
            root_y = find(y)
            if root_x != root_y:
                parent[root_y] = root_x
        
        # 合并区间：只比较相邻的区间（基于排序）
        for i in range(n):
            for j in range(i + 1, n):
                # 如果起始位置相差太大，后面的区间更不可能合并
                if intervals[j][0] - intervals[i][0] > start_threshold:
                    break
                
                if (abs(intervals[i][0] - intervals[j][0]) <= start_threshold and
                    abs(intervals[i][1] - intervals[j][1]) <= end_threshold):
                    union(i, j)
        
        # 收集并查集的结果
        groups = defaultdict(list)
        for i in range(n):
            root = find(i)
            groups[root].append(intervals[i])
        
        # 处理每个组
        for group_intervals in groups.values():
            # 计算合并后的边界和统计
            starts = [interval[0] for interval in group_intervals]
            ends = [interval[1] for interval in group_intervals]
            
            merged_start = min(starts)
            merged_end = max(ends)
            
            # 统计计数
            start_counter = Counter()
            end_counter = Counter()
            
            for start, end, count, _ in group_intervals:
                start_counter[start] += count
                end_counter[end] += count
            
            if start_counter and end_counter:
                most_common_start = start_counter.most_common(1)[0][0]
                most_common_end = end_counter.most_common(1)[0][0]
                
                length = most_common_end - most_common_start
                region_id = f"{chrom}:{most_common_start}-{most_common_end}"
                max_start_count = start_counter[most_common_start]
                max_end_count = end_counter[most_common_end]
                
                bed_record = f"{chrom}\t{most_common_start}\t{most_common_end}\t{length}\t{region_id}\t{max_start_count}\t{max_end_count}"
                final_results.append(bed_record)
    
    # 排序结果
    final_results.sort(key=lambda x: (x.split('\t')[0], int(x.split('\t')[1])))
    return final_results
    
def save_to_file(data, output_file, header=None):
    """
    Save data to a text file.
    
    Args:
        data (list): List of strings to write to file
        output_file (str): Path to output file
        header (str, optional): Header line to write at beginning of file
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        if header:
            f.write(header + '\n')
        for line in data:
            f.write(line + '\n')

def get_coverage_dict(bam_file, bed_file, output_file, threads=8):
    """
    Execute coverage calculation command and return a result dictionary
    
    Args:
        bam_file: Path to the BAM file
        bed_file: Path to the BED annotation file
        output_file: Path to save the output results
        threads: Number of threads to use, defaults to 8
    
    Returns:
        Dictionary with region ID as key and coverage value as value
    """
    # Get the directory where the current script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Construct the command
    cmd = [
        f"{script_dir}/megadepth",
        bam_file,
        "--op", "mean", "--annotation", bed_file,
        "--threads", str(threads)
    ]
    
    coverage_dict = {}

    try:
        # Execute the command
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        # Process the output and save to file
        with open(output_file, 'w') as f_output:
            for i, line in enumerate(result.stdout.strip().split('\n')):
                if line.strip():
                    parts = line.strip().split()
                    # Calculate region size
                    size = int(parts[2]) - int(parts[1])
                    # Create region ID: chromosome:start:end:size
                    key = ":".join([parts[0], parts[1], parts[2], str(size)])
                    coverage_dict[key] = float(parts[3])
                    f_output.write(f"{key}\t{parts[3]}\t{line}\n")
                    
    except subprocess.CalledProcessError as e:
        print(f"Command execution failed: {e}")
        print(f"Error output: {e.stderr}")
    except Exception as e:
        print(f"Error processing output: {e}")
    
    return coverage_dict

def run_get_SR_eccDNA_bed(bam_file, output_dir, prefix, min_mapq=20, max_length=500000, merged_threshold=10, keep_MT=False, no_coverage=False, threads=8):
    """
    Main function to extract eccDNA candidate regions from BAM file.
    
    This function orchestrates the complete pipeline for detecting eccDNA candidates:
    1. Extract split read candidates from BAM file using parallel processing
    2. Merge and adjust candidate intervals
    3. Save final results as BED file
    4. Calculate mean coverage depth for each region
    
    Args:
        bam_file (str): Path to input BAM file. Must be sorted and indexed.
        output_dir (str): Output directory for results. Will be created if not exists.
        prefix (str): Prefix for output files.
        min_mapq (int): Minimum mapping quality threshold for reads (default: 20).
                       Reads with MAPQ < min_mapq will be filtered out.
        max_length (int): Maximum eccDNA length in base pairs (default: 500000).
                         Candidates longer than this will be discarded.
        merged_threshold (int): Distance threshold (in bp) for merging adjacent intervals 
                               during post-processing (default: 10). If two intervals are 
                               within this distance and meet other criteria, they will be 
                               merged into a single region.
        keep_MT (bool): Whether to keep mitochondrial (chrM) circles in the output 
                       (default: False). If False, mitochondrial candidates will be filtered.
        no_coverage (bool): Whether to skip coverage calculation step (default: False).
                           If True, coverage information will not be added to output.
        threads (int): Number of parallel processes to use (default: 8). 
                      Higher values may speed up processing but use more memory.
    
    Returns:
        tuple: A tuple containing:
            - bed_file_path (str): Path to the generated BED file
            - ann_file_path (str): Path to the annotation file with coverage information
            - candidate_count (int): Number of initial eccDNA candidates detected
            - region_count (int): Number of final merged regions
    
    Raises:
        FileNotFoundError: If the input BAM file does not exist
        ValueError: If parameters are invalid
        Exception: For any other processing errors
    
    Notes:
        - The function creates output directory if it doesn't exist
        - Output files are named as: {prefix}_eccDNA_candidates_final.bed
        - Coverage calculation requires 'megadepth' executable in the script directory
        - Memory usage is monitored and reported
    """
    # Validate input parameters
    if not os.path.exists(bam_file):
        raise FileNotFoundError(f"Input BAM file not found: {bam_file}")
    
    if min_mapq < 0:
        raise ValueError(f"Invalid mapping quality threshold: {min_mapq}")
    
    if max_length <= 0:
        raise ValueError(f"Invalid maximum length: {max_length}")
    
    if threads <= 0:
        raise ValueError(f"Invalid thread count: {threads}")
    
    # Record start time for performance monitoring
    start_time = time.time()
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate output file paths
    bed_file_path = os.path.join(output_dir, f"{prefix}_eccDNA_candidates_final.bed")
    ann_file_path = os.path.join(output_dir, f"{prefix}_eccDNA_candidates_final_annotation.tsv")
    
    # Print execution header
    print(f"{'='*60}")
    print(f"Starting eccDNA candidate extraction pipeline")
    print(f"{'='*60}")
    print(f"Input BAM file: {bam_file}")
    print(f"Output directory: {output_dir}")
    print(f"File prefix: {prefix}")
    print(f"Number of threads: {threads}")
    print(f"Mapping quality threshold: {min_mapq}")
    print(f"Maximum eccDNA length: {max_length}")
    print(f"Maximum Distance for merging intervals: {merged_threshold}")
    print(f"{'='*60}")
    
    try:
        # Step 1: Extract eccDNA candidates from BAM file
        print("\n[Step 1] Extracting eccDNA candidates from BAM file...")
        eccDNA_dict = extract_eccDNA_candidates_parallel(
            bam_file, 
            min_mapq=min_mapq, 
            max_mismatch=50, 
            max_size=max_length,
            num_processes=threads, keep_MT=keep_MT
        )
        # Remove Mitochondrial
        mitochondrial_names = {
            "chrM", "M", "MT", "chrMT", "mitochondrion",
            "mito", "chrmt", "ChrM", "ChrMT", "chrMito",
            "mitochondria", "Mitochondria", "mitochondrial",
            "chrMitochondria", "ChrMitochondria"}
        if keep_MT == False:
            eccDNA_dict = {k: v for k, v in eccDNA_dict.items() if v[0] not in mitochondrial_names}
            
        candidate_count = len(eccDNA_dict)
        print(f"✓ Found {candidate_count} candidate regions")
        
        # Check if any candidates were found
        if candidate_count == 0:
            print("⚠ Warning: No candidate regions detected")
            # Create empty output files for consistency
            save_to_file([], bed_file_path, "#chrom\tstart\tend\tlength\tregion_id\tstart_count\tend_count")
            save_to_file([], ann_file_path, "#region_id\tcoverage\toriginal_line")
            return bed_file_path, ann_file_path, 0, 0
        
        # Step 2: Merge and adjust candidate intervals
        print(f"\n[Step 2] Merging and adjusting intervals...")
        final_results = merge_and_adjust_intervals(eccDNA_dict, start_threshold=merged_threshold, end_threshold=merged_threshold)
            
        region_count = len(final_results)
        print(f"✓ Merged into {region_count} final regions")
        
        # Step 3: Save final results to BED file
        bed_header = "#chrom\tstart\tend\tlength\tregion_id\tstart_count\tend_count"
        save_to_file(final_results, bed_file_path)
        print(f"✓ BED file saved: {bed_file_path}")
        
        # Step 4: Calculate mean coverage depth for each region
        if no_coverage == False:
            print(f"\n[Step 3] Calculating mean coverage depth...")
            coverage_dict = get_coverage_dict(bam_file, bed_file_path, ann_file_path, threads)
            print(f"✓ Coverage file saved: {ann_file_path}")
        
        # Calculate performance metrics
        end_time = time.time()
        total_time = end_time - start_time
        peak_memory = get_peak_memory()
        
        # Print summary statistics
        print(f"\n{'='*60}")
        print(f"Extracting eccDNA Candidate Regions completed successfully!")
        print(f"Total candidates detected: {candidate_count}")
        print(f"Final merged regions: {region_count}")
        print(f"Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        print(f"Peak memory usage: {peak_memory:.2f} MB")
        print(f"Output BED file: {bed_file_path}")
        #print(f"Output annotation file: {ann_file_path}")
        print(f"{'='*60}")
        
        return bed_file_path, ann_file_path, candidate_count, region_count
        
    except Exception as e:
        # Handle any unexpected errors
        print(f"\n✗ Error: Pipeline execution failed")
        print(f"Error details: {e}")
        import traceback
        traceback.print_exc()
        
        # Re-raise the exception for calling code to handle
        raise

def main():
    """
    Main function to extract eccDNA candidates from BAM file.
    """
    # Parse command line arguments
    parser = ArgumentParser(description='Extract eccDNA candidates from BAM file')
    parser.add_argument("-i", "--Input", action="store", dest="Input",
                        help="Input BAM file", required=True)
    parser.add_argument("-o", "--Output", action="store", dest="Output",
                        help="Output directory", required=True)
    parser.add_argument("-p", "--Prefix", action="store", dest="Prefix",
                        help="Output prefix", required=True)
    parser.add_argument("-M", "--Merged_threshold", type=int, default=50,
                        help="Merge threshold for positions (bp)")
    parser.add_argument("-L", "--maxlength", type=int, dest="maxLength",
                        help="Maximum eccDNA length. Default: 500000", default=500000)
    parser.add_argument("-q", "--mapq", type=int, dest="mapq",
                        help="Minimum mapping quality. Default: 20", default=20)
    parser.add_argument('-N', '--no_coverage', default=False, action='store_true',
                       help="Don't compute coverage statistics. Default: False")
    parser.add_argument("-k", "--keepMT", dest="keepMT", action='store_true',
                        help="keep the subtype circle of mitochondrial. Default: False")
    parser.add_argument("-t", "--threads", type=int, dest="threads", default=1,
                        help="Number of processes to use. Default: 1")
    
    args = parser.parse_args()
    
    # Execute the main pipeline function with command-line arguments
    try:
        bed_file, ann_file, candidate_count, region_count = run_get_SR_eccDNA_bed(
            bam_file=args.Input,
            output_dir=args.Output,
            prefix=args.Prefix,
            min_mapq=args.mapq,
            max_length=args.maxLength,
            merged_threshold=args.Merged_threshold,
            no_coverage=args.no_coverage,
            keep_MT=args.keepMT,
            threads=args.threads
        )
        
        # Set exit code based on results
        if region_count == 0:
            print("⚠ Warning: No regions generated")
            # Still exit with 0 (success) as the pipeline completed
            return 0
        else:
            return 0
            
    except FileNotFoundError as e:
        print(f"✗ Error: Input file not found - {e}")
        return 1
    except ValueError as e:
        print(f"✗ Error: Invalid parameter - {e}")
        return 1
    except subprocess.CalledProcessError as e:
        print(f"✗ Error: Coverage calculation failed - {e}")
        print(f"Error output: {e.stderr}")
        return 1
    except Exception as e:
        print(f"✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())