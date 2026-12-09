#!/usr/bin/python3
# encoding: utf-8

import sys,os,re,time,traceback
from glob import glob
from tqdm import tqdm
from PIL import Image
import pysam
import numpy as np
import h5py
import multiprocessing
from functools import partial
from argparse import ArgumentParser

from utils import get_peak_memory, is_soft_clipped, is_hard_clipped, analyze_cigar_complementarity


def is_split_read(read, SR_read_set, ecc_start, ecc_end, min_mapq=20):
    """
    Determine if a read is a valid split read within an eccDNA region.
    
    Args:
        read: pysam.AlignedSegment object
        SR_read_set: Set of read names to process
        ecc_start: Start position of eccDNA region
        ecc_end: End position of eccDNA region
        min_mapq: Minimum mapping quality threshold, default 20
    
    Returns:
        bool: True if read is a valid split read within eccDNA region
    """
    # Basic checks: if duplicate or no SA tag, return False
    if read.is_duplicate or not read.has_tag("SA"):
        return False
    
    # Parse basic information
    primary_cigar = read.cigarstring or ""
    primary_strand = '-' if read.is_reverse else '+'
    
    # Parse SA tag
    sa_fields = read.get_tag("SA").split(',')
    if len(sa_fields) < 4:
        return False
    
    sa_chr, sa_pos_str, sa_strand, sa_cigar = sa_fields[0], sa_fields[1], sa_fields[2], sa_fields[3]
    
    # Convert SA position to integer
    try:
        sa_pos = int(sa_pos_str)
    except ValueError:
        return False
    
    # Helper function: Check if split read is within eccDNA region
    def is_in_ecc_region(start, end):
        """Check if split read is within eccDNA region (with 20bp tolerance)"""
        return (start > ecc_start - 20 and end < ecc_end + 20)
    
    # Helper function: Analyze split positions between two alignments
    def analyze_split_positions(pos1, pos2, match_len1, match_len2):
        """Analyze two alignment positions and return split start and end positions"""
        if pos1 < pos2:
            return pos1, pos2 + match_len2 - 1
        else:
            return pos2, pos1 + match_len1 - 1
    
    # Helper function: Common logic for analyzing split read candidates
    def check_split_candidate(ref_pos1, ref_pos2, cigar1, cigar2, strand1, strand2, 
                              match_len_func1, match_len_func2):
        """Common logic to check if two alignments form a valid split read"""
        if sa_chr != read.reference_name:
            return False
        
        pattern, match_len2, match_len1, mismatch = analyze_cigar_complementarity(
            cigar1, strand1, cigar2, strand2
        )
        
        if pattern == "No_complementary_pattern" or strand1 != strand2:
            return False
        
        split_start, split_end = analyze_split_positions(
            ref_pos1, ref_pos2, match_len1, match_len2
        )
        
        return is_in_ecc_region(split_start, split_end)
    
    # Main logic: Process different types of split reads
    
    # 1. High-quality soft-clipped reads
    if read.mapping_quality >= min_mapq:
        if check_split_candidate(
            read.reference_start, sa_pos - 1,
            primary_cigar, sa_cigar,
            primary_strand, sa_strand,
            None, None  # match_len_func1 and match_len_func2 are handled in check_split_candidate
        ):
            return True

    # 2. Multi-mapped reads (with XA tag)
    elif read.has_tag("XA")  and read.query_name not in SR_read_set:
        # Parse XA tag
        xa_fields = read.get_tag("XA").split(',')
        if len(xa_fields) >= 3:
            xa_chr, xa_pos_str, xa_cigar = xa_fields[0], xa_fields[1], xa_fields[2]
            xa_strand = '+' if xa_pos_str.startswith('+') else '-'
            
            try:
                # XA format: +1956917 or -1956917
                xa_pos = int(xa_pos_str[1:]) if xa_pos_str[0] in '+-' else int(xa_pos_str)
            except ValueError:
                xa_pos = -1
            
            # Check primary vs SA
            if check_split_candidate(
                read.reference_start, sa_pos - 1,
                primary_cigar, sa_cigar,
                primary_strand, sa_strand,
                None, None
            ):
                return True
            
            # Check SA vs XA
            if xa_chr == sa_chr and xa_pos > 0:
                pattern, xa_match, sa_match, mismatch = analyze_cigar_complementarity(
                    sa_cigar, sa_strand, xa_cigar, xa_strand
                )
                
                if pattern != "No_complementary_pattern" and sa_strand == xa_strand:
                    if (sa_pos - 1) < (xa_pos - 1):
                        split_start = sa_pos - 1
                        split_end = xa_pos + xa_match - 1
                    else:
                        split_start = xa_pos - 1
                        split_end = sa_pos + sa_match - 1
                    
                    if is_in_ecc_region(split_start, split_end):
                        return True
    
    return False

def is_DRP_read(read,  ecc_start, ecc_end, min_mapq=20):
    """
    Check if a read is part of a Discordant Read Pair (DRP).
    
    Discordant read pairs typically indicate structural variants and come in two patterns:
    1. R1F2: Read 1 is reverse strand, Read 2 is forward strand
    2. R2F1: Read 2 is reverse strand, Read 1 is forward strand
    R1F2
    Read 1: <-------  (reverse)  
    Read 2:        ------->  (forward)
    
    R2F1
    Read 2: <-------  (reverse)  
    Read 1:        ------->  (forward)
    Args:
        read: pysam.AlignedSegment object
        min_mapq: Minimum mapping quality threshold (currently not enforced but parameter kept for consistency)
    
    Returns:
        bool: True if read is part of a discordant read pair, False otherwise
    """
    # Helper function: Check if read is within eccDNA region
    def is_in_ecc_region(start, end):
        """Check if read is within eccDNA region (with 150bp tolerance)"""
        return (start > ecc_start - 150 and end < ecc_end + 150)
    # Basic validation: must be properly paired and both mates mapped
    if not (read.is_paired and not read.is_unmapped and not read.mate_is_unmapped):
        return False
    
    # Optional: enforce mapping quality threshold if needed
    if read.mapping_quality < min_mapq:
        return False
    
    # Get strand information for current read and mate
    current_strand = '-' if read.is_reverse else '+'
    mate_strand = '-' if read.mate_is_reverse else '+'
    
    # Get positions
    current_pos = read.reference_start
    mate_pos = read.next_reference_start
    if not is_in_ecc_region(current_pos, current_pos) or not is_in_ecc_region(mate_pos, mate_pos):
        return False
        
    # Helper function to check R1F2 pattern
    def is_R1F2_pattern(is_read1, current_strand, mate_strand, current_pos, mate_pos):
        """Check if read follows R1F2 discordant pattern."""
        if is_read1:
            return (current_strand == '-' and mate_strand == '+' and 
                    current_pos < mate_pos)
        else:  # read2
            return (current_strand == '+' and mate_strand == '-' and 
                    current_pos > mate_pos)
    
    # Helper function to check R2F1 pattern  
    def is_R2F1_pattern(is_read1, current_strand, mate_strand, current_pos, mate_pos):
        """Check if read follows R2F1 discordant pattern."""
        if is_read1:
            return (current_strand == '+' and mate_strand == '-' and 
                    current_pos > mate_pos)
        else:  # read2
            return (current_strand == '-' and mate_strand == '+' and 
                    current_pos < mate_pos)
    
    # Check for either discordant pattern
    return (is_R1F2_pattern(read.is_read1, current_strand, mate_strand, current_pos, mate_pos) or
            is_R2F1_pattern(read.is_read1, current_strand, mate_strand, current_pos, mate_pos))
    
def is_within_10x(num1, num2, max_ratio=10.0):
    """
    判断两个数是否"相差不超过 max_ratio 倍"（默认 10 倍）。
    零的处理：两边都取绝对值后加 1 再比较。

    参数:
        num1, num2: 要比较的两个数
        max_ratio:  允许的最大倍数，默认 10

    返回:
        True  —— max(a, b) <= max_ratio * min(a, b)，其中 a=|num1|+1, b=|num2|+1
    """
    a = abs(num1) + 1
    b = abs(num2) + 1
    return max(a, b) <= max_ratio * min(a, b)
    
def draw_eccDNA_tensor(bam_file_path, record, patch_size, min_mapq, cutoff_split, cutoff_DRP):
    """
    Generate a visual tensor representation for eccDNA breakpoint analysis.
    
    Args:
        bam_file_path: Path to BAM file
        record: Tuple containing (chromosome, start, end) of eccDNA region
        patch_size: Target output patch size
        min_mapq: Minimum mapping quality threshold
    
    Returns:
        tuple: (PIL.Image object or False, DRP_left_count, DRP_right_count, 
                SR_left_count, SR_right_count)
    """
    # Parse eccDNA record
    ecc_chr, ecc_start, ecc_end = record[0], int(record[1]), int(record[2])
    
    # Define analysis regions around breakpoints
    REGION_SIZE = 200  # 200bp per breakpoint region
    PIC_LENGTH = REGION_SIZE * 2  # Total 400bp for both breakpoints
    
    # Calculate scaling factor for visualization
    scale_pix = 1 #patch_size / PIC_LENGTH
    
    # Initialize image dimensions
    width = int(PIC_LENGTH * scale_pix)
    height = int(PIC_LENGTH * scale_pix)
    
    # Initialize counters
    drp_counts = {"left": set(), "right": set()}  # Discordant read pair counts
    sr_counts = {"left": set(), "right": set()}   # Split read counts
    sr_read_set = set()                   # Track split read names
    
    # Initialize column statistics: [total_reads, drp_reads, sr_reads]
    column_stats = [[0, 0, 0] for _ in range(PIC_LENGTH)]
    
    # Open BAM file
    bam_file = pysam.AlignmentFile(bam_file_path, "rb")
    chrom_length = bam_file.get_reference_length(ecc_chr)
    
    def process_breakpoint_region(region_start, region_end, x_offset, is_left_breakpoint):
        """
        Process reads in a genomic region around a breakpoint.
        
        Args:
            region_start: Start position of genomic region
            region_end: End position of genomic region
            x_offset: Horizontal offset in the visualization
            is_left_breakpoint: Whether this is the left breakpoint region
        """
        nonlocal drp_counts, sr_counts
        
        # Ensure region boundaries are within chromosome limits
        region_start = max(0, region_start)
        region_end = min(chrom_length, region_end)
        
        # Get reads in region
        for read in bam_file.fetch(ecc_chr, region_start, region_end):
            if read.is_unmapped:
                continue
            
            # Check read types
            is_drp = is_DRP_read(read, ecc_start, ecc_end, min_mapq)
            is_sr = is_split_read(read, sr_read_set, ecc_start, ecc_end, min_mapq)
            
            # Update counters
            side = "left" if is_left_breakpoint else "right"
            if is_drp:
                drp_counts[side].add(read.query_name)
            if is_sr:
                sr_read_set.add(read.query_name)
                sr_counts[side].add(read.query_name)
            
            # Calculate read position in visualization
            read_start, read_end = read.reference_start + 1, read.reference_end
            
            # Convert to local region coordinates
            local_start = max(0, read_start - region_start)
            local_end = min(REGION_SIZE, read_end - region_start)
            
            # Map to global visualization coordinates
            global_start = x_offset + local_start
            global_end = x_offset + local_end
            
            # Update column statistics
            for x in range(int(global_start), int(global_end)):
                if x < PIC_LENGTH:
                    column_stats[x][0] += 1  # Total reads
                    if is_drp:
                        column_stats[x][1] += 1  # DRP reads
                    if is_sr:
                        column_stats[x][2] += 1  # SR reads
    
    # Process left breakpoint region (200bp: -50 to +150 from breakpoint)
    left_region_start = ecc_start - 50
    left_region_end = ecc_start + 150
    process_breakpoint_region(left_region_start, left_region_end, 
                             x_offset=0, is_left_breakpoint=True)
    
    # Process right breakpoint region (200bp: -150 to +50 from breakpoint)
    right_region_start = ecc_end - 150
    right_region_end = ecc_end + 50
    process_breakpoint_region(right_region_start, right_region_end, 
                             x_offset=REGION_SIZE, is_left_breakpoint=False)
    
    # Close BAM file
    bam_file.close()
    
    def _col_top(total, sr, drp):
        return max(total, sr + drp)
    
    max_stack = max((_col_top(t, s, d) for t, s, d in column_stats), default=0)
    max_stack = max(max_stack, 1)                       
    y_scale = 1.0 if max_stack <= height else height / float(max_stack)
    
    def _sy(y):
        return min(int(round(y * y_scale)), height)
    
    # Create RGB tensor (3, H, W) initialized to black
    rgb_tensor = np.zeros((3, height, width), dtype=np.uint8)
    
    # Helper function to draw colored bars
    def draw_color_bar(x_start, x_end, y_start, y_end, color):
        """Draw a colored bar in the RGB tensor."""
        x_start = max(0, min(int(x_start), width))
        x_end   = max(0, min(int(x_end),   width))
        y_start = max(0, min(int(y_start), height))
        y_end   = max(0, min(int(y_end),   height))
        if x_end <= x_start or y_end <= y_start:
            return
        r, g, b = color
        rgb_tensor[0, y_start:y_end, x_start:x_end] = r
        rgb_tensor[1, y_start:y_end, x_start:x_end] = g
        rgb_tensor[2, y_start:y_end, x_start:x_end] = b
    
    # Color definitions
    COLOR_TOTAL = (255, 0, 0)    # Red for total reads
    COLOR_SR = (0, 255, 0)      # Green for split reads
    COLOR_DRP = (0, 0, 255)     # Blue for discordant read pairs
    
    # Populate visualization from column statistics
    for x in range(len(column_stats)):
        total_count, drp_count, sr_count = column_stats[x]
        
        # Calculate pixel positions
        x_start = int(x * scale_pix)
        x_end = int((x + 1) * scale_pix)
        if x_end <= x_start:
            x_end = x_start + 1
            
        # Draw layers from bottom to top
        current_height = 0
        
        # 1. Total reads (red, at bottom)
        if total_count > 0:
            bar_height = int(total_count * scale_pix)
            y_end = current_height + bar_height
            draw_color_bar(x_start, x_end, _sy(current_height), _sy(y_end), COLOR_TOTAL)
            #current_height = y_end
        
        # 2. Split reads (green, on top of total)
        if sr_count > 0:
            bar_height = int(sr_count * scale_pix)
            y_end = current_height + bar_height
            draw_color_bar(x_start, x_end, _sy(current_height), _sy(y_end), COLOR_SR)
            current_height = y_end
        
        # 3. Discordant read pairs (blue, on top of split reads)
        if drp_count > 0:
            bar_height = int(drp_count * scale_pix)
            y_end = current_height + bar_height
            draw_color_bar(x_start, x_end, _sy(current_height), _sy(y_end), COLOR_DRP)
            # Note: current_height is not updated further since this is the top layer
    
    # Check if there are sufficient reads to create an image
    total_sr = len(sr_counts["left"]) + len(sr_counts["right"])
    total_drp = len(drp_counts["left"]) + len(drp_counts["right"])
    
    if total_sr/2 >= cutoff_split and total_drp/2 >= cutoff_DRP and is_within_10x(len(sr_counts["left"]), len(sr_counts["right"])) and is_within_10x(len(drp_counts["left"]), len(drp_counts["right"])) and is_within_10x(len(sr_counts["left"]), len(drp_counts["right"])):  # Minimum requirement: at least one split read
        # Convert tensor to PIL Image
        # Transpose from (3, H, W) to (H, W, 3)
        image_array = np.transpose(rgb_tensor, (1, 2, 0))
        
        # Remove completely black rows
        nonzero_rows = np.any(image_array != 0, axis=(1, 2))
        if np.any(nonzero_rows):
            image_array_clean = image_array[nonzero_rows]
            image = Image.fromarray(image_array_clean, 'RGB')
        else:
            image = False
    else:
        image = False
    
    # Return results
    return (image, 
            len(drp_counts["left"]), len(drp_counts["right"]),
            len(sr_counts["left"]), len(sr_counts["right"]))
    
def parse_bed_file(bed_path):
    """
    Parse BED file into a dictionary.
    
    Format: region_id -> [chr, start, end]
    region_id: "chr:start:end" 
    """
    bed_dict = {}
    with open(bed_path, 'r') as f_bed:
        for line in f_bed:
            ls  = re.split("\t", line.strip())
            if re.match("#.*", line) or ls[0].lower() == 'sample':
                continue
            _id = ":".join(ls[:4])
            bed_dict[_id] = ls[:3]
            
    return bed_dict

def process_single_image(task, bam_file, output_dir, patch_size, mapq, cutoff_split, cutoff_DRP, keep_png=False):
    """
    Process a single eccDNA region and generate visualization image.
    
    Args:
        task: Tuple of (index, eccDNA_record)
        bam_file: Path to BAM file
        output_dir: Output directory for images
        patch_size: Target image size
        mapq: Minimum mapping quality
    
    Returns:
        tuple: (index, status, DRP_left, DRP_right, SR_left, SR_right, image_array)
               image_array is a (patch_size, patch_size, 3) uint8 ndarray on success,
               None otherwise.
    """
    idx, ecc_record = task
    
    try:
        # Generate image and statistics
        img, drp_left, drp_right, sr_left, sr_right = draw_eccDNA_tensor(
            bam_file, ecc_record, patch_size, mapq, cutoff_split, cutoff_DRP
        )
        
        # Skip if no image returned
        if img is False:
            return (idx, "skipped", 0, 0, 0, 0, None)
        
        # Resize to the target patch size
        img = img.resize((patch_size, patch_size), Image.LANCZOS)
        arr = np.asarray(img, dtype=np.uint8)
        if keep_png:
            img.save(f"{output_dir}/{idx}.png", "PNG")
        
        return (idx, "success", drp_left, drp_right, sr_left, sr_right, arr)
    
    except Exception as e:
        # Log error for debugging
        print(f"Error processing {idx}: {str(e)[:100]}...")
        return (idx, "failed", 0, 0, 0, 0, None)


def _write_batch(ds, f_meta, batch, patch_size):
    """Write one batch of images to the HDF5 dataset and metadata file."""
    stacked = np.stack([b[5] for b in batch], axis=0)  # (k, H, W, 3)
    n = ds.shape[0]
    ds.resize((n + len(batch), patch_size, patch_size, 3))
    ds[n:n + len(batch)] = stacked
    for b in batch:
        f_meta.write(f"{b[0]}\t{b[1]}\t{b[2]}\t{b[3]}\t{b[4]}\n")


def draw_pic(bam_file, eccDNA_dict, output_dir, patch_size, mapq, cutoff_split, cutoff_DRP, processes=64, keep_png=False):
    """
    Generate images for eccDNA regions using multiprocessing.

    Images are streamed into a single chunked/compressed HDF5 file in constant
    memory, so this scales to very large candidate counts.

    Args:
        bam_file: Path to BAM file
        eccDNA_dict: Dictionary of eccDNA regions
        output_dir: Output directory for images
        patch_size: Target image size
        mapq: Minimum mapping quality
        processes: Number of parallel processes
        keep_png: Whether to also write one PNG per region

    Returns:
        tuple: (success_count, failed_count, skipped_count)
    """
    total = len(eccDNA_dict)
    print(f"Processing {total} eccDNA regions using {processes} processes...")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Prepare tasks and worker function
    tasks = list(eccDNA_dict.items())
    worker_func = partial(
        process_single_image,
        bam_file=bam_file,
        output_dir=output_dir,
        patch_size=patch_size,
        mapq=mapq,
        cutoff_split=cutoff_split,
        cutoff_DRP=cutoff_DRP,
        keep_png=keep_png
    )

    # Initialize counters
    success_count = 0
    failed_count = 0
    skipped_count = 0

    # Output files
    metadata_file = os.path.join(output_dir, "image_metadata.txt")
    images_file = os.path.join(output_dir, "images.h5")

    # Batch size bounds peak memory (~batch_size images held in RAM at once)
    batch_size = 256

    with h5py.File(images_file, 'w') as h5:
        ds = h5.create_dataset(
            'images',
            shape=(0, patch_size, patch_size, 3),
            maxshape=(None, patch_size, patch_size, 3),
            dtype=np.uint8,
            chunks=(batch_size, patch_size, patch_size, 3),
            compression='gzip',
            compression_opts=7
        )

        batch = []
        with multiprocessing.Pool(processes=processes) as pool, open(metadata_file, 'w') as f_meta:
            # Process tasks with progress bar
            for result in tqdm(
                pool.imap_unordered(worker_func, tasks),
                total=total, disable=True,
                desc="Generating images"
            ):
                idx, status, drp_l, drp_r, sr_l, sr_r, arr = result

                if status == "success":
                    success_count += 1
                    batch.append((idx, drp_l, drp_r, sr_l, sr_r, arr))
                    if len(batch) >= batch_size:
                        _write_batch(ds, f_meta, batch, patch_size)
                        batch = []
                elif status == "failed":
                    failed_count += 1
                elif status == "skipped":
                    skipped_count += 1

            # Flush the remaining batch
            if batch:
                _write_batch(ds, f_meta, batch, patch_size)

    return success_count, failed_count, skipped_count


def trans2img(sample_id, bam_path, bed_path, output_dir, patch_size, mapq, cutoff_split, cutoff_DRP, processes=64, keep_png=False):
    """
    Generate images for eccDNA regions from BAM and BED files.
    
    Args:
        sample_id: Sample identifier
        bam_path: Path to BAM file
        bed_path: Path to BED file with eccDNA regions
        output_dir: Output directory for images
        patch_size: Target image size
        mapq: Minimum mapping quality
        processes: Number of parallel processes
    """
    start_time = time.time()
    # Validate inputs
    if not os.path.exists(bam_path):
        print(f"Error: BAM file not found: {bam_path}")
        sys.exit(1)
    
    if not os.path.exists(bed_path):
        print(f"Error: BED file not found: {bed_path}")
        sys.exit(1)
        
    print(f"\n{'='*60}")
    print(f"Processing sample: {sample_id}")
    print(f"{'='*60}")
    
    # Step 1: Parse BED file
    print(f"Parsing BED file: {bed_path}")
    eccDNA_dict = parse_bed_file(bed_path)
    print(f"Found {len(eccDNA_dict)} eccDNA regions")
    
    if len(eccDNA_dict) == 0:
        print("No eccDNA regions to process, exiting.")
        return
    
    # Step 2: Prepare output directory
    image_output_dir = os.path.join(output_dir)
    os.makedirs(image_output_dir, exist_ok=True)
    
    # Clean previous PNG files if directory exists
    if os.path.exists(image_output_dir):
        for file in glob(os.path.join(image_output_dir, "*.png")):
            os.remove(file)
        for file in glob(os.path.join(image_output_dir, "*.h5")):
            os.remove(file)
        print(f"Cleaned previous PNG/H5 files in: {image_output_dir}")
    
    # Step 3: Generate images
    print(f"\nGenerating images to: {image_output_dir}")
    print(f"Using {processes} processes, patch size: {patch_size}, MAPQ: {mapq}")
    
    success, failed, skipped = draw_pic(
        bam_path, eccDNA_dict, image_output_dir, 
        patch_size, mapq, cutoff_split, cutoff_DRP, processes, keep_png
    )
    
    # Step 4: Summary
    print(f"\n{'='*60}")
    print(f"Completed: {sample_id}")
    print(f"  Success:  {success}")
    print(f"  Failed:   {failed}")
    print(f"  Skipped:  {skipped}")
    print(f"  Total:    {len(eccDNA_dict)}")
    # Calculate elapsed time
    elapsed_time = time.time() - start_time
    print(f"Total running time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    peak_memory = get_peak_memory()
    print(f"Peak memory usage: {peak_memory:.2f} MB")
    print(f"{'='*60}")
    print("\nImage Generation completed successfully!")

def main():
    """
    Main function to process eccDNA regions and generate images.
    
    Args:
        args: Argument namespace containing all input parameters
    """
    parser = ArgumentParser(description='eccDNA to image')
    parser.add_argument("-i", "--input", action="store", dest="input",
                        help="input bed", required=True)
    parser.add_argument("-b","--sample_bam", action="store", dest="sample_bam", 
                        help="sample bam", required=True)
    parser.add_argument("-s","--sample_name", action="store", dest="sample_name", 
                        help="sample name", required=True)
    parser.add_argument("-o", "--output", action="store", dest="output",
                        help="output_dir", required=True)
    parser.add_argument("-p","--patch_size", action="store", dest="patch_size", 
                        help="patch_size", type=int, default=256, required=False)
    parser.add_argument("-q", "--mapq", type=int, dest="mapq",
                        help="mapping quality", default=20)
    parser.add_argument('-S', '--split', type=int, default=1,
                       help='Number of required split reads to output a eccDNA. Default: 1')
    parser.add_argument('-D', '--discordant', type=int, default=0,
                       help='Number of required discordant reads to output a eccDNA. Default: 0')
    parser.add_argument("-t","--nthreads", action="store", dest="nthreads",  type=int, default=8,
                        help="use specified number of threads", required=False)
    parser.add_argument("--keep-png", action="store_true", dest="keep_png", default=False,
                        help="Also write one PNG per eccDNA region for manual inspection. Default: False")
    
    args = parser.parse_args()

    # Extract parameters from args
    sample_id = args.sample_name
    bam_path = args.sample_bam
    bed_path = args.input
    output_dir = args.output
    patch_size = args.patch_size
    mapq = args.mapq
    cutoff_split = args.split
    cutoff_DRP = args.discordant
    processes = args.nthreads
    
    try:
        # Process and generate images
        trans2img(sample_id, bam_path, bed_path, output_dir, patch_size, mapq, cutoff_split, cutoff_DRP, processes, keep_png=args.keep_png)
        
    except Exception as e:
        print(f"\nError during processing: {e}")
        traceback.print_exc()
        sys.exit(1)
    

if __name__ == "__main__":
    exit(main())
    