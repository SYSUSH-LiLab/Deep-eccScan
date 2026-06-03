import os
import pandas as pd
from natsort import natsorted
from argparse import ArgumentParser


def to_dict2(two_list_table, key_cols=1, value_cols=2):
    """
    Load a TSV file into a dictionary.
    
    Args:
        two_list_table: Path to TSV file
        key_cols: Column index for keys (1-based)
        value_cols: Column index for values (1-based)
    
    Returns:
        Dictionary mapping keys to values
    """
    key_cols  -=1
    value_cols-=1
    with open(two_list_table) as f:
        key = [line.strip('\n').split('\t')[key_cols] for line in f if line.strip() and not line.startswith('#')]
    with open(two_list_table) as f:
        value = [line.strip('\n').split('\t')[value_cols] for line in f if line.strip() and not line.startswith('#')]
    return dict(zip(key, value))

def is_relative_difference_small(num1, num2, max_percent=0.5):
    """
    Check if the relative difference between two numbers is less than a threshold (percentage)
    
    Parameters:
    num1, num2: The two numbers to compare
    max_percent: Maximum allowed percentage difference
    
    Returns:
    True if relative difference <= max_percent, otherwise False
    """
    if num1 == 0 and num2 == 0:
        return True
    
    avg = (abs(num1) + abs(num2)) / 2
    if avg == 0:
        return True
    
    relative_diff = abs(num1 - num2) / avg
    return relative_diff <= max_percent
    
def filter_func(input_file, output_file, threshold=0.5, no_coverage=False, cutoff_split=1, cutoff_DRP=0, mean_coverage=2, strict=False, sensitive=False):
    """
    Filter prediction results based on probability threshold and support criteria.
    
    Args:
        input_file: Input TSV file with predictions
        output_file: Output TSV file for filtered results (auto-generated if None)
        threshold: Probability threshold for filtering
    
    Returns:
        positive_count: Number of positive samples after filtering
    """
    # Generate output filename if not provided
    if output_file is None:
        base_name = os.path.splitext(input_file)[0]
        output_file = f"{base_name}_positive_{threshold}.tsv"
    
    # Load annotation data
    if no_coverage == False:
        cutoff_coverage = mean_coverage
        ann_file = input_file.replace('_predictions.tsv', '_eccDNA_candidates_final_annotation.tsv')
        try:
            ann_dict = to_dict2(ann_file)
            print(f"Loaded annotations from: {ann_file}")
        except Exception as e:
            print(f"Warning: Could not load annotations - {e}")
            ann_dict = {}
    else:
        cutoff_coverage = -1
        ann_dict = {}
    
    total_count = 0
    positive_count = 0
    lines_data = []
    with open(input_file, 'r') as f_in, open(output_file, 'w') as f_out:
        # Read header and write output header
        header = f_in.readline().strip()
        
        # Write output header with consistent column names
        output_header = [
            'chromosome', 'start', 'end', 'length', 'coverage',
            'left_DRP', 'right_DRP', 'left_SR', 'right_SR', 'Score'
        ]
        #f_out.write('\t'.join(output_header) + '\n')
        
        for line_num, line in enumerate(f_in, 2):  # Start from line 2
            total_count += 1
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            parts = line.split('\t')
            chrom, start, end, length = parts[0].split(':')
            lines_data.append((chrom, int(start), int(end), line))
        # 排序结果
        lines_data = natsorted(lines_data, key=lambda x: (x[0], x[1], x[2]))
        for chrom, start, end, line in lines_data:
            parts = line.split('\t')
            # Parse eccDNA ID (format: chrom:start:end:length)
            try:
                eccdna_id = parts[0]
                chrom, start, end, length = eccdna_id.split(':')
                
                # Get numeric values (with error handling)
                try:
                    probability = float(parts[-2]) #* 100
                    left_DRP = int(parts[1]) if parts[1] else 0
                    right_DRP = int(parts[2]) if parts[2] else 0
                    left_SR = int(parts[3]) if parts[3] else 0
                    right_SR = int(parts[4]) if parts[4] else 0
                except (ValueError, IndexError):
                    print(f"Warning: Line {line_num} has invalid numeric values, skipping")
                    continue
                
                # Get coverage from annotations (default to 0 if not found)
                coverage = float(ann_dict.get(eccdna_id, 0))
                # Apply filtering criteria
                if strict==True:
                    if (is_relative_difference_small(left_DRP, right_DRP, 0.5) and is_relative_difference_small(left_SR, right_SR, 0.5) and probability > threshold and  coverage > cutoff_coverage and  (left_SR + right_SR)/2 > cutoff_split and (left_DRP + right_DRP)/2 > cutoff_DRP):
                        f_out.write(f"{chrom}\t{start}\t{end}\t{length}\t{coverage:.2f}\t"
                               f"{left_DRP}\t{right_DRP}\t{left_SR}\t{right_SR}\t"
                               f"{probability:.4f}\n")
                        positive_count += 1
                    
                elif sensitive==True:
                    if (probability > threshold and  coverage > cutoff_coverage and  (left_SR + right_SR) > cutoff_split and left_DRP > cutoff_DRP and right_DRP > cutoff_DRP):
                        f_out.write(f"{chrom}\t{start}\t{end}\t{length}\t{coverage:.2f}\t"
                               f"{left_DRP}\t{right_DRP}\t{left_SR}\t{right_SR}\t"
                               f"{probability:.4f}\n")
                        positive_count += 1
                
                    # Secondary filter: high-confidence samples
                    elif (probability > 0.95 and left_SR > cutoff_split and right_SR > cutoff_split and coverage > cutoff_coverage):
                        f_out.write(f"{chrom}\t{start}\t{end}\t{length}\t{coverage:.2f}\t"
                               f"{left_DRP}\t{right_DRP}\t{left_SR}\t{right_SR}\t"
                               f"{probability:.4f}\n")
                        positive_count += 1
                else:
                    if (probability > threshold and  coverage > cutoff_coverage and  (left_SR + right_SR)/2 > cutoff_split and (left_DRP + right_DRP)/2 > cutoff_DRP):
                        f_out.write(f"{chrom}\t{start}\t{end}\t{length}\t{coverage:.2f}\t"
                               f"{left_DRP}\t{right_DRP}\t{left_SR}\t{right_SR}\t"
                               f"{probability:.4f}\n")
                        positive_count += 1
                    
            except ValueError as e:
                print(f"Warning: Line {line_num} parsing error - {e}")
                continue
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                continue
    
    # Print statistics
    print("\n" + "="*60)
    print("FILTERING STATISTICS")
    print("="*60)
    print(f"Input file:      {input_file}")
    print(f"Output file:     {output_file}")
    print(f"Threshold:       {threshold}")
    print(f"Total eccDNAs:   {total_count}")
    print(f"Positive eccDNAs: {positive_count}")
    
    if total_count > 0:
        positive_rate = (positive_count / total_count) * 100
        print(f"Positive rate:    {positive_rate:.2f}%")
    
    print("="*60)
    
    return positive_count

def main():
    """
    Main function for filter pipeline
    
    Returns:
        Exit code (0 for success, 1 for error)
    """
    # Parse command line arguments
    parser = ArgumentParser(
        description='Filter eccDNA predictions based on probability threshold and support criteria'
    )
    
    parser.add_argument(
        "-i", "--input", 
        required=True,
        dest="input_file",
        help="Input TSV file with predictions (from model output)"
    )
    
    parser.add_argument(
        "-o", "--output", 
        required=True,
        dest="output_file",
        help="Output TSV file for filtered results"
    )
    
    parser.add_argument(
        "-c", "--threshold", 
        type=float, 
        default=0.5,
        help="Probability threshold for filtering (default: 0.5)"
    )
    parser.add_argument('-S', '--split', type=int, default=1,
                       help='Number of required split reads to output a eccDNA. Default: 1')
    parser.add_argument('-D', '--discordant', type=int, default=0,
                       help='Number of required discordant reads to output a eccDNA. Default: 0')
    parser.add_argument('-N', '--mean_coverage', type=int, default=2,
                       help='Number of required mean coverage to output a eccDNA. Default: 2')
    parser.add_argument('-n', '--no_coverage', default=False, action='store_true',
                       help="Don't compute coverage statistics. Default: False")
    parser.add_argument('--strict', default=False, action='store_true',
                       help='Enable strict mode. Default: False')
    parser.add_argument('--sensitive', default=False, action='store_true',
                       help='Enable sensitive mode. Default: False')
    args = parser.parse_args()

    # Run Function
    try:
        filter_func(args.input_file, args.output_file, args.threshold, args.no_coverage, args.split, args.discordant, args.mean_coverage, args.strict, args.sensitive)
    except FileNotFoundError:
        print(f"Error: Input file not found - {args.input_file}")
        exit(1)
    except Exception as e:
        print(f"Error: {e}")
        exit(1)

if __name__ == "__main__":
    exit(main())
    