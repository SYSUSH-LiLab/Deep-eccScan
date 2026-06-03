#!/usr/bin/env python3
"""
Deep-eccScan Workflow Main Program
Automated pipeline for detecting extrachromosomal circular DNA (eccDNA)
using a four-step process: candidate extraction, image generation,
deep learning prediction, and result filtering.
"""

import os,sys,shutil,time
import argparse
import traceback
from datetime import datetime
import subprocess

# Version information
__version__ = 'v1.0'
__author__ = 'Li-Lab'
__license__ = 'MIT'

def get_peak_memory():
    """
    Get peak memory usage of the current process in MB.
    
    Returns:
        float: Peak memory usage in megabytes
    """
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024  # Convert to MB
    except ImportError:
        print("Warning: psutil not installed, memory tracking disabled")
        return 0.0

def show_version():
    """Display version information and exit"""
    print(f"Deep-eccScan Workflow Version: {__version__}")
    print(f"Author: {__author__}")
    print(f"License: {__license__}")
    sys.exit(0)

# Add current directory to Python path for module imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

#from predict import TransformerBlock, CNNWithTransformer, run_predict

class Deep_eccScanWorkflow:
    """Main workflow class for Deep-eccScan pipeline"""
    
    def __init__(self, args):
        """Initialize workflow with command line arguments"""
        self.args = args
        self.start_time = time.time()
        self.max_memory = 0.0
        self.base_dir = os.path.dirname(os.path.abspath(__file__))  
        # Create output directory if it doesn't exist
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Define output file paths
        self.prefix = self.args.prefix
        self.bed_file = os.path.join(args.output_dir, f"{args.prefix}_eccDNA_candidates_final.bed")
        self.ann_file = os.path.join(args.output_dir, f"{args.prefix}_eccDNA_candidates_final_annotation.tsv")
        self.images_dir = os.path.join(args.output_dir, "images")
        self.img_list_file = os.path.join(self.images_dir, "image_metadata.txt")
        self.prediction_file = os.path.join(args.output_dir, f"{args.prefix}_predictions.tsv")
        self.final_output = os.path.join(args.output_dir, f"{args.prefix}_predictions_positive.bed")
        
        # Print initialization summary
        print(f"{'='*80}")
        print(f"Deep-eccScan Workflow {__version__}")
        print(f"{'='*80}")
        print(f"Input BAM: {args.input_bam}")
        print(f"Output Directory: {args.output_dir}")
        print(f"File Prefix: {args.prefix}")
        print(f"Threads: {args.threads}")
        print(f"MAPQ Threshold: {args.mapq}")
        print(f"Confidence Threshold: {args.threshold}")
        print(f"Model Path: {args.model_path}")
        print(f"{'='*80}")
    
    def _update_memory_usage(self):
        """Update maximum memory usage tracking"""
        current_memory = get_peak_memory()
        if current_memory > self.max_memory:
            self.max_memory = current_memory

    def _run_subprocess(self, cmd, show_output=False):
        """Run a step as a subprocess to bypass GIL limitations for parallelism and ensure complete resource release."""
        print(f"Running: {' '.join(cmd)}")
        start = time.time()
        
        # Set environment variables to optimize parallel execution
        env = os.environ.copy()
        env['OMP_NUM_THREADS'] = str(self.args.threads)
        env['MKL_NUM_THREADS'] = str(self.args.threads)
        env['NUMEXPR_NUM_THREADS'] = str(self.args.threads)
        env['OPENBLAS_NUM_THREADS'] = str(self.args.threads)
        try:
            if show_output:
                # Real-time output mode
                process = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,
                encoding='utf-8'
                )
            
                # Print output in real-time
                all_output = []
                while True:
                    line = process.stdout.readline()
                    if not line and process.poll() is not None:
                        break
                    if line:
                        line = line.rstrip('\n')
                        print(f"  {line}")
                        all_output.append(line)
            
                returncode = process.wait()
                output = "\n".join(all_output)
                elapsed_time = time.time() - start
                print(f"Total running time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
                self._update_memory_usage()
        
                return True
            
            else:
                # Silent mode (no real-time output)
                result = subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                check=True
                )
                returncode = result.returncode
                output = result.stdout
        
                elapsed_time = time.time() - start
                print(f"Total running time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
                print(output)
                self._update_memory_usage()
        
                return True
            
        except Exception as e:
            elapsed = time.time() - start
            print(f"\n✗ Failed after {elapsed:.2f}s")
            raise

        
    def step1_get_eccdna(self):
        """Step 1: Extract eccDNA candidate regions from BAM file"""
        # Import function
        try:
            from get_SR_eccDNA_bed import run_get_SR_eccDNA_bed
        except ImportError:
            print("Error: Failed to import functions from get_SR_eccDNA_bed.py")
            sys.exit(1)
        
        print(f"\nStep 1: Extracting eccDNA Candidate Regions")
        print(f"{'-'*60}")

        # Check if BED file already exists (skip if present)
        if os.path.exists(self.bed_file):
            print(f"Using existing BED file: {self.bed_file}")
            #return True

        try:
            print("Running candidate region extraction...")
            bed_file, ann_file, candidate_count, region_count = run_get_SR_eccDNA_bed(
                bam_file=self.args.input_bam,
                output_dir=self.args.output_dir,
                prefix=self.args.prefix,
                min_mapq=self.args.mapq,
                max_length=self.args.maxLength,
                merged_threshold=self.args.Merged_threshold,
                no_coverage=self.args.no_coverage,
                keep_MT=self.args.keepMT,
                threads=self.args.threads
            )
            
            print(f"Generated {region_count} candidate regions")
            if region_count == 0:
                print("Warning: No candidate regions identified")
                # Pipeline still completes successfully
                return True
            
            self._update_memory_usage()
            return True
            
        except Exception as e:
            print(f"Step 1 failed: {e}")
            traceback.print_exc()
            return False
    
    def step2_bed_to_image(self):
        """Step 2: Convert BED regions to image representations"""
        # Import function
        try:
            from bed2image import trans2img
        except ImportError:
            print("Error: Failed to import functions from bed2image.py")
            sys.exit(1)
            
        print(f"\nStep 2: Converting BED to Images")
        print(f"{'-'*60}")
        
        if not os.path.exists(self.bed_file):
            print(f"Error: BED file not found - {self.bed_file}")
            return False
        
        try:
            # Clean existing image directory if present
            if os.path.exists(self.images_dir):
                print(f"Cleaning existing image directory: {self.images_dir}")
                for f in os.listdir(self.images_dir):
                    if f.endswith('.png'):
                        os.remove(os.path.join(self.images_dir, f))
            
            # Generate images from BED regions
            print("Converting candidate regions to images...")
            '''
            trans2img(
                sample_id=self.args.prefix,
                bam_path=self.args.input_bam,
                bed_path=self.bed_file,
                output_dir=os.path.join(self.args.output_dir, "images"),
                patch_size=256,
                mapq=self.args.mapq,
                processes=self.args.threads
            )
            return True
            '''
            cmd = [
            sys.executable,
            os.path.join(self.base_dir, "bed2image.py"),
            "-s", self.prefix,
            "-i", self.bed_file,
            "-b", self.args.input_bam,
            "-t", str(self.args.threads),
            "-q", str(self.args.mapq),
            "-o", self.images_dir]
            
            self._update_memory_usage()
            
            return self._run_subprocess(cmd)
            
            
        except Exception as e:
            print(f"Step 2 failed: {e}")
            traceback.print_exc()
            return False
    
    def step3_model_predict(self):
        """Step 3: Predict eccDNA using deep learning model"""

        try:
            from predict import TransformerBlock, CNNWithTransformer, run_predict
            #让 pickle 在 __main__ 中找到这个类
            sys.modules['__main__'].TransformerBlock = TransformerBlock
            sys.modules['__main__'].CNNWithTransformer = CNNWithTransformer
        except ImportError:
            print("Warning: Failed to import functions from predict.py")
            sys.exit(1)

        print(f"\nStep 3: Model Prediction")
        print(f"{'-'*60}")
        
        if not os.path.exists(self.img_list_file):
            print(f"Error: Image metadata file not found - {self.img_list_file}")
            return False
        
        try:  
            print(f"Running predictions using model: {self.args.model_path}")
            
            output_file, results_df = run_predict(
                model_path=self.args.model_path,
                input_file=self.img_list_file,
                output_file=self.prediction_file,
                str_device=self.args.device,
                batch_size=self.args.batch_size,
                threshold=self.args.threshold,
                num_threads=self.args.threads,
                num_workers=self.args.num_workers
            )
            
            print(f"Predictions saved to: {output_file}")
            self._update_memory_usage()
            return True
            
        except Exception as e:
            print(f"Step 3 failed: {e}")
            traceback.print_exc()
            return False
    
    def step4_filter_results(self):
        """Step 4: Filter predictions based on confidence threshold"""
        
        try:
            from filter_eccDNA import filter_func
        except ImportError:
            print("Error: Failed to import functions from filter_eccDNA.py")
            sys.exit(1)
    
        print(f"\nStep 4: Filtering Results")
        print(f"{'-'*60}")
        
        if not os.path.exists(self.prediction_file):
            print(f"Error: Prediction file not found - {self.prediction_file}")
            return False
        
        try:
            print(f"Filtering results with threshold: {self.args.threshold}")
            filter_func(input_file=self.prediction_file, 
                        output_file=self.final_output, 
                        threshold=self.args.threshold, 
                        no_coverage=self.args.no_coverage,
                        cutoff_split=self.args.split, 
                        cutoff_DRP=self.args.discordant, 
                        mean_coverage=self.args.mean_coverage,
                        strict=self.args.strict, 
                        sensitive=self.args.sensitive
                       )
            
            self._update_memory_usage()
            return True
            
        except Exception as e:
            print(f"Step 4 failed: {e}")
            traceback.print_exc()
            return False
    
    def run(self):
        """Execute the complete four-step workflow"""
        steps = [
            ("Step 1: Candidate Extraction", self.step1_get_eccdna),
            ("Step 2: Image Generation", self.step2_bed_to_image),
            ("Step 3: Model Prediction", self.step3_model_predict),
            ("Step 4: Result Filtering", self.step4_filter_results)
        ]
        
        for step_name, step_func in steps:
            print(f"\n{'='*80}")
            print(f"Starting {step_name}")
            print(f"{'='*80}")
            
            if not step_func():
                print(f"\n✗ {step_name} failed, terminating workflow")
                return False
        
        print(f"\n{'='*80}")
        print(f"Deep-eccScan Workflow {__version__} Completed Successfully!")
        print(f"{'='*80}")
        # Calculate and display final statistics
        total_time = time.time() - self.start_time
        final_memory = get_peak_memory()
        print(f"Final Total Runtime: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        print(f"Final Peak Memory Usage: {self.max_memory:.1f} MB")
        print(f"Final Output File: {self.final_output}")
        
        # Count positive predictions
        if os.path.exists(self.final_output):
            with open(self.final_output, 'r') as f:
                line_count = sum(1 for line in f if line.strip())
            print(f"Final eccDNA Regions: {line_count}")
        
        print(f"{'='*80}")
        
        #Remove temporary files
        if self.args.save_temps == False:
            shutil.rmtree(self.images_dir)
            os.remove(self.bed_file)
            if self.args.no_coverage == False:
                os.remove(self.ann_file)
        
        return True


def main():
    """Main function to parse arguments and execute workflow"""
    parser = argparse.ArgumentParser(
        description=f'Deep-eccScan {__version__}: Automated eccDNA detection pipeline',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=f"Version: {__version__} | Author: {__author__}"
    )
    
    # Version argument
    parser.add_argument('--version', action='store_true',
                       help='Show version information and exit')
    
    # Required arguments
    parser.add_argument('-i', '--input-bam', required=True, 
                       help='Input BAM file path')
    parser.add_argument('-m', '--model_path', required=True,
                       help='Path to trained model (.pth file)')
    parser.add_argument('-o', '--output-dir', required=True,
                       help='Output directory for results')
    parser.add_argument('-p', '--prefix', required=True,
                       help='Prefix for output files')
    
    # Optional arguments with defaults
    parser.add_argument('-n', '--no_coverage', default=False, action='store_true',
                       help="Don't compute coverage statistics. Default: False")
    parser.add_argument('-N', '--mean_coverage', type=int, default=2,
                       help='Number of required mean coverage to output a eccDNA. Default: 2')
    parser.add_argument("-k", "--keepMT", dest="keepMT", action='store_true',
                        help="keep the subtype circle of mitochondrial. Default: False")
    parser.add_argument('-S', '--split', type=int, default=1,
                       help='Number of required split reads to output a eccDNA. Default: 1')
    parser.add_argument('-D', '--discordant', type=int, default=0,
                       help='Number of required discordant reads to output a eccDNA. Default: 0')
    parser.add_argument('-q', '--mapq', type=int, default=20,
                       help='Minimum mapping quality threshold')
    parser.add_argument('-L', '--maxLength', type=int, default=500000,
                       help='Maximum eccDNA length in base pairs')
    parser.add_argument("-M", "--Merged_threshold", type=int, default=10,
                       help="Merge threshold for positions (bp)")
    parser.add_argument('-c', '--threshold', type=float, default=0.5,
                       help='Confidence threshold for predictions')
    parser.add_argument('-d', '--device', choices=['auto', 'cpu', 'gpu'], default='auto',
                       help='Computation device (auto/cpu/gpu)')
    parser.add_argument('-t', '--threads', type=int, default=8,
                       help='Number of parallel threads')
    parser.add_argument('-b', '--batch_size', type=int, default=32,
                       help='Batch size for model inference')
    parser.add_argument('-w', '--num_workers', type=int, default=2,
                       help='Number of data loader workers')
    parser.add_argument('--strict', default=False, action='store_true',
                       help='Enable strict mode. Default: False')
    parser.add_argument('--sensitive', default=False, action='store_true',
                       help='Enable sensitive mode. Default: False')
    parser.add_argument('--save_temps', default=False, action='store_true',
                       help='Save temporary files. Default: False')
    if '--version' in sys.argv:
        show_version()
    args = parser.parse_args()
    if args.strict:
        args.mapq = 60
    if args.sensitive:
        args.mapq = 0
    # Handle version argument
    if args.version:
        show_version()
    
    # Create and execute workflow
    workflow = Deep_eccScanWorkflow(args)
    
    try:
        success = workflow.run()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\nWorkflow interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nUnexpected workflow error: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()