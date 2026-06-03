import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import pandas as pd
import numpy as np
import argparse
import sys,os,re,time,psutil
import multiprocessing
import warnings
from typing import List, Tuple, Optional

def get_peak_memory():
    """
    Get peak memory usage of the current process in MB.
    
    Returns:
        float: Peak memory usage in megabytes
    """
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024  # Convert to MB
    
# Model
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim)
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, N, C)
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x
        
class CNNWithTransformer(nn.Module):
    def __init__(self, dropout_rate=0.5):
        super().__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5, padding=2),  
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, padding=2), 
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8, 8))  
        )
        self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(64, 64 // 16, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64 // 16, 64, kernel_size=1),
                nn.Sigmoid()
            )
        

        self.num_heads = 8
        self.embed_dim = 64  
        self.transformer = TransformerBlock(embed_dim=self.embed_dim, num_heads=self.num_heads, ff_dim=128)
        self.pos_embed = nn.Parameter(torch.randn(1, 64, self.embed_dim) * 0.02)
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)  

        hidden_size = 128
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.embed_dim, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate/2),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )

    def forward(self, x):

        x = self.conv_block1(x)
        x = self.conv_block2(x)          
        x = x * self.channel_attention(x)  
        
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  

        x = x + self.pos_embed

        x = self.transformer(x)           
        
        x = x.transpose(1, 2)             
        x = self.global_pool(x).squeeze(-1)  

        out = self.classifier(x)
        return out


# Custom dataset for image loading
class ImageDataset(Dataset):
    def __init__(self, file_path: str, transform=None):
        self.data = self._load_data(file_path)
        self.transform = transform
    
    def _load_data(self, file_path: str) -> List[dict]:
        """Load data from tab-separated file"""
        data = []
        try:
            with open(file_path, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:  # Skip empty lines
                        continue
                    
                    sample_info = line.split("\t")
                    if len(sample_info) >= 6:
                        data.append({
                            'sample': sample_info[0],
                            'left_DRP': sample_info[1],
                            'right_DRP': sample_info[2],
                            'left_SR': sample_info[3],
                            'right_SR': sample_info[4],
                            'path': sample_info[5]
                        })
                    else:
                        warnings.warn(f"Line {line_num} has insufficient fields: {line}")
        except Exception as e:
            raise IOError(f"Failed to load data file {file_path}: {e}")
        
        if not data:
            raise ValueError(f"No valid data found in {file_path}")
            
        return data
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, List]:
        """Get a single sample by index"""
        item = self.data[idx]
        
        # Load image
        try:
            image = Image.open(item['path']).convert('RGB')
        except Exception as e:
            warnings.warn(f"Cannot load image {item['path']}: {e}")
            # Return black image as fallback
            image = Image.new('RGB', (256, 256), color='black')
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        # Return image and metadata
        return image, [
            item['sample'],
            item['left_DRP'],
            item['right_DRP'],
            item['left_SR'],
            item['right_SR']
        ]


def load_model(model_path: str, device: torch.device) -> nn.Module:
    """
    Load a trained model from checkpoint
    
    Args:
        model_path: Path to the model checkpoint
        device: Target device (cpu or cuda)
    
    Returns:
        Loaded model in evaluation mode
    """
    try:
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, nn.DataParallel):
            model = checkpoint.module
        elif isinstance(checkpoint, dict):
            # Check for state_dict key
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                # Assume it's the state_dict itself
                state_dict = checkpoint
            
            model = CNNWithTransformer()
            model.load_state_dict(state_dict)
        else:
            # Assume checkpoint is the model itself
            model = checkpoint
        
        # Move to device and set to eval mode
        model.to(device)
        model.eval()
        
        print(f"✓ Successfully loaded model from: {model_path}")
        return model
        
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        raise


def predict(model: nn.Module, 
            dataloader: DataLoader, 
            device: torch.device, 
            threshold: float = 0.5) -> Tuple[List, ...]:
    """
    Run inference using the model
    
    Args:
        model: Trained model
        dataloader: DataLoader with input data
        device: Computation device
        threshold: Classification threshold
    
    Returns:
        Tuple containing predictions and metadata
    """
    model.eval()
    
    # Initialize lists to store results
    all_predictions = []
    all_probabilities = []
    all_samples = []
    all_left_DRP = []
    all_right_DRP = []
    all_left_SR = []
    all_right_SR = []
    
    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Predicting", unit="batch")
        
        for images, batch_info in progress_bar:
            images = images.to(device)
            
            # Forward pass
            outputs = model(images)
            probabilities = outputs.cpu().numpy().flatten()
            
            # Apply threshold for binary classification
            predictions = (probabilities > threshold).astype(int)
            
            # Extract metadata from batch
            samples = batch_info[0]
            left_DRP = batch_info[1]
            right_DRP = batch_info[2]
            left_SR = batch_info[3]
            right_SR = batch_info[4]
            
            # Collect results
            all_predictions.extend(predictions.tolist())
            all_probabilities.extend(probabilities.tolist())
            all_samples.extend(samples)
            all_left_DRP.extend(left_DRP)
            all_right_DRP.extend(right_DRP)
            all_left_SR.extend(left_SR)
            all_right_SR.extend(right_SR)
    
    return (all_samples, all_left_DRP, all_right_DRP, 
            all_left_SR, all_right_SR, all_probabilities, all_predictions)


def setup_device(use_gpu: bool = False, num_threads: Optional[int] = None) -> torch.device:
    """
    Configure computation device and optimize settings
    
    Args:
        use_gpu: Whether to use GPU if available
        num_threads: Number of CPU threads (None = auto)
    
    Returns:
        Configured torch device
    """
    # Select device
    if use_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        device = torch.device('cpu')
        print("✓ Using CPU")
    
    # Configure CPU threads
    if num_threads is None:
        num_threads = multiprocessing.cpu_count()
    
    torch.set_num_threads(num_threads)
    torch.set_num_interop_threads(num_threads)
    print(f"  CPU threads: {num_threads}")
    
    return device

def run_predict(model_path: str, input_file: str, output_file: str, str_device: str,
                batch_size: int = 32, threshold: float = 0.5,
                num_threads: Optional[int] = None,
                num_workers: int = 2) -> Tuple[str, pd.DataFrame]:
    """
    Main function to run the prediction pipeline.
    
    This function orchestrates the complete prediction workflow:
    1. Set up computation device (CPU/GPU)
    2. Load the trained model
    3. Prepare input data
    4. Run predictions using the model
    5. Save results to output file
    
    Args:
        model_path (str): Path to the trained model checkpoint (.pth file)
        input_file (str): Path to input data file (TSV format with image paths)
        output_file (str): Path to output prediction results file
        str_device (str): Computation device selection (default: auto)
        batch_size (int): Batch size for inference (default: 32)
        threshold (float): Classification threshold (0-1, default: 0.5)
        num_threads (int): Number of CPU threads to use (None = auto, default: None)
        num_workers (int): Number of data loader workers (default: 2)
    
    Returns:
        tuple: A tuple containing:
            - output_file (str): Path to the saved prediction results file
            - results_df (pd.DataFrame): DataFrame containing prediction results
    
    Raises:
        FileNotFoundError: If model file or input file does not exist
        ValueError: If input data is invalid or parameters are out of range
        RuntimeError: If model loading or prediction fails
    
    """
    # Record start time for performance monitoring
    start_time = time.time()
    # Validate input parameters
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    if not 0 <= threshold <= 1:
        raise ValueError(f"Threshold must be between 0 and 1, got {threshold}")
    
    if batch_size <= 0:
        raise ValueError(f"Batch size must be positive, got {batch_size}")
    
    if num_workers < 0:
        raise ValueError(f"Number of workers cannot be negative, got {num_workers}")
    
    print("=" * 60)
    print("CNN Model Inference Pipeline")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Input: {input_file}")
    print(f"Output: {output_file}")
    print(f"Number of threads: {num_threads}")
    print(f"Threshold: {threshold}")
    print(f"Batch size: {batch_size}")
    print("=" * 60)
    
    try:
        # Step 1: Configure computation device
        print("\n[Step 1] Setting up computation device...")
        use_gpu = (str_device == 'gpu') or (str_device == 'auto' and torch.cuda.is_available())
        device = setup_device(use_gpu, num_threads)
        
        # Step 2: Load trained model
        print("\n[Step 2] Loading model...")
        model = load_model(model_path, device)
        
        # Step 3: Prepare input data
        print(f"\n[Step 3] Preparing data from: {input_file}")
        transform = transforms.Compose([
            transforms.Resize((256, 256)),  # Match training size
            transforms.ToTensor()
        ])
        
        dataset = ImageDataset(input_file, transform=transform)
        print(f"✓ Loaded {len(dataset)} samples")
        
        # Create data loader
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_gpu  # Faster data transfer to GPU
        )
        
        # Step 4: Run predictions
        print(f"\n[Step 4] Running predictions...")
        results = predict(model, dataloader, device, threshold)
        
        # Step 5: Create and save results dataframe
        print(f"\n[Step 5] Saving results...")
        results_df = pd.DataFrame({
            'eccDNA_id': results[0],
            'left_DRP': results[1],
            'right_DRP': results[2],
            'left_SR': results[3],
            'right_SR': results[4],
            'Probability': results[5],
            'Predicted_Label': results[6]
        })
        
        # Ensure output directory exists
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        # Save results to file
        results_df.to_csv(output_file, sep='\t', index=False, float_format='%.6f')
        # Calculate statistics
        total_samples = len(results_df)
        positive_samples = results_df['Predicted_Label'].sum()
        positive_rate = positive_samples / total_samples * 100 if total_samples > 0 else 0
        # Print summary
        print(f"\n{'='*60}")
        print("Prediction completed successfully!")
        print(f"✓ Results saved to: {output_file}")
        print(f"✓ Total samples: {total_samples}")
        print(f"✓ Positive predictions: {positive_samples} ({positive_rate:.1f}%)")
        # Calculate performance metrics
        end_time = time.time()
        total_time = end_time - start_time
        peak_memory = get_peak_memory()
        print(f"Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        print(f"Peak memory usage: {peak_memory:.2f} MB")
        print(f"{'='*60}")
        
        return output_file, results_df
        
    except KeyboardInterrupt:
        print("\n⚠ Prediction interrupted by user")
        raise
    except Exception as e:
        print(f"\n✗ Prediction failed: {e}")
        raise

def main() -> int:
    """
    Command-line interface for the prediction pipeline.
    
    Returns:
        int: Exit code (0 for success, 1 for error)
    """
    parser = argparse.ArgumentParser(
        description='Run predictions using trained CNN model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # Required arguments
    parser.add_argument('-m', '--model_path', type=str, required=True,
                       help='Path to trained model (.pth file)')
    # Optional arguments
    parser.add_argument('-i', '--input_file', type=str, default='dataset1_50X.tsv',
                       help='Input data file path (TSV format)')
    parser.add_argument('-o', '--output_file', type=str, default='predictions.tsv',
                       help='Output file path for predictions')
    parser.add_argument('-b', '--batch_size', type=int, default=32,
                       help='Batch size for inference')
    parser.add_argument('-c', '--threshold', type=float, default=0.5,
                       help='Classification threshold (0-1)')
    parser.add_argument('-d', '--device', choices=['auto', 'cpu', 'gpu'], default='auto',
                       help='Computation device selection')
    parser.add_argument('-t', '--num_threads', type=int,
                       help='Number of CPU threads (default: CPU cores)')
    parser.add_argument('-w', '--num_workers', type=int, default=2,
                       help='Number of data loader workers')
    
    args = parser.parse_args()
    
    try:
        # Run prediction using the new function
        output_file, results_df = run_predict(
            model_path=args.model_path,
            input_file=args.input_file,
            output_file=args.output_file,
            str_device=args.device,
            batch_size=args.batch_size,
            threshold=args.threshold,
            num_threads=args.num_threads,
            num_workers=args.num_workers
        )
        
        return 0
        
    except FileNotFoundError as e:
        print(f"\n✗ File not found: {e}")
        return 1
    except ValueError as e:
        print(f"\n✗ Invalid parameter: {e}")
        return 1
    except KeyboardInterrupt:
        print("\n✗ Prediction interrupted by user")
        return 1
    except Exception as e:
        print(f"\n✗ Execution failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())