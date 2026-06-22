# Deep-eccScan
**Deep-eccScan: a deep learning-powered bioinformatics framework tailored for single-nucleotide resolution eccDNA discovery from rolling-circle amplification (RCA) short-read sequencing datasets.**

- **Version:** v1.0
- **Author:** Li-Lab
- **License:** MIT

---

## Overview

Deep-eccScan is a four‑step pipeline that identifies eccDNA from sorted and indexed BAM files of paired-end (short-read) sequencing data aligned with BWA or minimap2:

1. **Candidate Extraction** – Scans the BAM for split reads and discordant read pairs to define candidate eccDNA regions.
2. **Image Generation** – Converts each candidate region into a coverage‑depth image that captures the circular structure pattern.
3. **Deep Learning Prediction** – A CNN‑Transformer model evaluates the images and assigns a confidence score.
4. **Result Filtering** – Applies user‑defined thresholds on confidence, coverage and supporting reads to produce the final high‑confidence eccDNA set.

![](./data/Image.png)
---

## Installation

### Requirements

- Python ≥ 3.8
- [PyTorch](https://pytorch.org/) 
- [pysam](https://pypi.org/project/pysam/)
- [numpy](https://numpy.org/)
- [pandas](https://pandas.pydata.org/)

### Installation (Conda)

Create a dedicated conda environment and install Deep-eccScan:

```bash
git clone https://github.com/SYSUSH-LiLab/Deep-eccScan.git
cd Deep-eccScan
conda env create --name Deep-eccScan --file environment.yml
conda activate Deep-eccScan
pip install .
```

### Quick Start
```bash
Deep-eccScan \
    -i sample.bam \
    -m model.pth \
    -o ./results \
    -p sample_name \
    -t 8
```


### Installation (Docker / Singularity)

You can run Deep-eccScan in a containerised environment using either Docker or Singularity.

#### Docker

**1. Load the pre‑built image from an archive**
The ready‑to‑use Docker image is available as a compressed archive at:  
[Drive Google](https://drive.google.com/file/d/1I-yORy5K4ytN6EMyJ35cISj1y5Vch2kp/view?usp=drive_link)

Download the `deep-eccscan.tar.gz` file, then decompress and load it:

```bash
gunzip deep-eccscan.tar.gz
docker load -i deep-eccscan.tar
```

**2. (Alternative) Build the image from source**

```bash
git clone https://github.com/SYSUSH-LiLab/Deep-eccScan.git
cd Deep-eccScan
docker build -t deep-eccscan .
```
**3. Run the container**
```bash
docker run --rm -v /your/data:/data deep-eccscan \
    -i /data/sample.bam \
    -m /data/model.pth \
    -o /data/output \
    -p sample \
    -t 8
```

#### Singularity (Apptainer)
**1. Build from a Docker archive**
```bash
singularity build Deep-eccScan.sif docker-archive://deep-eccscan.tar
```
**2. (Alternative) Build from the provided definition file**
```bash
singularity build Deep-eccScan.sif Deep-eccScan.def
```
**3. Run the container**
```bash
singularity exec --bind /your/data:/data Deep-eccScan.sif Deep-eccScan \
    -i /data/sample.bam \
    -m /data/model.pth \
    -o /data/output \
    -p sample \
    -t 8
```

### Command Line Options
### Required arguments

| Option | Description |
|--------|-------------|
| `-i`, `--input-bam` | Input BAM file (sorted and indexed) |
| `-m`, `--model_path` | Path to the trained model (`.pth` file) |
| `-o`, `--output-dir` | Directory for all output files |
| `-p`, `--prefix` | Prefix for output file names |

### Filtering & detection options

| Option | Default | Description |
|--------|---------|-------------|
| `-q`, `--mapq` | 20 | Minimum mapping quality |
| `-L`, `--maxLength` | 500000 | Maximum eccDNA length (bp) |
| `-M`, `--Merged_threshold` | 10 | Merge distance for candidate positions (bp) |
| `-c`, `--threshold` | 0.5 | Confidence threshold for prediction (0‑1) |
| `-S`, `--split` | 1 | Minimum split reads required to report an eccDNA |
| `-D`, `--discordant` | 0 | Minimum discordant read pairs required |
| `-N`, `--mean_coverage` | 2 | Minimum mean coverage across the circle |
| `-n`, `--no_coverage` | False | Skip coverage computation (faster but less filtering) |
| `-k`, `--keepMT` | False | Keep mitochondrial eccDNA candidates |
| `--strict` | False | Enforce strict filtering (MAPQ ≥ 60) |
| `--sensitive` | False | Sensitive mode (MAPQ = 0, more candidates) |

### Computation & performance

| Option | Default | Description |
|--------|---------|-------------|
| `-t`, `--threads` | 8 | Number of CPU threads |
| `-d`, `--device` | auto | Compute device: `auto`, `cpu`, or `gpu` |
| `-b`, `--batch_size` | 32 | Batch size for model inference |
| `-w`, `--num_workers` | 2 | Data loader workers |

### Other

| Option | Description |
|--------|-------------|
| `--version` | Show version and exit |

## Output Files

| File | Description |
|------|-------------|
| `{prefix}_eccDNA_candidates_final.bed` | All candidate regions before filtering |
| `{prefix}_eccDNA_candidates_final_annotation.tsv` | Detailed annotation of candidates (split/discordant counts, coverage) |
| `images/` | PNG images of candidate regions |
| `images/image_metadata.txt` | Map of image file names to genomic intervals |
| `{prefix}_predictions.tsv` | Model predictions for every candidate |
| `{prefix}_predictions_positive.bed` | **Final high‑confidence eccDNA calls** |

### Final BED file columns (`{prefix}_predictions_positive.bed`)

| Column | Name | Description |
|--------|------|-------------|
| 1 | `chrom` | Chromosome / contig name |
| 2 | `start` | Start position |
| 3 | `end` | End position |
| 4 | `length` | Region length in base pairs |
| 5 | `coverage` | Mean read coverage across the eccDNA region |
| 6 | `left_DRP` | Number of discordant read pairs supporting the left breakpoint |
| 7 | `right_DRP` | Number of discordant read pairs supporting the right breakpoint |
| 8 | `left_SR` | Number of split reads supporting the left breakpoint |
| 9 | `right_SR` | Number of split reads supporting the right breakpoint |
| 10 | `score` | Model confidence score (0‑1) |

## Example Workflows


### Basic run with GPU and strict filtering
```bash
Deep-eccScan \
    -i /data/sample.bam \
    -m /models/eccdna_model.pth \
    -o /output/sample1 \
    -p sample1 \
    -t 16 \
    -d gpu \
    --strict \
    -c 0.7 \
    -S 2 -D 1 -N 3
```
### Quick run with sensitive model
```bash
Deep-eccScan \
    -i sample.bam \
    -m model.pth \
    -o ./quick \
    -p test \
    --sensitive \
    --no_coverage \
    -t 4
```
---

## FAQ

**Q: My BAM file is not sorted or indexed.**  
A: Deep-eccScan requires a coordinate-sorted, indexed BAM file. Run:
```bash
samtools sort -o sample.sorted.bam sample.bam
samtools index sample.sorted.bam
```

**Q: How do I choose between `--strict` and `--sensitive`?**  
A: `--strict` (MAPQ ≥ 60) reduces false positives but may miss some eccDNAs. Use it for well-mapped genomes. `--sensitive` (MAPQ = 0) captures more candidates at the cost of higher false-positive rate — ideal for difficult-to-map regions.

**Q: Can I use Deep-eccScan without a GPU?**  
A: Yes. Set `-d cpu` (or omit `--device` since `auto` falls back to CPU). GPU acceleration significantly speeds up the CNN‑Transformer inference step.

---

## Citation

If you use Deep-eccScan in your research, please cite:

> _[Insert publication reference here]_

---

## License

This project is licensed under the [MIT License](LICENSE).
