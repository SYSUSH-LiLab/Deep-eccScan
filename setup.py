#!/usr/bin/env python3
"""
Deep-eccScan installation script.
"""

from setuptools import setup, find_packages

setup(
    name="Deep-eccScan",
    version="1.0",
    author="Li-Lab",
    description="Automated pipeline for detecting extrachromosomal circular DNA (eccDNA)",
    url="https://github.com/your-lab/deep-eccscan",
    packages=find_packages("src"),
    package_dir = {"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "numpy",
        "pandas",
        "pysam",
        "Pillow",
        "torch",
        "torchvision",
    ],
    py_modules=[
                "Deep_eccScan",
                "get_SR_eccDNA_bed",
                "bed2image",
                "predict",
                "filter_eccDNA"
    ],
    entry_points={
        "console_scripts": [
            "Deep-eccScan=Deep_eccScan:main",
             ],
        },
    classifiers=[
        "Development Status :: 1 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Operating System :: POSIX :: Linux",
        "Operating System :: MacOS :: MacOS X",
    ],
    license="MIT",
    keywords="eccDNA, bioinformatics, deep-learning, sequencing",
)
