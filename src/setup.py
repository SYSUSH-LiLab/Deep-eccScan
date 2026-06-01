#!/usr/bin/env python3
"""
Deep-eccScan installation script.
"""

from setuptools import setup, find_packages

setup(
    name="deep-eccscan",
    version="1.0",
    author="Li-Lab",
    description="Automated pipeline for detecting extrachromosomal circular DNA (eccDNA)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-lab/deep-eccscan",  # 替换为实际仓库地址
    packages=find_packages("src"),
    package_dir = {"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "numpy",
        "pandas",
        "pysam",
        "Pillow",
    ],
    scripts=['src/Deep-eccScan'],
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
