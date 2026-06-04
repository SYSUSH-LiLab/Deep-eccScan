# 使用 Ubuntu 22.04 作为基础镜像
FROM ubuntu:22.04

# 避免安装过程中出现交互提示
ENV DEBIAN_FRONTEND=noninteractive

# 安装必要的系统工具
RUN apt-get update && apt-get install -y \
    wget \
    bzip2 \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

# 安装 Miniconda3
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    /bin/bash /tmp/miniconda.sh -b -p /opt/conda && \
    rm /tmp/miniconda.sh

# 将 conda 加入 PATH
ENV PATH /opt/conda/bin:$PATH

# 接受 conda defaults 频道的服务条款
RUN conda config --set always_yes yes && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
    
# 克隆 Deep-eccScan 仓库（包含 environment.yml 和所有源代码）
WORKDIR /opt
RUN git clone https://github.com/SYSUSH-LiLab/Deep-eccScan.git

WORKDIR /opt/Deep-eccScan

# 使用 environment.yml 创建 conda 环境
RUN conda env create -f environment.yml

# 在新建的环境中安装 Deep-eccScan 包
RUN /opt/conda/envs/Deep-eccScan/bin/pip install . --no-deps

# 设置默认环境，使 Deep-eccScan 命令可直接使用
ENV PATH /opt/conda/envs/Deep-eccScan/bin:$PATH

# 容器入口
ENTRYPOINT ["Deep-eccScan"]
CMD ["--help"]
