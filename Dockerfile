FROM  registry.cn-hangzhou.aliyuncs.com/migo-dl/vllm:0-8-5-torch260-cu118

# 拷贝必要的文件以安装依赖
COPY pyproject.toml poetry.lock README.md ./
RUN mkdir -p src/deepseek_ocr2 && \
    touch src/deepseek_ocr2/__init__.py && \
    poetry install --no-root

ENV TRITON_PTXAS_PATH=/usr/local/cuda-11.8/bin/ptxas
ENV VLLM_USE_V1=0
ENV CUDA_VISIBLE_DEVICES=0
ENV PYTHONPATH=/app

# 拷贝源代码文件
COPY . .

# 安装当前包
RUN poetry install

# 暴露 gRPC 服务端口
EXPOSE 8000

# 默认入口
CMD ["poetry", "run", "python", "-m", "deepseek_ocr2.commands.app"]
