"""
DeepSeek OCR2 推理器模块

本模块提供了 DeepSeek OCR2 模型的推理封装类，基于 vLLM 引擎实现高效的异步推理。
vLLM 是一个高性能的大语言模型推理引擎，支持连续批处理和 PagedAttention 等优化技术。
"""

import time
from typing import Optional

# vLLM 相关导入
# AsyncLLMEngine: vLLM 的异步推理引擎，支持高并发请求处理
# SamplingParams: 采样参数配置，控制文本生成的行为（温度、最大token数等）
from vllm import AsyncLLMEngine, SamplingParams

# AsyncEngineArgs: 异步引擎的配置参数类，用于设置模型路径、数据类型、并行策略等
from vllm.engine.arg_utils import AsyncEngineArgs

# ModelRegistry: vLLM 的模型注册表，用于注册自定义模型架构
from vllm.model_executor.models.registry import ModelRegistry

# 导入自定义的 DeepSeek OCR2 模型类
from deepseek_ocr2.models.model import DeepseekOCR2ForCausalLM

# 将自定义模型注册到 vLLM 的模型注册表中
# 这样 vLLM 就能识别并加载 "DeepseekOCR2ForCausalLM" 架构的模型
ModelRegistry.register_model("DeepseekOCR2ForCausalLM", DeepseekOCR2ForCausalLM)


class DeepseekOCR2Inferencer:
    """
    DeepSeek OCR2 模型推理器
    
    这个类封装了 vLLM 推理引擎，提供了简洁的接口来进行 OCR 模型推理。
    支持多模态输入（文本+图像），并实现了流式输出功能。
    
    使用示例:
        ```python
        # 创建推理器
        inferencer = DeepseekOCR2Inferencer(model_path="/path/to/model")
        
        # 执行推理
        result = await inferencer.generate(prompt="<image>\nOCR this image.", image=image_features)
        ```
    
    主要特性:
        - 懒加载: 引擎在首次调用 generate 时才会初始化，节省资源
        - 流式输出: 支持实时打印生成的文本
        - N-gram 防重复: 内置防止重复生成的机制
        - 灵活配置: 支持自定义模型参数、采样参数等
    """

    def __init__(
        self,
        model_path: str,
        dtype: str = "bfloat16",
        max_model_len: int = 8192,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.4,
        enforce_eager: bool = False,
        trust_remote_code: bool = True,
        ngram_size: int = 20,
        window_size: int = 90,
        whitelist_token_ids: Optional[set] = None,
    ):
        """
        初始化推理器
        
        Args:
            model_path (str): 模型文件的路径，可以是本地路径或 HuggingFace 模型ID
            
            dtype (str): 模型的数据类型，默认 "bfloat16"
                - "bfloat16": 脑浮点格式，精度和速度的平衡选择
                - "float16": 半精度浮点，内存占用更小
                - "float32": 全精度浮点，精度最高但内存占用大
                
            max_model_len (int): 模型支持的最大序列长度，默认 8192
                这个值决定了输入+输出的最大 token 数量
                
            tensor_parallel_size (int): 张量并行的 GPU 数量，默认 1
                设置大于 1 时，模型会被分割到多个 GPU 上并行计算
                
            gpu_memory_utilization (float): GPU 显存利用率，默认 0.4 (40%)
                vLLM 会预分配这个比例的显存用于 KV Cache
                值越高，能处理的并发请求越多，但要注意不要 OOM
                
            enforce_eager (bool): 是否强制使用 eager 模式，默认 False
                True: 使用 PyTorch 的 eager 执行模式，便于调试
                False: 使用 CUDA Graph 等优化，性能更好
                
            trust_remote_code (bool): 是否信任远程代码，默认 True
                加载 HuggingFace 模型时，是否执行模型仓库中的自定义代码
                
            ngram_size (int): N-gram 防重复的 N 值，默认 20
                检测最近生成的 N 个 token 是否重复
                
            window_size (int): 防重复检测的窗口大小，默认 90
                在最近的 window_size 个 token 中检测重复
                
            whitelist_token_ids (set): 白名单 token ID 集合
                这些 token 不会被防重复机制过滤
                默认包含 {128821, 128822}，即 <td> 和 </td> 标签
                因为表格中这些标签需要重复出现
        """
        # 保存模型配置参数
        self.model_path = model_path
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.enforce_eager = enforce_eager
        self.trust_remote_code = trust_remote_code
        
        # NoRepeatNGram 防重复参数
        # 这个机制防止模型陷入重复生成同样内容的循环
        self.ngram_size = ngram_size
        self.window_size = window_size
        # 白名单中的 token 允许重复（如表格的 <td></td> 标签）
        self.whitelist_token_ids = whitelist_token_ids or {128821, 128822}
        
        # 推理引擎实例，使用懒加载模式
        # 只有在第一次调用 generate() 时才会真正创建引擎
        self.engine: Optional[AsyncLLMEngine] = None

    def _create_engine(self) -> AsyncLLMEngine:
        """
        创建 vLLM 异步推理引擎
        
        这是一个内部方法，用于初始化 vLLM 的 AsyncLLMEngine。
        引擎创建是一个耗时操作，包括模型加载、权重初始化等。
        
        Returns:
            AsyncLLMEngine: 初始化完成的异步推理引擎实例
        """
        # 配置引擎参数
        engine_args = AsyncEngineArgs(
            model=self.model_path,  # 模型路径
            # hf_overrides 用于覆盖 HuggingFace config 中的设置
            # 这里强制指定使用我们自定义的模型架构
            hf_overrides={"architectures": ["DeepseekOCR2ForCausalLM"]},
            dtype=self.dtype,  # 数据类型
            max_model_len=self.max_model_len,  # 最大序列长度
            enforce_eager=self.enforce_eager,  # 是否使用 eager 模式
            trust_remote_code=self.trust_remote_code,  # 是否信任远程代码
            tensor_parallel_size=self.tensor_parallel_size,  # 张量并行度
            gpu_memory_utilization=self.gpu_memory_utilization,  # GPU 显存利用率
        )
        # 从配置参数创建引擎实例
        return AsyncLLMEngine.from_engine_args(engine_args)

    def _create_sampling_params(
        self,
        temperature: float = 0.0,
        max_tokens: int = 8192,
        skip_special_tokens: bool = False,
    ) -> SamplingParams:
        """
        创建采样参数配置
        
        采样参数控制了文本生成的行为，包括随机性、长度限制等。
        
        Args:
            temperature (float): 采样温度，默认 0.0
                - 0.0: 贪婪解码，每次选择概率最高的 token（确定性输出）
                - 0.1-0.7: 较低随机性，输出较为稳定
                - 0.8-1.0: 中等随机性，输出更多样
                - >1.0: 高随机性，可能产生不连贯的输出
                
            max_tokens (int): 最大生成 token 数，默认 8192
                生成的文本长度上限，达到后会停止生成
                
            skip_special_tokens (bool): 是否跳过特殊 token，默认 False
                True: 输出中不包含特殊标记（如 <eos>, <pad> 等）
                False: 保留所有 token，包括特殊标记
                
        Returns:
            SamplingParams: 配置好的采样参数对象
        """
        # 延迟导入 NoRepeatNGramLogitsProcessor
        # 这样做是为了避免循环依赖问题
        from deepseek_ocr2.process.ngram_norepeat import NoRepeatNGramLogitsProcessor
        
        # 创建 logits 处理器列表
        # NoRepeatNGramLogitsProcessor 会在生成时修改 logits，
        # 降低重复 n-gram 的概率，防止模型陷入重复循环
        logits_processors = [
            NoRepeatNGramLogitsProcessor(
                ngram_size=self.ngram_size,      # N-gram 的 N 值
                window_size=self.window_size,    # 检测窗口大小
                whitelist_token_ids=self.whitelist_token_ids,  # 白名单 token
            )
        ]
        
        # 创建并返回采样参数
        return SamplingParams(
            temperature=temperature,  # 采样温度
            max_tokens=max_tokens,    # 最大生成 token 数
            logits_processors=logits_processors,  # logits 处理器
            skip_special_tokens=skip_special_tokens,  # 是否跳过特殊 token
        )

    async def generate(
        self,
        prompt: str,
        image=None,
        temperature: float = 0.0,
        max_tokens: int = 8192,
        skip_special_tokens: bool = False,
        stream_print: bool = True,
    ) -> str:
        """
        执行模型推理，生成文本
        
        这是推理器的核心方法，支持纯文本和多模态（文本+图像）输入。
        使用异步生成器实现流式输出，可以在生成过程中实时看到结果。
        
        Args:
            prompt (str): 输入的提示文本
                对于 OCR 任务，通常包含 "<image>" 占位符和指令
                例如: "<image>\n<|grounding|>OCR this image."
                
            image: 图像特征数据（可选）
                经过预处理的图像特征，由 DeepseekOCR2Processor 生成
                如果 prompt 中包含 "<image>"，则必须提供此参数
                
            temperature (float): 采样温度，默认 0.0（贪婪解码）
            
            max_tokens (int): 最大生成 token 数，默认 8192
            
            skip_special_tokens (bool): 是否跳过特殊 token，默认 False
            
            stream_print (bool): 是否流式打印输出，默认 True
                True: 生成过程中实时打印到控制台
                False: 静默生成，只返回最终结果
                
        Returns:
            str: 模型生成的完整文本
            
        Raises:
            ValueError: 当 prompt 为空时抛出
            
        工作流程:
            1. 懒加载检查：如果引擎未初始化，先创建引擎
            2. 创建采样参数
            3. 构建请求（纯文本或多模态）
            4. 调用引擎的异步生成器
            5. 流式收集输出并可选地实时打印
            6. 返回完整的生成文本
        """
        # ===== 步骤1: 懒加载引擎 =====
        # 只有在第一次调用时才创建引擎，节省启动时间和资源
        if self.engine is None:
            self.engine = self._create_engine()
        
        # ===== 步骤2: 创建采样参数 =====
        sampling_params = self._create_sampling_params(
            temperature=temperature,
            max_tokens=max_tokens,
            skip_special_tokens=skip_special_tokens,
        )
        
        # 生成唯一的请求 ID，用于追踪和管理请求
        request_id = f"request-{int(time.time())}"
        
        # 用于流式打印时记录已打印的长度
        printed_length = 0
        final_output = ""
        
        # ===== 步骤3: 构建请求 =====
        # 根据是否有图像输入，构建不同格式的请求
        if image and "<image>" in prompt:
            # 多模态请求：包含文本提示和图像数据
            request = {"prompt": prompt, "multi_modal_data": {"image": image}}
        elif prompt:
            # 纯文本请求
            request = {"prompt": prompt}
        else:
            raise ValueError("prompt is none!")
        
        # ===== 步骤4 & 5: 流式生成并收集输出 =====
        # engine.generate() 返回一个异步生成器
        # 每次迭代返回当前的生成状态（包含已生成的所有文本）
        async for request_output in self.engine.generate(
            request, sampling_params, request_id
        ):
            if request_output.outputs:
                # 获取当前已生成的完整文本
                full_text = request_output.outputs[0].text
                
                if stream_print:
                    # 计算新增的文本部分并打印
                    new_text = full_text[printed_length:]
                    print(new_text, end="", flush=True)
                    printed_length = len(full_text)
                
                # 更新最终输出
                final_output = full_text
        
        # 流式打印完成后换行
        if stream_print:
            print("\n")
        
        # ===== 步骤6: 返回完整结果 =====
        return final_output

    async def __aenter__(self):
        """
        异步上下文管理器入口
        
        支持 async with 语法:
            async with DeepseekOCR2Inferencer(...) as inferencer:
                result = await inferencer.generate(...)
        """
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """
        异步上下文管理器出口
        
        在退出 async with 块时调用，可用于清理资源。
        目前 vLLM 引擎的清理由其内部管理。
        
        Args:
            exc_type: 异常类型（如果有）
            exc_val: 异常值（如果有）
            exc_tb: 异常追踪信息（如果有）
        """
        # 预留资源清理逻辑
        pass
