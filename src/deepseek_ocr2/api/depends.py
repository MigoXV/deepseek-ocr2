"""
FastAPI 依赖注入模块

提供推理器和图像处理器的单例实例管理
"""

from functools import lru_cache
from typing import Optional

from fastapi import Request
from transformers import AutoTokenizer

from deepseek_ocr2.inferencers import DeepseekOCR2Inferencer
from deepseek_ocr2.instants import CROP_MODE
from deepseek_ocr2.process.image_process import DeepseekOCR2Processor


# ========== 单例实例管理 ==========

# 全局推理器实例
_inferencer: Optional[DeepseekOCR2Inferencer] = None

# 全局图像处理器实例
_processor: Optional[DeepseekOCR2Processor] = None

# 全局 tokenizer 实例（延迟加载）
_tokenizer: Optional[AutoTokenizer] = None
_tokenizer_model_path: Optional[str] = None


def get_tokenizer(model_path: str) -> AutoTokenizer:
    """
    获取 tokenizer 单例实例（延迟加载）
    
    Args:
        model_path: 模型路径
    
    Returns:
        AutoTokenizer: tokenizer 实例
    """
    global _tokenizer, _tokenizer_model_path
    if _tokenizer is None or _tokenizer_model_path != model_path:
        _tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        _tokenizer_model_path = model_path
    return _tokenizer


def get_ocr_inferencer(request: Request = None, model_path: str = None) -> DeepseekOCR2Inferencer:
    """
    获取 OCR 推理器单例实例
    
    使用懒加载模式，首次调用时创建实例。
    作为 FastAPI 依赖使用时，自动从 request.app.state 获取 model_path。
    也可直接传入 model_path 参数（用于 lifespan 预加载）。
    
    Args:
        request: FastAPI Request 对象（依赖注入时自动提供）
        model_path: 模型路径（直接调用时使用）
    
    Returns:
        DeepseekOCR2Inferencer: 推理器实例
    """
    global _inferencer
    if _inferencer is None:
        # 优先使用直接传入的 model_path，否则从 request.app.state 获取
        if model_path is None:
            if request is None:
                raise RuntimeError("model_path is required when inferencer is not initialized")
            model_path = request.app.state.model_path
        _inferencer = DeepseekOCR2Inferencer(model_path=model_path)
    return _inferencer


def get_ocr_processor(request: Request = None, model_path: str = None) -> DeepseekOCR2Processor:
    """
    获取图像处理器单例实例
    
    作为 FastAPI 依赖使用时，自动从 request.app.state 获取 model_path。
    也可直接传入 model_path 参数（用于 lifespan 预加载）。
    
    Args:
        request: FastAPI Request 对象（依赖注入时自动提供）
        model_path: 模型路径（直接调用时使用）
    
    Returns:
        DeepseekOCR2Processor: 图像处理器实例
    """
    global _processor
    if _processor is None:
        # 优先使用直接传入的 model_path，否则从 request.app.state 获取
        if model_path is None:
            if request is None:
                raise RuntimeError("model_path is required when processor is not initialized")
            model_path = request.app.state.model_path
        # 获取 tokenizer
        tokenizer = get_tokenizer(model_path)
        _processor = DeepseekOCR2Processor(tokenizer=tokenizer)
    return _processor


def get_crop_mode() -> bool:
    """
    获取裁剪模式配置
    
    Returns:
        bool: 是否启用裁剪模式
    """
    return CROP_MODE
