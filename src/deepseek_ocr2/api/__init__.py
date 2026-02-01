"""
DeepSeek OCR2 API 模块

提供 OpenAI 兼容的 REST API
"""

from fastapi import APIRouter

from .v1 import router as v1_router

# 创建主路由
router = APIRouter()

# 注册 v1 版本路由
router.include_router(v1_router, prefix="/v1")
