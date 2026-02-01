"""
DeepSeek OCR2 API v1 模块
"""

from fastapi import APIRouter

from .endpoinit import router as chat_router

# 创建 v1 版本路由
router = APIRouter()

# 注册 chat 路由
router.include_router(chat_router, prefix="/chat", tags=["Chat"])
