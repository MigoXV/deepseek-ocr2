"""
DeepSeek OCR2 FastAPI 服务入口

提供 OpenAI 兼容的 REST API 服务
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from deepseek_ocr2.api import router as api_router

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def create_lifespan(model_path: str):
    """
    创建生命周期管理器工厂函数
    
    Args:
        model_path: 模型路径
    
    Returns:
        lifespan 上下文管理器
    """
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """
        应用生命周期管理

        启动时预加载推理器，关闭时清理资源
        """
        logger.info("Starting DeepSeek OCR2 API server...")
        logger.info(f"Model path: {model_path}")

        # 启动时可以预加载模型（可选）
        from deepseek_ocr2.api.depends import get_ocr_inferencer, get_ocr_processor

        # 设置 model_path 到函数属性，供 depends 使用
        get_ocr_inferencer(model_path=model_path)
        get_ocr_processor(model_path=model_path)
        logger.info("Inferencer and processor pre-loaded")

        yield

        logger.info("Shutting down DeepSeek OCR2 API server...")
    
    return lifespan


def create_app(model_path: str) -> FastAPI:
    """
    创建 FastAPI 应用实例

    Args:
        model_path: 模型路径

    Returns:
        FastAPI: 配置好的应用实例
    """
    app = FastAPI(
        title="DeepSeek OCR2 API",
        description="OpenAI 兼容的 OCR 模型 API 服务",
        version="1.0.0",
        lifespan=create_lifespan(model_path),
    )
    
    # 保存模型路径到 app.state
    app.state.model_path = model_path

    # 添加 CORS 中间件
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册 API 路由
    app.include_router(api_router)

    # 健康检查端点
    @app.get("/health")
    async def health_check():
        return {"status": "healthy"}

    # 模型列表端点（兼容 OpenAI API）
    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": "deepseek-ocr2",
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "deepseek",
                }
            ],
        }

    return app
