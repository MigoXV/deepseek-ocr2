"""
API 工具函数 - 图片加载和编解码
"""

import base64
import logging
from io import BytesIO

from fastapi import HTTPException
from PIL import Image, ImageOps
from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam

logger = logging.getLogger(__name__)


def decode_base64_image(data_uri: str) -> Image.Image:
    """
    从 base64 data URI 解码图片

    Args:
        data_uri: Base64 编码的图片，格式: data:image/...;base64,...

    Returns:
        PIL.Image.Image: 解码后的图片对象

    Raises:
        HTTPException: 当解码失败时抛出 400 错误
    """
    try:
        # 解析 data URI
        if data_uri.startswith("data:"):
            # 格式: data:image/png;base64,iVBORw0KGgo...
            header, base64_data = data_uri.split(",", 1)
        else:
            # 直接是 base64 字符串
            base64_data = data_uri

        # 解码 base64
        image_bytes = base64.b64decode(base64_data)
        image = Image.open(BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")
        return image
    except Exception as e:
        logger.error(f"Failed to decode base64 image: {e}")
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")


def extract_image(message: ChatCompletionMessageParam) -> Image.Image:
    """
    从 ChatCompletionMessageParam 消息中提取图片

    Args:
        message: OpenAI 格式的消息对象

    Returns:
        PIL.Image.Image: 提取并解码后的图片对象
    """
    content = list(message["content"])
    content = [item for item in content if item.get("type") == "image_url"][0]
    image = content.get("image_url", {}).get("url", "")
    image = decode_base64_image(image)
    return image
