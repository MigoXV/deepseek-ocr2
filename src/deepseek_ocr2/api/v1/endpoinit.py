"""
FastAPI 路由 - Chat Completions API

兼容 OpenAI Chat API 格式，支持多模态输入（文本 + Base64 图片）
"""

import json
import logging
import time
import uuid
from typing import Annotated, Any, AsyncIterator, List, Optional

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import StreamingResponse
# 从 openai 库导入类型定义
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_param import \
    ChatCompletionMessageParam
from openai.types.completion_usage import CompletionUsage

from deepseek_ocr2.inferencers import DeepseekOCR2Inferencer
from deepseek_ocr2.process.image_process import DeepseekOCR2Processor

from ..depends import get_crop_mode, get_ocr_inferencer, get_ocr_processor
from ..utils import extract_image

router = APIRouter()
logger = logging.getLogger(__name__)


def get_stream_response(
    stream_iter: AsyncIterator[ChatCompletionChunk],
) -> AsyncIterator[str]:
    """
    将 ChatCompletionChunk 流转换为 SSE 格式
    """

    async def _stream():
        async for chunk in stream_iter:
            chunk_data = chunk.model_dump()
            chunk_json = json.dumps(chunk_data, ensure_ascii=False)
            yield f"data: {chunk_json}\n\n"
        yield "data: [DONE]\n\n"

    return _stream()


async def generate_stream_chunks(
    request_id: str,
    model: str,
    created: int,
    inferencer: DeepseekOCR2Inferencer,
    prompt: str,
    image_features: Any,
    temperature: float,
    max_tokens: int,
) -> AsyncIterator[ChatCompletionChunk]:
    """
    生成流式响应的 ChatCompletionChunk

    Args:
        request_id: 请求 ID
        model: 模型名称
        created: 创建时间戳
        inferencer: 推理器实例
        prompt: 文本提示
        image_features: 图像特征
        temperature: 采样温度
        max_tokens: 最大生成 token 数

    Yields:
        ChatCompletionChunk: OpenAI 格式的流式响应块
    """
    # 发送初始 chunk（包含 role）
    initial_chunk = ChatCompletionChunk(
        id=request_id,
        created=created,
        model=model,
        object="chat.completion.chunk",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(role="assistant", content=""),
                finish_reason=None,
            )
        ],
    )
    yield initial_chunk

    # 确保引擎已初始化
    if inferencer.engine is None:
        inferencer.engine = inferencer._create_engine()

    # 创建采样参数
    sampling_params = inferencer._create_sampling_params(
        temperature=temperature,
        max_tokens=max_tokens,
        skip_special_tokens=False,
    )

    # 构建请求
    if image_features and "<image>" in prompt:
        request = {"prompt": prompt, "multi_modal_data": {"image": image_features}}
    else:
        request = {"prompt": prompt}

    # 流式生成
    printed_length = 0
    gen_request_id = f"gen-{int(time.time())}"

    async for request_output in inferencer.engine.generate(
        request, sampling_params, gen_request_id
    ):
        if request_output.outputs:
            full_text = request_output.outputs[0].text
            new_text = full_text[printed_length:]

            if new_text:
                chunk = ChatCompletionChunk(
                    id=request_id,
                    created=created,
                    model=model,
                    object="chat.completion.chunk",
                    choices=[
                        ChunkChoice(
                            index=0,
                            delta=ChoiceDelta(content=new_text),
                            finish_reason=None,
                        )
                    ],
                )
                yield chunk
                printed_length = len(full_text)

    # 发送结束 chunk
    final_chunk = ChatCompletionChunk(
        id=request_id,
        created=created,
        model=model,
        object="chat.completion.chunk",
        choices=[
            ChunkChoice(
                index=0,
                delta=ChoiceDelta(),
                finish_reason="stop",
            )
        ],
    )
    yield final_chunk


@router.post("/completions")
async def create_chat_completion(
    inferencer: Annotated[DeepseekOCR2Inferencer, Depends(get_ocr_inferencer)],
    processor: Annotated[DeepseekOCR2Processor, Depends(get_ocr_processor)],
    crop_mode: Annotated[bool, Depends(get_crop_mode)],
    messages: Annotated[List[ChatCompletionMessageParam], Body(..., embed=True)],
    model: Annotated[str, Body(..., embed=True)],
    temperature: Annotated[Optional[float], Body(embed=True)] = None,
    max_tokens: Annotated[Optional[int], Body(embed=True)] = None,
    stream: Annotated[bool, Body(embed=True)] = False,
):
    logger.info(
        f"Request received: model={model}, len(messages)={len(messages)}, stream={stream}"
    )
    prompt = "<image>\n<|grounding|>OCR this image."
    try:
        # 生成请求 ID 和时间戳
        request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        # 提取图片和文本
        message = messages[-1]
        if message.get("role", "") != "user":
            raise HTTPException(
                status_code=400, detail="Last message must be from user."
            )
        image = extract_image(message)
        if not image:
            raise HTTPException(
                status_code=400, detail="No image found in the message."
            )
        images, sizes = [image], [image.size]
        logger.info(f"Decoded images: count=1 sizes={sizes}")
        # 处理图片特征
        image_features = None
        if images:
            image_features = processor.tokenize_with_images(
                images=images,
                bos=True,
                eos=True,
                cropping=crop_mode,
            )
        # 流式响应
        if stream:
            stream_iter = generate_stream_chunks(
                request_id=request_id,
                model=model,
                created=created,
                inferencer=inferencer,
                prompt=prompt,
                image_features=image_features,
                temperature=temperature or 0.0,
                max_tokens=max_tokens or 8192,
            )
            return StreamingResponse(
                get_stream_response(stream_iter),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
        # 非流式响应
        result_text = await inferencer.generate(
            prompt=prompt,
            image=image_features,
            temperature=temperature or 0.0,
            max_tokens=max_tokens or 8192,
            stream_print=False,
        )

        # 构建 OpenAI 格式的响应
        response = ChatCompletion(
            id=request_id,
            created=created,
            model=model,
            object="chat.completion",
            choices=[
                Choice(
                    index=0,
                    message=ChatCompletionMessage(
                        role="assistant",
                        content=result_text,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
            ),
        )
        return response
    except Exception as e:
        logger.error(f"Chat completion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
