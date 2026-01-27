"""
DeepSeek OCR2 工具函数模块

本模块提供了 OCR 结果处理相关的工具函数，包括：
- 图像加载和预处理
- OCR 输出文本解析
- 检测框可视化绘制
"""

import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def load_image(image_path):
    """
    加载图片并自动校正 EXIF 方向
    
    很多手机拍摄的照片会在 EXIF 元数据中记录拍摄方向，
    而实际的像素数据可能是旋转过的。这个函数会自动校正这种情况。
    
    Args:
        image_path (str): 图片文件的路径
        
    Returns:
        PIL.Image: 加载并校正方向后的图片对象
        None: 如果加载失败
        
    示例:
        >>> image = load_image("/path/to/image.jpg")
        >>> if image:
        ...     image = image.convert("RGB")  # 转换为 RGB 模式
    """
    try:
        # 使用 PIL 打开图片
        image = Image.open(image_path)
        
        # exif_transpose 会读取 EXIF 中的方向信息，
        # 并对图片进行相应的旋转/翻转，使其显示正确
        corrected_image = ImageOps.exif_transpose(image)
        
        return corrected_image
        
    except Exception as e:
        print(f"error: {e}")
        # 如果 EXIF 校正失败，尝试直接打开图片
        try:
            return Image.open(image_path)
        except:
            return None


def re_match(text):
    """
    从 OCR 输出文本中匹配 ref（引用）和 det（检测）标签
    
    DeepSeek OCR2 模型的输出格式包含特殊标签来标记检测到的元素：
    - <|ref|>类型<|/ref|>: 标记元素类型（如 image, title, text 等）
    - <|det|>坐标<|/det|>: 标记元素的边界框坐标
    
    完整格式: <|ref|>类型<|/ref|><|det|>[[x1,y1,x2,y2], ...]<|/det|>
    
    Args:
        text (str): OCR 模型的输出文本
        
    Returns:
        tuple: 包含三个列表的元组
            - matches: 所有匹配的 (完整匹配, 类型, 坐标) 元组列表
            - matches_image: 类型为 "image" 的匹配列表（图片区域）
            - matches_other: 其他类型的匹配列表（文本、标题等）
            
    示例:
        >>> text = '<|ref|>image<|/ref|><|det|>[[100,200,300,400]]<|/det|>'
        >>> matches, images, others = re_match(text)
        >>> len(images)
        1
    """
    # 正则表达式模式解析：
    # (<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)
    #  ^-- 外层括号捕获完整匹配
    #         ^-- 第一个 (.*?) 捕获 ref 标签内的类型（非贪婪匹配）
    #                              ^-- 第二个 (.*?) 捕获 det 标签内的坐标
    # re.DOTALL 使 . 能匹配换行符
    pattern = r"(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)"
    matches = re.findall(pattern, text, re.DOTALL)

    # 分类匹配结果：图片类型 vs 其他类型
    mathes_image = []   # 图片区域的匹配
    mathes_other = []   # 其他元素（文本、标题等）的匹配
    
    for a_match in matches:
        # a_match 是一个元组: (完整匹配, 类型, 坐标)
        if "<|ref|>image<|/ref|>" in a_match[0]:
            # 如果类型是 image，加入图片列表
            mathes_image.append(a_match[0])
        else:
            # 否则加入其他元素列表
            mathes_other.append(a_match[0])
            
    return matches, mathes_image, mathes_other


def extract_coordinates_and_label(ref_text, image_width, image_height):
    """
    从单个匹配结果中提取标签类型和坐标列表
    
    Args:
        ref_text (tuple): re_match 返回的单个匹配元组 (完整匹配, 类型, 坐标字符串)
        image_width (int): 图片宽度（用于坐标转换，目前未使用）
        image_height (int): 图片高度（用于坐标转换，目前未使用）
        
    Returns:
        tuple: (标签类型, 坐标列表)
            - 标签类型: str，如 "image", "title", "text" 等
            - 坐标列表: list，格式为 [[x1,y1,x2,y2], ...]
        None: 如果解析失败
        
    注意:
        坐标值是归一化到 0-999 范围的，需要在绘制时转换为实际像素坐标
    """
    try:
        # ref_text[1] 是类型（如 "image", "title"）
        label_type = ref_text[1]
        
        # ref_text[2] 是坐标字符串，如 "[[100,200,300,400]]"
        # 使用 eval 将字符串转换为 Python 列表
        # 注意: eval 有安全风险，但这里输入来自模型输出，相对可控
        cor_list = eval(ref_text[2])
        
    except Exception as e:
        print(e)
        return None

    return (label_type, cor_list)


def draw_bounding_boxes(image, refs, output_path=None):
    """
    在图片上绘制检测到的边界框
    
    这个函数会在原图上绘制 OCR 检测到的所有元素的边界框，
    并为不同类型的元素使用不同的样式（如标题用粗边框）。
    
    Args:
        image (PIL.Image): 原始图片对象
        refs (list): re_match 返回的匹配列表
        output_path (str, optional): 输出路径，用于保存裁剪的图片区域
        
    Returns:
        PIL.Image: 绘制了边界框的图片
        
    绘制规则:
        - title 类型: 4像素宽的边框
        - 其他类型: 2像素宽的边框
        - image 类型: 会额外裁剪保存图片区域
        - 每个框使用随机颜色，便于区分
        - 框上方显示类型标签
    """
    # 获取图片尺寸，用于坐标转换
    image_width, image_height = image.size
    
    # 复制原图，避免修改原始图片
    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)

    # 创建一个透明的覆盖层，用于绘制半透明的填充效果
    overlay = Image.new("RGBA", img_draw.size, (0, 0, 0, 0))
    draw2 = ImageDraw.Draw(overlay)

    # 加载默认字体，用于绘制标签文字
    font = ImageFont.load_default()

    # 图片区域计数器，用于命名保存的裁剪图片
    img_idx = 0

    # 遍历所有检测到的元素
    for i, ref in enumerate(refs):
        try:
            # 提取标签类型和坐标
            result = extract_coordinates_and_label(ref, image_width, image_height)
            if result:
                label_type, points_list = result

                # 为当前元素生成随机颜色
                # RGB 值限制在 0-200 范围，避免太亮看不清
                color = (
                    np.random.randint(0, 200),
                    np.random.randint(0, 200),
                    np.random.randint(0, 255),
                )

                # 带透明度的颜色，用于半透明填充
                # 20 是 alpha 值（0-255），值越小越透明
                color_a = color + (20,)
                
                # 一个元素可能有多个边界框（如分散的文本块）
                for points in points_list:
                    # 获取归一化坐标 (0-999 范围)
                    x1, y1, x2, y2 = points

                    # ===== 坐标转换 =====
                    # 模型输出的坐标是归一化到 0-999 范围的
                    # 需要转换为实际的像素坐标
                    # 公式: 实际坐标 = 归一化坐标 / 999 * 图片尺寸
                    x1 = int(x1 / 999 * image_width)
                    y1 = int(y1 / 999 * image_height)
                    x2 = int(x2 / 999 * image_width)
                    y2 = int(y2 / 999 * image_height)

                    # ===== 处理图片类型元素 =====
                    # 如果是图片区域，裁剪并保存
                    if label_type == "image" and output_path:
                        try:
                            # 从原图裁剪该区域
                            cropped = image.crop((x1, y1, x2, y2))
                            # 保存到输出目录
                            cropped.save(f"{output_path}/images/{img_idx}.jpg")
                        except Exception as e:
                            print(e)
                            pass
                        img_idx += 1

                    # ===== 绘制边界框 =====
                    try:
                        if label_type == "title":
                            # 标题使用粗边框 (4像素)
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                            draw2.rectangle(
                                [x1, y1, x2, y2],
                                fill=color_a,
                                outline=(0, 0, 0, 0),
                                width=1,
                            )
                        else:
                            # 其他元素使用普通边框 (2像素)
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                            draw2.rectangle(
                                [x1, y1, x2, y2],
                                fill=color_a,
                                outline=(0, 0, 0, 0),
                                width=1,
                            )

                        # ===== 绘制标签文字 =====
                        # 标签位置：边界框左上角上方
                        text_x = x1
                        text_y = max(0, y1 - 15)  # 确保不超出图片顶部

                        # 计算文字尺寸，用于绘制背景
                        text_bbox = draw.textbbox((0, 0), label_type, font=font)
                        text_width = text_bbox[2] - text_bbox[0]
                        text_height = text_bbox[3] - text_bbox[1]
                        
                        # 绘制文字背景（半透明白色）
                        draw.rectangle(
                            [text_x, text_y, text_x + text_width, text_y + text_height],
                            fill=(255, 255, 255, 30),
                        )

                        # 绘制标签文字
                        draw.text((text_x, text_y), label_type, font=font, fill=color)
                    except:
                        pass
        except:
            continue
            
    # 将透明覆盖层合并到主图上
    img_draw.paste(overlay, (0, 0), overlay)
    return img_draw


def process_image_with_refs(image, ref_texts, output_path=None):
    """
    处理图片并绘制所有检测到的引用框
    
    这是一个便捷的包装函数，封装了 draw_bounding_boxes。
    
    Args:
        image (PIL.Image): 原始图片对象
        ref_texts (list): re_match 返回的匹配列表
        output_path (str, optional): 输出路径，用于保存裁剪的图片
        
    Returns:
        PIL.Image: 绘制了边界框的图片
        
    使用示例:
        >>> image = load_image("input.jpg")
        >>> matches, _, _ = re_match(ocr_output)
        >>> result = process_image_with_refs(image, matches, "output/")
        >>> result.save("result_with_boxes.jpg")
    """
    result_image = draw_bounding_boxes(image, ref_texts, output_path)
    return result_image
