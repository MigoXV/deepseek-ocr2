"""
DeepSeek OCR2 图片推理脚本

本脚本演示如何使用 DeepSeek OCR2 模型对单张图片进行 OCR 识别。
主要功能:
1. 加载并预处理输入图片
2. 使用 DeepseekOCR2Inferencer 进行模型推理
3. 解析 OCR 输出，提取文本和检测框
4. 可视化检测结果并保存

输出文件说明:
- result_ori.mmd: 原始 OCR 输出（包含特殊标签）
- result.mmd: 处理后的 OCR 输出（图片引用替换为 markdown 格式）
- result_with_boxes.jpg: 绘制了检测框的可视化图片
- images/: 从原图裁剪的图片区域
"""

import asyncio
import os
import time

from tqdm import tqdm

# 导入推理器类
from deepseek_ocr2.inferencers import DeepseekOCR2Inferencer
# 导入配置常量
from deepseek_ocr2.instants import CROP_MODE, MODEL_PATH, PROMPT
# 导入图像处理器（用于将图片转换为模型输入格式）
from deepseek_ocr2.process.image_process import DeepseekOCR2Processor
# 导入工具函数
from deepseek_ocr2.utils import load_image, process_image_with_refs, re_match

# ========== 路径配置 ==========
# 输入图片路径
INPUT_PATH = "/workspace/github/DeepSeek-OCR-2/data-bin/test-deepseek-ocr.png"
# 输出目录路径（包含时间戳，避免覆盖）
OUTPUT_PATH = "data-bin/test-deepseek-ocr" + time.strftime(
    "_%Y%m%d_%H%M%S", time.localtime()
)


if __name__ == "__main__":
    # ========== 1. 创建输出目录 ==========
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    os.makedirs(f"{OUTPUT_PATH}/images", exist_ok=True)

    # ========== 2. 加载输入图片 ==========
    # load_image 会自动处理 EXIF 方向校正
    # convert("RGB") 确保图片是 RGB 模式（去除 alpha 通道等）
    image = load_image(INPUT_PATH).convert("RGB")

    # ========== 3. 图像预处理 ==========
    # 将图片转换为模型可接受的输入格式
    if "<image>" in PROMPT:
        # DeepseekOCR2Processor 负责:
        # - 图片缩放和裁剪（根据 CROP_MODE）
        # - 添加 BOS/EOS token
        # - 生成图像特征
        image_features = DeepseekOCR2Processor().tokenize_with_images(
            images=[image], bos=True, eos=True, cropping=CROP_MODE
        )
    else:
        image_features = ""

    prompt = PROMPT

    # ========== 4. 执行模型推理 ==========
    # 创建推理器实例
    inferencer = DeepseekOCR2Inferencer(model_path=MODEL_PATH)
    # 异步执行推理，stream_print=True 会实时打印生成的文本
    result_out = asyncio.run(inferencer.generate(prompt=prompt, image=image_features))

    # ========== 5. 保存和处理结果 ==========
    save_results = 1  # 是否保存结果的开关

    if save_results and "<image>" in prompt:
        print("=" * 15 + "save results:" + "=" * 15)

        # 复制图片用于绘制检测框
        image_draw = image.copy()
        outputs = result_out

        # ----- 5.1 保存原始输出 -----
        with open(f"{OUTPUT_PATH}/result_ori.mmd", "w", encoding="utf-8") as afile:
            afile.write(outputs)

        # ----- 5.2 解析检测结果 -----
        # re_match 返回:
        # - matches_ref: 所有匹配 [(完整匹配, 类型, 坐标), ...]
        # - matches_images: 图片类型的匹配
        # - mathes_other: 其他类型的匹配
        matches_ref, matches_images, mathes_other = re_match(outputs)
        
        # ----- 5.3 绘制检测框并裁剪图片 -----
        # process_image_with_refs 会:
        # - 在图上绘制边界框
        # - 将 image 类型的区域裁剪保存到 OUTPUT_PATH/images/
        result = process_image_with_refs(image_draw, matches_ref, OUTPUT_PATH)

        # ----- 5.4 替换输出中的图片引用 -----
        # 将 <|ref|>image<|/ref|><|det|>...<|/det|> 替换为 markdown 图片语法
        for idx, a_match_image in enumerate(tqdm(matches_images, desc="image")):
            outputs = outputs.replace(
                a_match_image, f"![](images/" + str(idx) + ".jpg)\n"
            )

        # ----- 5.5 移除其他检测标签并修复特殊字符 -----
        for idx, a_match_other in enumerate(tqdm(mathes_other, desc="other")):
            outputs = (
                outputs.replace(a_match_other, "")
                # 修复 LaTeX 特殊符号
                .replace("\\coloneqq", ":=")
                .replace("\\eqqcolon", "=:")
            )

        # ----- 5.6 保存处理后的输出 -----
        with open(f"{OUTPUT_PATH}/result.mmd", "w", encoding="utf-8") as afile:
            afile.write(outputs)

        # ----- 5.7 处理几何图形输出（可选） -----
        # 如果输出包含几何图形数据，绘制几何图形
        if "line_type" in outputs:
            import matplotlib.pyplot as plt
            from matplotlib.patches import Circle

            # 解析几何数据
            lines = eval(outputs)["Line"]["line"]
            line_type = eval(outputs)["Line"]["line_type"]
            endpoints = eval(outputs)["Line"]["line_endpoint"]

            # 创建绘图画布
            fig, ax = plt.subplots(figsize=(3, 3), dpi=200)
            ax.set_xlim(-15, 15)
            ax.set_ylim(-15, 15)

            # 绘制线段
            for idx, line in enumerate(lines):
                try:
                    # 解析线段的两个端点
                    p0 = eval(line.split(" -- ")[0])
                    p1 = eval(line.split(" -- ")[-1])

                    # 绘制线段
                    if line_type[idx] == "--":
                        ax.plot(
                            [p0[0], p1[0]], [p0[1], p1[1]], linewidth=0.8, color="k"
                        )
                    else:
                        ax.plot(
                            [p0[0], p1[0]], [p0[1], p1[1]], linewidth=0.8, color="k"
                        )

                    # 绘制端点
                    ax.scatter(p0[0], p0[1], s=5, color="k")
                    ax.scatter(p1[0], p1[1], s=5, color="k")
                except:
                    pass

            # 绘制端点标签
            for endpoint in endpoints:
                label = endpoint.split(": ")[0]
                (x, y) = eval(endpoint.split(": ")[1])
                ax.annotate(
                    label,
                    (x, y),
                    xytext=(1, 1),
                    textcoords="offset points",
                    fontsize=5,
                    fontweight="light",
                )

            # 绘制圆形（如果有）
            try:
                if "Circle" in eval(outputs).keys():
                    circle_centers = eval(outputs)["Circle"]["circle_center"]
                    radius = eval(outputs)["Circle"]["radius"]

                    for center, r in zip(circle_centers, radius):
                        center = eval(center.split(": ")[1])
                        circle = Circle(
                            center,
                            radius=r,
                            fill=False,
                            edgecolor="black",
                            linewidth=0.8,
                        )
                        ax.add_patch(circle)
            except:
                pass

            # 保存几何图形
            plt.savefig(f"{OUTPUT_PATH}/geo.jpg")
            plt.close()

        # ----- 5.8 保存带检测框的图片 -----
        result.save(f"{OUTPUT_PATH}/result_with_boxes.jpg")

