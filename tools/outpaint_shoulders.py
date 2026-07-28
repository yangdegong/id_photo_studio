# -*- coding: utf-8 -*-
"""肩膀补全工具:把"填充成正方形"后两侧截断的肩膀自然延伸补全。

提供两种方法(--method):
  contour(默认) 轮廓外推合成:
      1. 在原图内容区内提取肩膀上缘轮廓线(西装与白背景的分界);
      2. 线性拟合轮廓走势并向条带外延伸,附加轻微下垂曲率,
         模拟真实肩膀越向外越向下的弧线;
      3. 条带内每一列用"内容边缘列"的像素沿轮廓垂直平移填充,
         西装的明暗渐变、边缘锐度、发丝以下的过渡都原样保留;
      4. 叠加微量噪点匹配照片颗粒感,接缝处按构造天然连续。
      结果清晰、确定性强,不需要下载模型。

  lama  LaMa 深度修复模型(需要额外安装,见下),把条带交给模型自由填补;
        对大面积空白容易发糊,一般用于对比。

用法:
    python tools/outpaint_shoulders.py 输入图.png [-o 输出图.png] [--method contour|lama]

lama 方法的额外依赖:
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install --no-deps simple-lama-inpainting
    (首次运行自动下载约 196MB 模型权重)
"""

import argparse
import os

import cv2
import numpy as np
from PIL import Image

# 判定"纯白填充"的阈值:三个通道都不低于该值
WHITE_THR = 250
# 判定"深色西装"的阈值:三通道之和低于该值认为进入了肩膀区域
DARK_SUM_THR = 330
# 拟合轮廓时向内容区内采样的列数
FIT_COLS = 120
# 额外的下垂曲率系数:延伸距离 d 处轮廓额外下降 CURVE*d^2 像素
CURVE = 0.0006
# 内容边缘向内的偏移:图片放大时边缘几列会被插值"冲淡"发白,
# 模板列和有效边缘都从这个偏移之后取,被冲淡的过渡列也一并重绘
EDGE_INSET = 6


def detect_side_strips(img: np.ndarray):
    """检测左右纯白填充条带,返回 (x_left, x_right) 即原图内容的首/末列。"""
    near_white = (img >= WHITE_THR).all(axis=2)
    content_cols = np.where((~near_white).sum(axis=0) > 5)[0]
    if len(content_cols) == 0:
        return None
    x_left, x_right = int(content_cols[0]), int(content_cols[-1])
    w = img.shape[1]
    if x_left < w * 0.02 and (w - 1 - x_right) < w * 0.02:
        return None
    return x_left, x_right


def shoulder_contour(img: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """返回每一列上肩膀上缘(第一处深色像素)的行号,找不到的列为 -1。"""
    sums = img[:, cols].astype(int).sum(axis=2)  # (H, n)
    dark = sums < DARK_SUM_THR
    first = np.argmax(dark, axis=0)              # 每列第一个 True 的行号
    first[~dark.any(axis=0)] = -1
    return first


def _fill_one_side(img: np.ndarray, out: np.ndarray, x_edge: int, direction: int):
    """把一侧条带补全。direction=-1 为左侧(向 x 减小方向延伸),+1 为右侧。

    做法:取内容边缘几列的平均作为"模板列",条带内第 d 列把模板列整体
    向下平移 delta(d) 后写入;delta 由轮廓线的线性拟合外推得到。
    """
    h, w = img.shape[:2]
    # 有效边缘:跳过被放大插值冲淡的过渡列,从真正的内容处开始
    x_eff = x_edge + EDGE_INSET * -direction
    x_eff = int(np.clip(x_eff, 0, w - 1))

    # 1. 在内容区内采样轮廓:从有效边缘向内取 FIT_COLS 列
    inner = np.arange(FIT_COLS) * -direction + x_eff  # 有效边缘 → 内容内部
    inner = inner[(inner >= 0) & (inner < w)]
    rows = shoulder_contour(img, inner)
    ok = rows > 0
    if ok.sum() < FIT_COLS * 0.5:
        raise SystemExit("肩膀轮廓提取失败:条带边缘附近没有足够的深色区域。")
    # 中值滤波去掉个别异常列(如领口阴影)
    rows_s = cv2.medianBlur(rows[ok].astype(np.float32).reshape(-1, 1), 5).ravel()
    xs = inner[ok].astype(np.float64)

    # 2. 线性拟合轮廓 row = a*x + b,外推到条带
    a, b = np.polyfit(xs, rows_s, 1)
    # 肩膀向外必须是下降(行号增大)趋势:
    # 左侧要求 a<=0(x 减小行号增大),右侧要求 a>=0;不满足则取平缓 0
    if direction < 0:
        a = min(a, 0.0)
    else:
        a = max(a, 0.0)
    a = float(np.clip(a, -1.2, 1.2))  # 限制斜率,避免极端俯冲
    row_edge = a * x_eff + b

    # 3. 模板列:有效边缘处 4 列平均(降噪),保留白背景到西装的完整过渡
    c0, c1 = (x_eff, min(w, x_eff + 4)) if direction < 0 else (max(0, x_eff - 3), x_eff + 1)
    template = img[:, c0:c1].astype(np.float32).mean(axis=1)  # (H, 3)
    # 只清理轮廓线以上(白背景一侧)的蓝色残晕:
    # 西装本身是藏青色,整列去蓝会让填充区偏黑,与相邻内容形成色调断层
    row_c = int(rows_s[0])                  # 有效边缘处的实际轮廓行
    upper = slice(0, max(0, row_c + 4))
    excess = template[upper, 2] - np.maximum(template[upper, 0], template[upper, 1])
    template[upper, 2] -= np.clip(excess, 0, None) * 0.9

    # 4. 一次性填充整个条带(含被冲淡的过渡列):
    #    每列把模板按 delta(d) 亚像素下移(cv2.remap 双线性插值,消除整数
    #    平移造成的竖条纹),上方自动补白(模板顶部就是白背景,边界复制)
    if direction < 0:
        cols = np.arange(0, x_eff)          # 左侧条带列
        d = (x_eff - cols).astype(np.float32)
    else:
        cols = np.arange(x_eff + 1, w)      # 右侧条带列
        d = (cols - x_eff).astype(np.float32)
    if len(cols) == 0:
        return
    # 向外逐渐下垂(浮点,不取整);显式转 float32,remap 只接受 CV_32FC1
    delta = (abs(a) * d + CURVE * d * d).astype(np.float32)
    yy = np.arange(h, dtype=np.float32)[:, None]
    map_y = (yy - delta[None, :]).astype(np.float32)  # (H, n) 源行坐标
    map_x = np.zeros_like(map_y)            # 模板只有一列,源列恒为 0
    fill = cv2.remap(template.reshape(h, 1, 3), map_x, map_y,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 5. 肩膀轮廓以下:叠加二维微噪点匹配照片颗粒感,并随向外距离轻微
    #    变暗(原图截断边缘常有轮廓光,直接横向复制会显得"发亮到底",
    #    渐暗模拟轮廓光的自然衰减);轮廓以上保持纯白
    rng = np.random.default_rng(0)          # 固定种子,结果可复现
    suit = (yy > (row_edge + delta[None, :] - 8))[..., None]
    noise = rng.normal(0.0, 1.2, size=fill.shape).astype(np.float32)
    darken = (1.0 - 0.10 * (d / max(1.0, float(d.max()))))[None, :, None]
    fill = fill * np.where(suit, darken, 1.0) + noise * suit
    out[:, cols] = np.clip(fill, 0, 255).astype(np.uint8)

    # 6. 接缝交叉淡化:向内容一侧再延伸若干列,把"模板列(无纹理)"与
    #    原图(有纹理)按权重渐变混合,消除竖直拼接痕
    blend_w = 18
    if direction < 0:
        bcols = np.arange(x_eff, min(w, x_eff + blend_w))
        alpha = 1.0 - (bcols - x_eff) / float(blend_w)   # 靠近条带处权重高
    else:
        bcols = np.arange(max(0, x_eff - blend_w + 1), x_eff + 1)
        alpha = 1.0 - (x_eff - bcols) / float(blend_w)
    base = out[:, bcols].astype(np.float32)
    blended = base * (1 - alpha[None, :, None]) + template[:, None, :] * alpha[None, :, None]
    out[:, bcols] = np.clip(blended, 0, 255).astype(np.uint8)


def outpaint_contour(img: np.ndarray) -> np.ndarray:
    """轮廓外推法补全两侧肩膀。"""
    strips = detect_side_strips(img)
    if strips is None:
        raise SystemExit("未检测到左右白色填充条带:这张图似乎不需要补肩膀。")
    x_left, x_right = strips
    out = img.copy()
    h, w = img.shape[:2]
    if x_left > 0:
        _fill_one_side(img, out, x_left, direction=-1)
    if x_right < w - 1:
        _fill_one_side(img, out, x_right, direction=+1)
    return out


def outpaint_lama(img: np.ndarray) -> np.ndarray:
    """LaMa 深度模型补全(对比用,大面积空白易发糊)。"""
    from simple_lama_inpainting import SimpleLama  # 延迟导入

    strips = detect_side_strips(img)
    if strips is None:
        raise SystemExit("未检测到左右白色填充条带。")
    x_left, x_right = strips
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for x_edge, sl in ((x_left, np.s_[:, : x_left + 10]),
                       (x_right, np.s_[:, x_right - 9:])):
        rows = shoulder_contour(img, np.array([x_edge]))
        if rows[0] > 0:
            region = np.zeros((h, w), bool)
            region[sl] = True
            region[: max(0, rows[0] - 60)] = False
            mask[region] = 255
    lama = SimpleLama()
    result = np.asarray(lama(Image.fromarray(img), Image.fromarray(mask)).convert("RGB"))
    result = result[:h, :w]
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3)[..., None]
    return np.clip(img * (1 - alpha) + result * alpha, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="补全填充照片两侧截断的肩膀")
    parser.add_argument("input", help="输入图片(填充成 1:1 后的照片)")
    parser.add_argument("-o", "--output", default=None,
                        help="输出路径,默认在原文件名后加 _outpainted")
    parser.add_argument("--method", choices=["contour", "lama"], default="contour",
                        help="补全方法:contour=轮廓外推(默认,推荐);lama=深度修复模型")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        raise SystemExit(f"文件不存在:{args.input}")
    with Image.open(args.input) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)

    out = outpaint_contour(img) if args.method == "contour" else outpaint_lama(img)

    output = args.output or (os.path.splitext(args.input)[0] + "_outpainted.png")
    Image.fromarray(out).save(output)
    print(f"完成:{output}")


if __name__ == "__main__":
    main()
