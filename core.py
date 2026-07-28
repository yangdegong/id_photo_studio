# -*- coding: utf-8 -*-
"""证件照处理核心模块

包含图片加载、蓝色背景替换、1:1 裁剪、缩放与导出等纯逻辑函数,
不依赖任何界面框架,便于单独测试。

重要约定:本模块内部统一使用 RGB 通道顺序(与 Pillow 一致)。
OpenCV 默认使用 BGR,因此所有调用 OpenCV 颜色相关接口的地方
都会显式做 RGB <-> BGR 转换,避免通道顺序错误导致偏色。
"""

from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# 处理时允许的最长边:超过则等比缩小,防止超大图片占用过多内存;
# 4000 像素对证件照导出来说足以保证清晰度
MAX_SIDE = 4000
# 实时预览使用的最长边(越小预览越流畅,不影响最终导出质量)
PREVIEW_SIDE = 900
# 允许上传的扩展名
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}
# 自定义输出尺寸允许范围
MIN_OUTPUT, MAX_OUTPUT = 16, 8192

# 输出尺寸选项(界面与逻辑共用,避免字符串不一致)
SIZE_KEEP = "保持裁剪后的原始分辨率"
SIZE_CUSTOM = "自定义"
SIZE_PRESETS = {"256×256": 256, "512×512": 512, "1024×1024": 1024}
SIZE_CHOICES = [SIZE_KEEP, *SIZE_PRESETS.keys(), SIZE_CUSTOM]


class ImageError(ValueError):
    """图片处理相关错误,message 为面向用户的中文提示。"""


# ---------------------------------------------------------------------------
# 图片加载
# ---------------------------------------------------------------------------

def load_image(path: str) -> np.ndarray:
    """读取图片文件,返回 RGB uint8 数组 (H, W, 3)。

    处理以下情况:
    - 校验扩展名与文件有效性
    - 自动应用 EXIF 方向,修正手机竖拍照片旋转错误
    - 带透明通道的 PNG:与白色背景合成(最终不需要透明)
    - 灰度图 / 调色板图 / CMYK:统一转换为 RGB 三通道
    - 超大图片:等比缩小到最长边不超过 MAX_SIDE,控制内存占用
    """
    if not path or not os.path.isfile(path):
        raise ImageError("文件不存在,请重新上传图片")

    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED_EXTS:
        raise ImageError("仅支持 JPG / JPEG / PNG 格式的图片")

    try:
        with Image.open(path) as im:
            im.load()
            # 按 EXIF 方向信息旋转,避免手机照片方向错误
            im = ImageOps.exif_transpose(im)
            # 带透明通道:先与纯白背景合成,保证最终背景是白色
            if im.mode in ("RGBA", "LA") or (
                im.mode == "P" and im.info.get("transparency") is not None
            ):
                im = im.convert("RGBA")
                white = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(white, im)
            # 灰度、调色板、CMYK 等统一转成 RGB
            im = im.convert("RGB")
            arr = np.asarray(im, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageError("无法读取图片:文件已损坏或不是有效的图片文件") from exc

    # 通道数量校验(convert("RGB") 之后理论上必为 3 通道,此处为防御性检查)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ImageError("图片通道数量异常,无法处理")

    h, w = arr.shape[:2]
    if h < 2 or w < 2:
        raise ImageError("图片尺寸过小,无法处理")

    # 超大图片等比缩小,缩小用 INTER_AREA 保证质量
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return arr


def make_preview(img: np.ndarray) -> np.ndarray:
    """生成用于实时预览的缩略图(最长边不超过 PREVIEW_SIDE)。"""
    h, w = img.shape[:2]
    if max(h, w) <= PREVIEW_SIDE:
        return img.copy()
    scale = PREVIEW_SIDE / max(h, w)
    return cv2.resize(
        img,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


# ---------------------------------------------------------------------------
# 蓝色背景替换
# ---------------------------------------------------------------------------

# 去蓝边时单个像素蓝色通道最多削减的数值:
# 真正的边缘反光通常只超出几十,设上限可避免把漏检的蓝色区域压成黑色
DESPILL_MAX_CORRECTION = 70.0


def _hsv_range(hsv: np.ndarray, h_lo: float, h_hi: float,
               s_lo: float, v_lo: float) -> np.ndarray:
    """按 H 区间 + S/V 下限生成二值遮罩,自动裁剪到合法取值范围。"""
    lower = np.array([
        int(min(179, max(0, round(h_lo)))),
        int(min(255, max(0, round(s_lo)))),
        int(min(255, max(0, round(v_lo)))),
    ], np.uint8)
    upper = np.array([int(min(179, max(0, round(h_hi)))), 255, 255], np.uint8)
    return cv2.inRange(hsv, lower, upper)


def _estimate_bg_color(hsv: np.ndarray, border_frac: float = 0.03):
    """从图片边框环带上估计背景颜色(HSV 中位数)。

    只统计边框上"像蓝色背景"的像素(宽松蓝色先验),这样即使人物肩膀
    接触了图片下边缘,中位数也不会被西装、头发带偏。
    返回 (H, S, V) 或 None(边框上几乎没有蓝色,判定不是蓝底照片)。
    """
    h, w = hsv.shape[:2]
    t = max(2, int(round(min(h, w) * border_frac)))
    ring = np.concatenate([
        hsv[:t].reshape(-1, 3), hsv[-t:].reshape(-1, 3),
        hsv[t:-t, :t].reshape(-1, 3), hsv[t:-t, -t:].reshape(-1, 3),
    ])
    hh, ss, vv = ring[:, 0].astype(int), ring[:, 1].astype(int), ring[:, 2].astype(int)
    blueish = (hh >= 78) & (hh <= 150) & (ss >= 60) & (vv >= 60)
    if blueish.mean() < 0.05:  # 边框上蓝色太少,自动检测失败
        return None
    sel = ring[blueish]
    return (float(np.median(sel[:, 0])),
            float(np.median(sel[:, 1])),
            float(np.median(sel[:, 2])))


def _grow_from_border(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
    """滞后阈值区域生长:
    以"与图片上/左/右边缘连通的强蓝色区域"为种子,在宽松(弱)遮罩内生长。

    - 强遮罩保证种子一定是背景(高饱和高亮度的明显蓝色);
    - 弱遮罩允许把背景中的阴影、暗角等渐变区域一并纳入;
    - 领带/蓝衣服即使颜色与背景相似,只要不与背景区域像素连通就不会被选中。

    注意:种子刻意不取底边。证件照人物必然占据图片底边,蓝色领带、
    蓝色衣物常常延伸到底边,若把底边也当种子会误删它们;而真正的背景
    即使在底部出现,也与两侧背景像素连通,仍会被生长覆盖。
    """
    num_s, labels_s = cv2.connectedComponents(strong, connectivity=8)
    touches = np.zeros(num_s, dtype=bool)
    for edge in (labels_s[0, :], labels_s[:, 0], labels_s[:, -1]):  # 上、左、右
        touches[np.unique(edge)] = True
    touches[0] = False  # 标签 0 是非蓝色区域
    seeds = touches[labels_s]
    if not seeds.any():
        return np.zeros_like(strong)

    num_w, labels_w = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(num_w, dtype=bool)
    keep[np.unique(labels_w[seeds])] = True
    keep[0] = False
    return np.where(keep[labels_w], 255, 0).astype(np.uint8)


def _grabcut_refine(img_rgb: np.ndarray, mask: np.ndarray,
                    iters: int = 3, max_side: int = 700) -> np.ndarray:
    """用 GrabCut 在背景/人物边界带内精细化遮罩(可选,较慢)。

    初始遮罩内部收缩后的区域标为"确定背景/确定人物"固定不变,
    只让 GrabCut 重新判定边界过渡带,因此不会大面积误判。
    为控制耗时,在不超过 max_side 的缩小图上运行,再放大回原尺寸。
    """
    h, w = mask.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img_s = cv2.resize(img_rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(mask, (img_s.shape[1], img_s.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
    else:
        img_s, mask_s = img_rgb, mask

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    sure_bg = cv2.erode(mask_s, kernel)
    sure_fg = cv2.erode(cv2.bitwise_not(mask_s), kernel)
    if not sure_bg.any() or not sure_fg.any():
        return mask  # 没有足够的确定区域,跳过精细化

    gc = np.full(mask_s.shape, cv2.GC_PR_FGD, np.uint8)
    gc[mask_s > 0] = cv2.GC_PR_BGD
    gc[sure_bg > 0] = cv2.GC_BGD
    gc[sure_fg > 0] = cv2.GC_FGD

    bgr = cv2.cvtColor(img_s, cv2.COLOR_RGB2BGR)  # grabCut 期望 BGR 输入
    try:
        cv2.grabCut(bgr, gc, None,
                    np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                    int(iters), cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask  # GrabCut 偶发失败时退回原遮罩

    refined = np.where((gc == cv2.GC_BGD) | (gc == cv2.GC_PR_BGD), 255, 0).astype(np.uint8)
    if refined.shape != mask.shape:
        refined = cv2.resize(refined, (w, h), interpolation=cv2.INTER_LINEAR)
        refined = np.where(refined > 127, 255, 0).astype(np.uint8)
    return refined


def replace_blue_background(
    img_rgb: np.ndarray,
    auto_detect: bool = True,
    tolerance: float = 1.0,
    hue_min: float = 90,
    hue_max: float = 135,
    sat_min: float = 60,
    val_min: float = 50,
    edge_connected_only: bool = True,
    morph_size: int = 5,
    feather: float = 2.0,
    despill: float = 0.7,
    use_grabcut: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """把蓝色背景替换为纯白色 RGB(255, 255, 255)。

    参数:
        auto_detect: 自动检测模式(推荐)。从图片边框估计背景颜色,
                     用相对阈值 + 滞后区域生长识别背景,对阴影渐变、
                     深浅蓝背景都更稳;失败时自动回退到手动阈值。
        tolerance:   自动模式的识别容差,1.0 为标准;调大更激进
                     (能覆盖更重的阴影,但可能误伤深蓝衣物)。
        hue_min / hue_max / sat_min / val_min:
                     手动模式的 HSV 阈值(H 取值 0~179,蓝色约在 90~135)。
        edge_connected_only: 只把"与图片边缘连通"的蓝色区域当作背景,
                     人物身上的蓝色衣服因不与边缘连通而被保留。
        morph_size:  形态学核大小(开运算去噪点,闭运算补空洞)。
        feather:     边缘羽化(高斯模糊 sigma),让头发、衣服边缘过渡自然。
        despill:     去蓝边强度 0~1,抑制人物边缘的蓝色反光
                     (削减量有上限,不会把蓝色物体压黑)。
        use_grabcut: 用 GrabCut 精细化边界带,头发等复杂边缘更准确,但较慢。

    返回:
        (结果图 RGB uint8, 背景遮罩 uint8,255 表示将被替换为白色的区域)
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ImageError("图片通道数量异常,无法处理")

    tolerance = float(min(3.0, max(0.3, tolerance)))

    # OpenCV 的颜色转换按 BGR 约定,先把内部 RGB 转成 BGR 再转 HSV
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    strong = weak = None
    if auto_detect:
        est = _estimate_bg_color(hsv)
        if est is not None:
            med_h, med_s, med_v = est
            # 强遮罩:一定是背景的明显蓝色(阈值相对背景色自适应)
            dh = min(35.0, max(6.0, 12.0 * tolerance))
            strong = _hsv_range(hsv, med_h - dh, med_h + dh,
                                max(60.0, 0.50 * med_s), max(60.0, 0.45 * med_v))
            # 弱遮罩:允许背景的阴影/暗角进入,S、V 下限按背景亮度成比例放宽。
            # 下限不低于一定值:头发蓝色反光、深色西装的 V 很低,借此排除
            weak = _hsv_range(hsv, med_h - dh - 10, med_h + dh + 10,
                              max(28.0, 0.30 * med_s / tolerance),
                              max(32.0, 0.30 * med_v / tolerance))

    if strong is None:
        # 手动模式,或自动检测失败(边框上没有蓝色)时的回退
        hue_min, hue_max = int(hue_min), int(hue_max)
        if hue_min > hue_max:
            hue_min, hue_max = hue_max, hue_min
        strong = _hsv_range(hsv, hue_min, hue_max, sat_min, val_min)
        weak = strong

    weak = cv2.bitwise_or(weak, strong)  # 保证弱遮罩包含强遮罩

    if edge_connected_only:
        # 以边缘连通的强蓝色为种子,在弱遮罩内生长,得到完整背景
        mask = _grow_from_border(strong, weak) if strong.any() else strong
    else:
        mask = weak

    # 形态学处理:开运算去掉背景外的细小噪点,闭运算填补背景内的小空洞
    k = int(morph_size)
    if k >= 3:
        if k % 2 == 0:
            k += 1  # 核大小必须为奇数
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 可选:GrabCut 精细化边界(只调整边界带,不影响内部区域)
    if use_grabcut and mask.any() and not (mask == 255).all():
        mask = _grabcut_refine(img_rgb, mask)

    out = img_rgb.astype(np.float32)

    # 去蓝边:在人物一侧、紧邻背景的过渡带内,把"蓝色分量明显高于红绿"
    # 的像素的蓝色通道压回去,消除头发/肩膀边缘的蓝色反光。
    # 削减量设上限(DESPILL_MAX_CORRECTION),避免把恰好在过渡带内的
    # 蓝色物体或漏检背景压成黑色。
    if despill > 0 and mask.any():
        band_r = int(max(2, round(float(feather) * 2 + 2)))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * band_r + 1, 2 * band_r + 1)
        )
        band = (cv2.dilate(mask, kernel) > 0) & (mask == 0)
        r, g, b = out[..., 0], out[..., 1], out[..., 2]
        excess = b - np.maximum(r, g)  # 蓝色超出红/绿的部分,即"蓝边"强度
        spill = band & (excess > 0)
        b[spill] -= np.minimum(excess[spill], DESPILL_MAX_CORRECTION) * float(despill)

    # 边缘羽化:对遮罩做高斯模糊得到软过渡的 alpha,再与纯白背景混合,
    # 避免头发丝、衣服边缘出现明显锯齿
    alpha = mask.astype(np.float32) / 255.0
    if feather > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), float(feather))
    alpha3 = alpha[..., None]
    result = out * (1.0 - alpha3) + 255.0 * alpha3

    return np.clip(result, 0, 255).astype(np.uint8), mask


def apply_background(
    img_rgb: np.ndarray, skip_bg: bool, **kwargs
) -> tuple[np.ndarray, np.ndarray]:
    """背景处理入口:skip_bg=True(图片本身已是白底)时跳过替换直接返回原图。"""
    if skip_bg:
        return img_rgb.copy(), np.zeros(img_rgb.shape[:2], np.uint8)
    return replace_blue_background(img_rgb, **kwargs)


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """把单通道遮罩转成三通道灰度图,用于界面预览。"""
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)


# ---------------------------------------------------------------------------
# 1:1 裁剪
# ---------------------------------------------------------------------------

def compute_crop_box(
    width: int,
    height: int,
    size_pct: float = 100.0,
    cx_pct: float = 50.0,
    cy_pct: float = 50.0,
) -> tuple[int, int, int]:
    """计算 1:1 裁剪框 (x0, y0, side),保证不超出图片边界。

    参数:
        size_pct: 裁剪框边长占"最大内接正方形边长"的百分比(10~100)
        cx_pct / cy_pct: 裁剪框中心在图片中的水平 / 垂直位置百分比(0~100)

    自动居中裁剪即默认参数:size=100%、中心 (50%, 50%)。
    """
    max_side = min(width, height)
    if max_side < 16:
        raise ImageError("图片尺寸过小,无法裁剪出正方形")

    size_pct = float(min(100.0, max(10.0, float(size_pct))))
    side = max(16, int(round(max_side * size_pct / 100.0)))
    side = min(side, max_side)

    cx = width * float(cx_pct) / 100.0
    cy = height * float(cy_pct) / 100.0
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    # 把裁剪框钳制在图片范围内,保证不越界
    x0 = min(max(x0, 0), width - side)
    y0 = min(max(y0, 0), height - side)
    return x0, y0, side


def crop_square(img: np.ndarray, x0: int, y0: int, side: int) -> np.ndarray:
    """按 (x0, y0, side) 裁出正方形,越界时抛出错误。"""
    h, w = img.shape[:2]
    if side <= 0 or x0 < 0 or y0 < 0 or x0 + side > w or y0 + side > h:
        raise ImageError("裁剪参数超过图片边界,请调整裁剪框")
    return img[y0 : y0 + side, x0 : x0 + side].copy()


def pad_to_square(img: np.ndarray, fill: str = "white") -> np.ndarray:
    """把图片对称填充成 1:1 正方形,不裁剪、不拉伸任何内容。

    竖图在左右两侧补边,横图在上下两侧补边,已是正方形则原样返回。

    fill:
        "white"     - 补纯白色 RGB(255,255,255)。背景已替换成白色时,
                      补边与背景无缝衔接,完全看不出填充痕迹(推荐)
        "replicate" - 复制最外圈像素向外延伸,适合希望保留背景色的场景
    """
    h, w = img.shape[:2]
    if h == w:
        return img.copy()
    diff = abs(h - w)
    a, b = diff // 2, diff - diff // 2  # 两侧填充量,差为奇数时右/下多补 1 像素
    if w < h:
        top, bottom, left, right = 0, 0, a, b   # 竖图:左右补边
    else:
        top, bottom, left, right = a, b, 0, 0   # 横图:上下补边
    if fill == "replicate":
        return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return cv2.copyMakeBorder(img, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))


def draw_crop_preview(img: np.ndarray, x0: int, y0: int, side: int) -> np.ndarray:
    """在预览图上标出裁剪范围:框外压暗,框线画成红色。"""
    vis = (img.astype(np.float32) * 0.4).astype(np.uint8)
    vis[y0 : y0 + side, x0 : x0 + side] = img[y0 : y0 + side, x0 : x0 + side]
    thickness = max(2, side // 200)
    # 数组是 RGB 顺序,(255, 60, 60) 即红色(cv2.rectangle 只按数值写入,不关心通道语义)
    cv2.rectangle(
        vis, (x0, y0), (x0 + side - 1, y0 + side - 1), (255, 60, 60), thickness
    )
    return vis


# ---------------------------------------------------------------------------
# 输出:缩放与保存
# ---------------------------------------------------------------------------

def resolve_output_size(choice: str, custom_value, cropped_side: int) -> int:
    """把界面上的输出尺寸选项解析成具体像素值,并校验自定义输入。"""
    if choice == SIZE_KEEP:
        return int(cropped_side)
    if choice in SIZE_PRESETS:
        return SIZE_PRESETS[choice]
    if choice == SIZE_CUSTOM:
        if custom_value is None or custom_value == "":
            raise ImageError("请输入自定义输出尺寸")
        try:
            value = float(custom_value)
        except (TypeError, ValueError) as exc:
            raise ImageError("输出尺寸必须是数字") from exc
        if not value.is_integer():
            raise ImageError("输出尺寸必须是整数像素值")
        value = int(value)
        if not (MIN_OUTPUT <= value <= MAX_OUTPUT):
            raise ImageError(f"输出尺寸需在 {MIN_OUTPUT} ~ {MAX_OUTPUT} 像素之间")
        return value
    raise ImageError("未知的输出尺寸选项")


def resize_square(img: np.ndarray, target: int) -> np.ndarray:
    """把正方形图片缩放到 target×target。

    缩小用 INTER_AREA(高质量、无摩尔纹),放大用 INTER_LANCZOS4(减少锯齿)。
    输入输出都是正方形,不会拉伸人物比例。
    """
    h, w = img.shape[:2]
    if h != w:
        raise ImageError("内部错误:缩放前图片不是正方形")
    if target == h:
        return img.copy()
    interp = cv2.INTER_AREA if target < h else cv2.INTER_LANCZOS4
    return cv2.resize(img, (target, target), interpolation=interp)


def save_image(img_rgb: np.ndarray, out_path: str, fmt: str, jpg_quality: int = 95) -> str:
    """保存图片。数组为 RGB 顺序,直接交给 Pillow(Pillow 同为 RGB,无需转换)。"""
    pil = Image.fromarray(img_rgb)
    fmt_u = str(fmt).upper()
    if fmt_u in ("JPG", "JPEG"):
        quality = int(min(100, max(1, int(jpg_quality))))
        # subsampling=0 关闭色度二次采样,人像边缘更干净
        pil.save(out_path, "JPEG", quality=quality, optimize=True, subsampling=0)
    elif fmt_u == "PNG":
        # PNG 为无损格式,背景已在处理阶段合成为纯白,无透明通道
        pil.save(out_path, "PNG", compress_level=6)
    else:
        raise ImageError(f"不支持的导出格式:{fmt}")
    return out_path
