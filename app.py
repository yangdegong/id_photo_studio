# -*- coding: utf-8 -*-
"""证件照处理工具 —— Gradio 网页界面(全中文)

启动:python app.py [--host 127.0.0.1] [--port 7860] [--share]
浏览器打开后:上传蓝底照片 → 调整参数实时预览 → 处理并导出 → 下载。
"""

import argparse
import os
import tempfile


def _fix_proxy_env():
    """规范化代理环境变量。

    部分系统会把代理写成 socks://host:port,httpx(gradio 依赖)只认
    socks5:// 前缀,否则 gradio 在导入阶段就会报错。这里统一改写,
    没有设置代理的机器上此函数不做任何事。
    """
    for key in ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY",
                "https_proxy", "HTTPS_PROXY"):
        value = os.environ.get(key)
        if value and value.startswith("socks://"):
            os.environ[key] = "socks5://" + value[len("socks://"):]


_fix_proxy_env()

import gradio as gr  # noqa: E402  (必须在代理修正之后导入)

import core  # noqa: E402

CROP_AUTO = "自动居中裁剪"
CROP_CUSTOM = "自定义裁剪"
CROP_PAD = "填充成正方形(不裁剪)"

FILL_WHITE = "纯白色(与白底无缝)"
FILL_REPLICATE = "延伸照片边缘颜色"


# ---------------------------------------------------------------------------
# 回调函数
# ---------------------------------------------------------------------------

def on_upload(path):
    """上传回调:加载图片(含 EXIF 矫正、透明合成、超大图缩放)并缓存。"""
    if not path:
        return None, None, "尚未上传图片"
    try:
        img = core.load_image(path)
    except core.ImageError as exc:
        raise gr.Error(str(exc))
    # full 用于最终导出(全分辨率),preview 用于实时预览(缩小加速)
    cache = {"full": img, "preview": core.make_preview(img)}
    h, w = img.shape[:2]
    return cache, img, f"已加载图片:{w} × {h} 像素"


def _bg_kwargs(auto_bg, tolerance, hue_min, hue_max, sat_min, val_min,
               edge_only, morph, feather, despill, use_grabcut):
    """把界面控件值整理成 core.replace_blue_background 的参数字典。"""
    return dict(
        auto_detect=bool(auto_bg),
        tolerance=float(tolerance),
        hue_min=hue_min,
        hue_max=hue_max,
        sat_min=sat_min,
        val_min=val_min,
        edge_connected_only=bool(edge_only),
        morph_size=int(morph),
        feather=float(feather),
        despill=float(despill),
        use_grabcut=bool(use_grabcut),
    )


def update_preview(
    cache, skip_bg, show_mask, auto_bg, tolerance,
    hue_min, hue_max, sat_min, val_min, edge_only, morph, feather, despill,
    use_grabcut, crop_mode, crop_size, crop_cx, crop_cy, fill_mode,
):
    """任意参数变化时刷新实时预览:背景替换结果 + 红色裁剪框(或填充效果)。"""
    if not cache:
        return None
    small = cache["preview"]
    try:
        replaced, mask = core.apply_background(
            small, bool(skip_bg),
            **_bg_kwargs(auto_bg, tolerance, hue_min, hue_max, sat_min, val_min,
                         edge_only, morph, feather, despill, use_grabcut),
        )
        base = core.mask_to_rgb(mask) if show_mask else replaced
        if crop_mode == CROP_PAD:
            # 填充模式:预览直接显示补边后的正方形效果
            fill = "replicate" if fill_mode == FILL_REPLICATE else "white"
            return core.pad_to_square(base, fill)
        h, w = base.shape[:2]
        if crop_mode == CROP_AUTO:
            box = core.compute_crop_box(w, h)  # 自动居中:最大正方形
        else:
            box = core.compute_crop_box(w, h, crop_size, crop_cx, crop_cy)
        return core.draw_crop_preview(base, *box)
    except core.ImageError as exc:
        raise gr.Error(str(exc))


def on_preview_click(cache, crop_mode, evt: gr.SelectData):
    """点击预览图:把裁剪框中心移动到点击位置,并自动切换到自定义裁剪。

    填充模式下预览就是最终构图,点击不做任何事。
    """
    if not cache or crop_mode == CROP_PAD or evt is None or evt.index is None:
        return gr.update(), gr.update(), gr.update()
    ph, pw = cache["preview"].shape[:2]
    x, y = evt.index
    cx = round(min(100, max(0, x / max(1, pw - 1) * 100)))
    cy = round(min(100, max(0, y / max(1, ph - 1) * 100)))
    return gr.update(value=CROP_CUSTOM), gr.update(value=cx), gr.update(value=cy)


def export_image(
    cache, skip_bg, auto_bg, tolerance,
    hue_min, hue_max, sat_min, val_min, edge_only, morph, feather, despill,
    use_grabcut, crop_mode, crop_size, crop_cx, crop_cy, fill_mode,
    size_choice, custom_size, fmt, jpg_quality,
):
    """点击"处理并导出":在全分辨率图上执行完整流程并生成下载文件。"""
    if not cache:
        raise gr.Error("请先上传图片")
    img = cache["full"]
    try:
        # 1. 背景替换(或跳过)
        replaced, _ = core.apply_background(
            img, bool(skip_bg),
            **_bg_kwargs(auto_bg, tolerance, hue_min, hue_max, sat_min, val_min,
                         edge_only, morph, feather, despill, use_grabcut),
        )
        # 2. 变成 1:1:裁剪,或对称补边填充(不丢失任何画面内容)
        h, w = replaced.shape[:2]
        if crop_mode == CROP_PAD:
            fill = "replicate" if fill_mode == FILL_REPLICATE else "white"
            cropped = core.pad_to_square(replaced, fill)
            side = cropped.shape[0]
        else:
            if crop_mode == CROP_AUTO:
                x0, y0, side = core.compute_crop_box(w, h)
            else:
                x0, y0, side = core.compute_crop_box(w, h, crop_size, crop_cx, crop_cy)
            cropped = core.crop_square(replaced, x0, y0, side)
        # 3. 缩放到目标尺寸
        target = core.resolve_output_size(size_choice, custom_size, side)
        final = core.resize_square(cropped, target)
        # 4. 保存文件供下载
        ext = "jpg" if fmt == "JPG" else "png"
        out_dir = tempfile.mkdtemp(prefix="id_photo_")
        out_path = os.path.join(out_dir, f"id_photo_{target}x{target}.{ext}")
        core.save_image(final, out_path, fmt, int(jpg_quality))
    except core.ImageError as exc:
        raise gr.Error(str(exc))
    return final, out_path, f"✅ 导出成功:{target} × {target} 像素,{fmt} 格式"


# ---------------------------------------------------------------------------
# 界面布局
# ---------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    with gr.Blocks(title="证件照背景替换与裁剪工具", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "## 📷 证件照处理工具\n"
            "上传蓝底证件照 → 自动替换为纯白背景 → 1:1 正方形裁剪 → 下载。\n"
            "右侧预览会随参数实时更新,红框为裁剪范围。"
        )
        cache = gr.State(None)

        with gr.Row():
            # ---------------- 左列:上传与参数 ----------------
            with gr.Column(scale=5):
                file_in = gr.File(
                    label="上传图片(支持 JPG / JPEG / PNG)",
                    file_types=[".jpg", ".jpeg", ".png"],
                    type="filepath",
                )
                info = gr.Markdown("尚未上传图片")
                orig = gr.Image(label="原始图片", interactive=False, height=280)

                with gr.Accordion("背景替换参数", open=True):
                    skip_bg = gr.Checkbox(
                        value=False, label="跳过背景替换(图片已是白底,直接裁剪)"
                    )
                    auto_bg = gr.Checkbox(
                        value=True,
                        label="自动检测背景颜色(推荐;从图片边框估计背景色,自适应阴影和深浅)",
                    )
                    edge_only = gr.Checkbox(
                        value=True,
                        label="仅替换与图片边缘连通的蓝色区域(保护蓝色衣物,推荐开启)",
                    )
                    use_grabcut = gr.Checkbox(
                        value=False,
                        label="GrabCut 精细抠边(头发等复杂边缘更准,但预览会变慢)",
                    )
                    show_mask = gr.Checkbox(
                        value=False, label="预览背景遮罩(白色区域将被替换成白底)"
                    )
                    tolerance = gr.Slider(
                        0.5, 2.0, value=1.0, step=0.05,
                        label="识别容差(自动模式;调大覆盖更重的阴影,过大可能误伤深蓝衣物)",
                    )
                    hue_min = gr.Slider(60, 150, value=90, step=1, visible=False,
                                        label="蓝色色相下限 H min(手动模式)")
                    hue_max = gr.Slider(90, 179, value=135, step=1, visible=False,
                                        label="蓝色色相上限 H max(手动模式)")
                    sat_min = gr.Slider(0, 255, value=60, step=1, visible=False,
                                        label="饱和度下限 S min(手动模式;调低可覆盖浅蓝背景)")
                    val_min = gr.Slider(0, 255, value=50, step=1, visible=False,
                                        label="明度下限 V min(手动模式;调低可覆盖深蓝背景)")
                    morph = gr.Slider(1, 21, value=5, step=2,
                                      label="形态学核大小(开运算去噪点 / 闭运算补空洞)")
                    feather = gr.Slider(0, 10, value=2, step=0.5,
                                        label="边缘羽化强度(头发、衣服边缘更柔和)")
                    despill = gr.Slider(0, 1, value=0.7, step=0.05,
                                        label="去蓝边强度(消除边缘蓝色反光)")

                with gr.Accordion("1:1 正方形(裁剪 / 填充)", open=True):
                    crop_mode = gr.Radio(
                        [CROP_AUTO, CROP_CUSTOM, CROP_PAD], value=CROP_AUTO,
                        label="构图模式(填充=两侧补边保留完整画面,不裁掉任何内容)",
                    )
                    crop_size = gr.Slider(10, 100, value=100, step=1, visible=False,
                                          label="裁剪框大小(% ,相对最大内接正方形)")
                    crop_cx = gr.Slider(0, 100, value=50, step=1, visible=False,
                                        label="裁剪框中心水平位置(%)")
                    crop_cy = gr.Slider(0, 100, value=50, step=1, visible=False,
                                        label="裁剪框中心垂直位置(%)")
                    fill_mode = gr.Radio(
                        [FILL_WHITE, FILL_REPLICATE], value=FILL_WHITE, visible=False,
                        label="填充内容(竖图补左右,横图补上下)",
                    )

                with gr.Accordion("输出设置", open=True):
                    size_choice = gr.Radio(
                        core.SIZE_CHOICES, value=core.SIZE_KEEP, label="输出尺寸"
                    )
                    custom_size = gr.Number(
                        value=800, precision=0, visible=False,
                        label=f"自定义边长(像素,{core.MIN_OUTPUT} ~ {core.MAX_OUTPUT})",
                    )
                    fmt = gr.Radio(["JPG", "PNG"], value="JPG", label="导出格式")
                    jpg_quality = gr.Slider(50, 100, value=95, step=1,
                                            label="JPG 质量(默认 95)")

            # ---------------- 右列:预览与结果 ----------------
            with gr.Column(scale=5):
                preview = gr.Image(
                    label="实时预览(红框为裁剪范围;点击图片可把裁剪框中心移到点击处)",
                    interactive=False, height=420,
                )
                run_btn = gr.Button("🚀 处理并导出", variant="primary", size="lg")
                result = gr.Image(label="处理结果", interactive=False, height=300)
                out_file = gr.File(label="下载处理后的图片")
                status = gr.Markdown("")

        # ---------------- 事件绑定 ----------------
        preview_inputs = [
            cache, skip_bg, show_mask, auto_bg, tolerance,
            hue_min, hue_max, sat_min, val_min, edge_only, morph, feather, despill,
            use_grabcut, crop_mode, crop_size, crop_cx, crop_cy, fill_mode,
        ]
        export_inputs = [
            cache, skip_bg, auto_bg, tolerance,
            hue_min, hue_max, sat_min, val_min, edge_only, morph, feather, despill,
            use_grabcut, crop_mode, crop_size, crop_cx, crop_cy, fill_mode,
            size_choice, custom_size, fmt, jpg_quality,
        ]

        # 上传后:加载图片 → 立即刷新一次预览
        file_in.change(
            on_upload, inputs=file_in, outputs=[cache, orig, info]
        ).then(update_preview, inputs=preview_inputs, outputs=preview)

        # 任意参数变化 → 实时刷新预览
        for comp in (skip_bg, show_mask, auto_bg, tolerance,
                     hue_min, hue_max, sat_min, val_min,
                     edge_only, morph, feather, despill, use_grabcut,
                     crop_mode, crop_size, crop_cx, crop_cy, fill_mode):
            comp.change(update_preview, inputs=preview_inputs, outputs=preview)

        # 点击预览图 → 移动裁剪框中心(并自动切换到自定义裁剪模式);
        # 滑块值变化会自动触发上面的 change 事件刷新预览
        preview.select(on_preview_click, inputs=[cache, crop_mode],
                       outputs=[crop_mode, crop_cx, crop_cy])

        # 控件联动:自动模式显示容差、隐藏手动 HSV 滑块;自定义裁剪才显示裁剪滑块;
        # 填充模式才显示填充内容;选"自定义"才显示尺寸输入;JPG 才显示质量
        auto_bg.change(
            lambda a: (gr.update(visible=a),) + (gr.update(visible=not a),) * 4,
            inputs=auto_bg,
            outputs=[tolerance, hue_min, hue_max, sat_min, val_min],
        )
        crop_mode.change(
            lambda m: (gr.update(visible=(m == CROP_CUSTOM)),) * 3
            + (gr.update(visible=(m == CROP_PAD)),),
            inputs=crop_mode, outputs=[crop_size, crop_cx, crop_cy, fill_mode],
        )
        size_choice.change(
            lambda s: gr.update(visible=(s == core.SIZE_CUSTOM)),
            inputs=size_choice, outputs=custom_size,
        )
        fmt.change(
            lambda f: gr.update(visible=(f == "JPG")),
            inputs=fmt, outputs=jpg_quality,
        )

        run_btn.click(export_image, inputs=export_inputs,
                      outputs=[result, out_file, status])

    return demo


def main():
    parser = argparse.ArgumentParser(description="证件照背景替换与裁剪工具")
    parser.add_argument("--host", default="127.0.0.1",
                        help="监听地址,局域网访问可用 0.0.0.0")
    parser.add_argument("--port", type=int, default=7860, help="端口号,默认 7860")
    parser.add_argument("--share", action="store_true",
                        help="生成 Gradio 公网分享链接")
    args = parser.parse_args()

    demo = build_app()
    demo.queue().launch(server_name=args.host, server_port=args.port,
                        share=args.share, inbrowser=False)


if __name__ == "__main__":
    main()
