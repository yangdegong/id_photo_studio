# -*- coding: utf-8 -*-
"""core 模块单元测试。

运行方式(在项目根目录):
    python tests/test_core.py -v
"""

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

# 保证可以直接导入项目根目录下的 core 模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core  # noqa: E402

BLUE = (40, 90, 200)    # 近似证件照蓝底的 RGB 颜色
SKIN = (210, 170, 140)  # 近似肤色


def make_portrait(w=320, h=400, blue_shirt=True):
    """生成合成人像:蓝色背景 + 肤色人物 + 可选的蓝色衣服色块(不接触边缘)。"""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = BLUE
    img[220:h, 80:240] = SKIN  # 身体(接触下边缘)
    yy, xx = np.ogrid[:h, :w]
    head = (xx - 160) ** 2 + (yy - 150) ** 2 <= 70 ** 2
    img[head] = SKIN  # 头部
    if blue_shirt:
        img[300:360, 120:200] = BLUE  # 蓝色衣服,完全在身体内部、不接触图片边缘
    return img


class TestLoadImage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="idp_test_")

    def _path(self, name):
        return os.path.join(self.tmp, name)

    def test_reject_bad_ext(self):
        p = self._path("a.gif")
        Image.new("RGB", (10, 10)).save(p)
        with self.assertRaises(core.ImageError):
            core.load_image(p)

    def test_reject_invalid_content(self):
        p = self._path("fake.jpg")
        with open(p, "wb") as f:
            f.write(b"this is not an image")
        with self.assertRaises(core.ImageError):
            core.load_image(p)

    def test_missing_file(self):
        with self.assertRaises(core.ImageError):
            core.load_image(self._path("nope.jpg"))

    def test_grayscale_to_rgb(self):
        p = self._path("gray.png")
        Image.new("L", (20, 30), 128).save(p)
        arr = core.load_image(p)
        self.assertEqual(arr.shape, (30, 20, 3))

    def test_rgba_composited_on_white(self):
        p = self._path("rgba.png")
        Image.new("RGBA", (10, 10), (255, 0, 0, 0)).save(p)  # 全透明
        arr = core.load_image(p)
        self.assertTrue((arr == 255).all(), "透明区域应合成为白色")

    def test_exif_orientation(self):
        p = self._path("exif.jpg")
        im = Image.new("RGB", (200, 100), (255, 0, 0))
        exif = Image.Exif()
        exif[0x0112] = 6  # Orientation = 6,应旋转 90 度
        im.save(p, exif=exif)
        arr = core.load_image(p)
        self.assertEqual((arr.shape[0], arr.shape[1]), (200, 100), "EXIF 方向未生效")

    def test_downscale_huge(self):
        p = self._path("huge.png")
        Image.new("RGB", (core.MAX_SIDE + 500, 40), BLUE).save(p)
        arr = core.load_image(p)
        self.assertLessEqual(max(arr.shape[:2]), core.MAX_SIDE)


class TestBackground(unittest.TestCase):
    def test_blue_bg_to_white_and_keep_shirt(self):
        img = make_portrait()
        out, mask = core.replace_blue_background(img)
        # 背景四角应变成纯白
        for y, x in [(5, 5), (5, 314), (100, 5), (100, 314)]:
            self.assertTrue((out[y, x] >= 250).all(),
                            f"背景角落 {(y, x)} 未变白: {out[y, x]}")
        # 蓝色衣服应保留(蓝色通道仍明显高于红色通道)
        c = out[330, 160].astype(int)
        self.assertGreater(c[2], c[0] + 50, f"蓝色衣服被误删: {c}")
        # 人脸中心不受影响
        diff = np.abs(out[150, 160].astype(int) - np.array(SKIN)).max()
        self.assertLessEqual(diff, 25, "人脸颜色被意外改变")

    def test_edge_only_off_removes_shirt(self):
        img = make_portrait()
        out, _ = core.replace_blue_background(img, edge_connected_only=False)
        self.assertTrue((out[330, 160] >= 250).all(),
                        "关闭边缘连通限制后,蓝色衣服也应被替换")

    def test_close_fills_small_hole(self):
        img = make_portrait(blue_shirt=False)
        img[30:33, 30:33] = (128, 128, 128)  # 背景上的小噪点
        out, _ = core.replace_blue_background(img, morph_size=7)
        self.assertTrue((out[31, 31] >= 250).all(), "闭运算未填补背景小空洞")

    def test_skip_background(self):
        img = make_portrait()
        out, mask = core.apply_background(img, skip_bg=True)
        self.assertTrue((out == img).all())
        self.assertEqual(mask.max(), 0)

    def test_bad_channels(self):
        with self.assertRaises(core.ImageError):
            core.replace_blue_background(np.zeros((10, 10), np.uint8))

    def test_auto_detect_handles_shadow_gradient(self):
        """自动模式:背景带渐变阴影(角落只有 45% 亮度)也应完整替换。"""
        img = make_portrait().astype(np.float32)
        h = img.shape[0]
        shade = np.linspace(1.0, 0.45, h)[:, None, None]  # 从上到下渐暗
        img = (img * shade).astype(np.uint8)
        img[220:h, 80:240] = SKIN  # 人物区域恢复原色,只让背景带阴影
        out, _ = core.replace_blue_background(img, auto_detect=True)
        for y, x in [(5, 5), (390, 5), (390, 314)]:  # 含最暗的底部角落
            self.assertTrue((out[y, x] >= 250).all(),
                            f"阴影背景 {(y, x)} 未替换: {out[y, x]}")

    def test_manual_mode_still_works(self):
        img = make_portrait()
        out, _ = core.replace_blue_background(img, auto_detect=False)
        self.assertTrue((out[5, 5] >= 250).all())
        c = out[330, 160].astype(int)
        self.assertGreater(c[2], c[0] + 50, "手动模式误删蓝色衣服")

    def test_despill_does_not_blacken_missed_blue(self):
        """去蓝边限幅:漏检的强蓝色区域不应被压成黑色(此前的黑斑问题)。"""
        img = np.zeros((200, 200, 3), np.uint8)
        img[:] = BLUE
        img[:, 100:] = (90, 60, 220)  # 右半是偏紫的蓝(H≈130),手动窄阈值检测不到
        out, mask = core.replace_blue_background(
            img, auto_detect=False, hue_min=100, hue_max=120, despill=1.0)
        self.assertEqual(mask[:, 150:].max(), 0, "偏紫区域不应进入遮罩")
        # 紧邻遮罩边界的漏检像素:蓝色通道最多被削 DESPILL_MAX_CORRECTION,不会变黑
        c = out[100, 103].astype(int)
        self.assertGreaterEqual(c[2], 220 - core.DESPILL_MAX_CORRECTION - 1,
                                f"漏检蓝色被过度压暗: {c}")

    def test_blue_tie_touching_bottom_border_kept(self):
        """延伸到照片底边的蓝色领带不应被当作背景(种子不取底边)。"""
        img = make_portrait(blue_shirt=False)
        img[300:400, 145:175] = BLUE  # 领带:从胸口一直延伸到图片底边
        out, mask = core.replace_blue_background(img)
        c = out[395, 160].astype(int)
        self.assertGreater(c[2], c[0] + 50, f"接触底边的蓝色领带被误删: {c}")
        self.assertEqual(mask[395, 160], 0)
        # 背景仍应正常替换
        self.assertTrue((out[5, 5] >= 250).all())

    def test_grabcut_refine_smoke(self):
        """GrabCut 精细化:背景仍变白,蓝色衣服仍被保留。"""
        img = make_portrait()
        out, _ = core.replace_blue_background(img, use_grabcut=True)
        self.assertTrue((out[5, 5] >= 250).all())
        c = out[330, 160].astype(int)
        self.assertGreater(c[2], c[0] + 50, "GrabCut 后蓝色衣服被误删")


class TestCrop(unittest.TestCase):
    def test_auto_center(self):
        x0, y0, side = core.compute_crop_box(400, 300)
        self.assertEqual((x0, y0, side), (50, 0, 300))

    def test_clamp_inside(self):
        x0, y0, side = core.compute_crop_box(400, 300, size_pct=50,
                                             cx_pct=0, cy_pct=100)
        self.assertEqual(side, 150)
        self.assertEqual((x0, y0), (0, 150), "裁剪框应被钳制在图片内")
        self.assertLessEqual(x0 + side, 400)
        self.assertLessEqual(y0 + side, 300)

    def test_crop_square_bounds(self):
        img = np.zeros((100, 100, 3), np.uint8)
        with self.assertRaises(core.ImageError):
            core.crop_square(img, 60, 60, 50)  # 右下越界
        with self.assertRaises(core.ImageError):
            core.crop_square(img, -1, 0, 50)  # 负坐标
        out = core.crop_square(img, 10, 20, 50)
        self.assertEqual(out.shape, (50, 50, 3))


class TestPadToSquare(unittest.TestCase):
    def test_portrait_pads_left_right_white(self):
        img = np.full((400, 320, 3), 100, np.uint8)
        out = core.pad_to_square(img)
        self.assertEqual(out.shape, (400, 400, 3))
        self.assertTrue((out[:, :40] == 255).all(), "左侧应为纯白填充")
        self.assertTrue((out[:, -40:] == 255).all(), "右侧应为纯白填充")
        self.assertTrue((out[:, 40:360] == 100).all(), "原图内容不应改变")

    def test_landscape_pads_top_bottom(self):
        img = np.full((200, 300, 3), 100, np.uint8)
        out = core.pad_to_square(img)
        self.assertEqual(out.shape, (300, 300, 3))
        self.assertTrue((out[:50] == 255).all())
        self.assertTrue((out[-50:] == 255).all())

    def test_odd_diff_still_square(self):
        img = np.zeros((401, 320, 3), np.uint8)
        out = core.pad_to_square(img)
        self.assertEqual(out.shape, (401, 401, 3))

    def test_square_unchanged(self):
        img = np.full((128, 128, 3), 66, np.uint8)
        out = core.pad_to_square(img)
        self.assertTrue((out == img).all())

    def test_replicate_fill(self):
        img = np.full((100, 60, 3), 100, np.uint8)
        img[:, 0] = (10, 200, 30)   # 左边缘一列特殊颜色
        img[:, -1] = (200, 10, 30)  # 右边缘一列特殊颜色
        out = core.pad_to_square(img, fill="replicate")
        self.assertEqual(out.shape, (100, 100, 3))
        self.assertTrue((out[:, 0] == (10, 200, 30)).all(), "左侧应延伸左边缘颜色")
        self.assertTrue((out[:, -1] == (200, 10, 30)).all(), "右侧应延伸右边缘颜色")

    def test_pad_then_resize_pipeline(self):
        """填充 → 缩放 → 保存的完整链路。"""
        img = make_portrait()  # 400×320 竖图
        replaced, _ = core.replace_blue_background(img)
        sq = core.pad_to_square(replaced)
        self.assertEqual(sq.shape[0], sq.shape[1])
        final = core.resize_square(sq, 512)
        self.assertEqual(final.shape, (512, 512, 3))


class TestOutput(unittest.TestCase):
    def test_resolve_sizes(self):
        self.assertEqual(core.resolve_output_size(core.SIZE_KEEP, None, 777), 777)
        self.assertEqual(core.resolve_output_size("256×256", None, 100), 256)
        self.assertEqual(core.resolve_output_size("512×512", None, 100), 512)
        self.assertEqual(core.resolve_output_size("1024×1024", None, 100), 1024)
        self.assertEqual(core.resolve_output_size(core.SIZE_CUSTOM, 640, 100), 640)

    def test_resolve_size_errors(self):
        for bad in (None, "", "abc", 5, 100000, 3.5):
            with self.assertRaises(core.ImageError):
                core.resolve_output_size(core.SIZE_CUSTOM, bad, 100)

    def test_resize(self):
        img = np.full((300, 300, 3), 200, np.uint8)
        self.assertEqual(core.resize_square(img, 256).shape, (256, 256, 3))
        self.assertEqual(core.resize_square(img, 1024).shape, (1024, 1024, 3))
        self.assertEqual(core.resize_square(img, 300).shape, (300, 300, 3))
        with self.assertRaises(core.ImageError):
            core.resize_square(np.zeros((100, 120, 3), np.uint8), 256)

    def test_save_jpg_png(self):
        tmp = tempfile.mkdtemp(prefix="idp_out_")
        img = make_portrait()
        out, _ = core.replace_blue_background(img)
        box = core.compute_crop_box(out.shape[1], out.shape[0])
        sq = core.crop_square(out, *box)
        for fmt, name in (("JPG", "a.jpg"), ("PNG", "a.png")):
            p = os.path.join(tmp, name)
            core.save_image(sq, p, fmt, 95)
            with Image.open(p) as im:
                self.assertEqual(im.size, (sq.shape[1], sq.shape[0]))
                self.assertEqual(im.mode, "RGB", "导出不应包含透明通道")


class TestFullPipeline(unittest.TestCase):
    def test_end_to_end(self):
        """完整流程:加载 → 换背景 → 裁剪 → 缩放 → 保存,再读回验证。"""
        tmp = tempfile.mkdtemp(prefix="idp_e2e_")
        src = os.path.join(tmp, "portrait.png")
        Image.fromarray(make_portrait()).save(src)

        img = core.load_image(src)
        replaced, _ = core.apply_background(img, skip_bg=False)
        h, w = replaced.shape[:2]
        x0, y0, side = core.compute_crop_box(w, h)
        cropped = core.crop_square(replaced, x0, y0, side)
        target = core.resolve_output_size("512×512", None, side)
        final = core.resize_square(cropped, target)
        out_path = core.save_image(final, os.path.join(tmp, "out.jpg"), "JPG", 95)

        with Image.open(out_path) as im:
            self.assertEqual(im.size, (512, 512), "输出必须是 1:1 正方形")
            arr = np.asarray(im)
        # 验证 RGB 通道顺序正确:结果里应有肤色(R > B),若通道颠倒则 B > R
        center = arr[256, 256].astype(int)
        self.assertGreater(center[0], center[2],
                           f"通道顺序疑似错误(应为肤色 R>B): {center}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
