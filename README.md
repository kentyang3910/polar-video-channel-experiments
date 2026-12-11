# Polar 码与 HEVC 信道实验

本仓库收录两项 Polar 码 AWGN 基线与两项 HEVC 视频对照。图表数据来自实验记录，按固定相对路径保存。

| 实验 | 入口 | 原始结果 |
| --- | --- | --- |
| AWGN BP，码长与迭代数对比 | [awgn_bp_comparison.py](code/polar_scl/awgn_bp_comparison.py) | [逐点 CSV、配置、WER 图](code/polar_scl/result/awgn_bp/) |
| AWGN SCL，码长与列表大小对比 | [awgn_length_comparison.py](code/polar_scl/awgn_length_comparison.py) | [三个码长的逐点 CSV、配置、WER 图](code/polar_scl/result/awgn/) |
| A，混合 IDS 下 SC 与 SCL 的视频重建 | [video_ids.py](video/video_ids.py) | [配置、逐码块及逐帧结果](video/A_ids_video/) |
| B，同一 GOP 的 P 帧丢失位置对照 | [loss_position.py](video/loss_position.py) | [逐帧记录、图、受损 HEVC](video/B_loss_position/) |

## 运行

Python 3.12 与 FFmpeg（含 libx265 和 ffprobe）。把 FFmpeg 的 `bin` 加入 PATH，也可分别用环境变量 `FFMPEG` 和 `FFPROBE` 指向可执行文件。AWGN BP 还需要 `sionna-no-rt==2.2.0` 和其兼容的 PyTorch。归档检验使用的 Windows FFmpeg 为 9.1 essentials，版本和 x265 参数记录于 `video/shared/*/config.json`。

```powershell
python -m pip install -r requirements.txt
python code/polar_scl/awgn_length_comparison.py --plot-only
python video/video_common.py
python video/loss_position.py
python video/video_ids.py --verify
```

```powershell
python -m pip install sionna-no-rt==2.2.0
python code/polar_scl/awgn_bp_comparison.py --plot-only
```

任务 A 的 `--pilot-only` 会完成候选工作点试验。正式实验调用 `python video/video_ids.py --workers 6`，每个序列与工作点各运行 20 个配对种子。归档的 `config.json` 锁定工作点与本次并行度。验证或改用其他并行度时，可将 `--out` 指到独立的空目录，并用同一目录执行 `video_common.py --out`。正式实验逐种子落盘，可续跑。依赖版本、硬件与计时口径见任务 A 配置。

## 资料与数据

- 原始测试视频由 [Xiph Derf's Test Media Collection](https://media.xiph.org/video/derf/) 提供。准备脚本下载彩色 QCIF 源文件，读取 Y4M 帧率，按 64 个原始显示时隙评分。完整下载文件及解码 YUV 由准备脚本生成。
- [Koremura 与 Kaneko，2020](https://www.jstage.jst.go.jp/article/transfun/E103.A/4/E103.A_2019EAP1079/_article) 第 3、4 节给出有界漂移模型与 SC 递推。实验 A 使用项目的 Polar 位序和 AWGN 构造所得信息位集合。CRC 只在完整切片重组后检错。
- 实验 B 报告实际 FFmpeg 输出与应用层补帧。逐帧是否和无误码 HEVC 重建一致按亮度 MSE 判断，画质 PSNR 与 SSIM 另以原始视频为参照。
