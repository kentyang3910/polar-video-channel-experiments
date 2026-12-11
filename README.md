# Polar 码与 HEVC 信道实验

本仓库收录两项 Polar 码 AWGN 基线与两项 HEVC 视频对照。图表数据来自实验记录，按固定相对路径保存。

| 实验 | 入口 | 原始结果 |
| --- | --- | --- |
| AWGN BP，码长与迭代数对比 | [awgn_bp_comparison.py](code/polar_scl/awgn_bp_comparison.py) | [逐点 CSV、配置、WER 图](code/polar_scl/result/awgn_bp/) |
| AWGN SCL，码长与列表大小对比 | [awgn_length_comparison.py](code/polar_scl/awgn_length_comparison.py) | [三个码长的逐点 CSV、配置、WER 图](code/polar_scl/result/awgn/) |
| A，混合 IDS 下 SC 与 SCL 的视频重建 | [video_ids.py](video/video_ids.py) | [配置、逐码块及逐帧结果](video/A_ids_video/) |
| B，同一 GOP 的 P 帧丢失位置对照 | [loss_position.py](video/loss_position.py) | [逐帧记录、图、受损 HEVC](video/B_loss_position/) |

## 补测结果

正式 IDS 实验在两个工作点上各用 20 个配对种子。下表的画质差是每个种子先计算序列亮度 PSNR，再求 SCL 与 SC 的配对差和均值。

| 序列 | (p_I=p_D) | 丢失切片 SC → SCL | 配对 ΔY-PSNR（dB，95% 区间） |
| --- | ---: | ---: | ---: |
| Akiyo | 0.005 | 32 → 11 | +5.28 [2.12, 8.87] |
| Akiyo | 0.010 | 171 → 62 | +8.92 [5.74, 12.24] |
| Foreman | 0.005 | 96 → 33 | +7.10 [4.73, 9.57] |
| Foreman | 0.010 | 378 → 160 | +2.99 [1.91, 4.11] |

每组含 1,280 个切片。两种列表大小合计记录 92,960 行码块结果和 10,240 行逐帧结果。SCL 的平均单块线程 CPU 时间约为 SC 的 6.14–6.17 倍。完整码块错误率、补帧率、质量和计时见 [任务 A 汇总](video/A_ids_video/summary.csv)。

任务 B 只改变 Foreman 的一个 P 图像是否送入解码器。丢第 17 帧影响 15 个显示时隙，丢第 31 帧影响 1 个，两组从 IDR 32 开始与干净重建一致。序列 Y-PSNR 依次为 23.80、34.43 dB，无误码 HEVC 参照为 34.63 dB。 [任务 B 逐帧曲线](video/B_loss_position/loss_position.png)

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

- 原始测试视频由 [Xiph Derf's Test Media Collection](https://media.xiph.org/video/derf/) 提供。准备脚本下载彩色 QCIF 源文件，读取 Y4M 帧率，按 64 个原始显示时隙评分。每段视频的归档 `references_yuv.zip` 含实际使用的前 64 帧原始 YUV 和无误码解码 YUV。可解压到对应的 `video/shared/akiyo` 或 `video/shared/foreman`，也可用准备脚本从 Xiph 源重新生成。
- [Koremura 与 Kaneko，2020](https://www.jstage.jst.go.jp/article/transfun/E103.A/4/E103.A_2019EAP1079/_article) 第 3、4 节给出有界漂移模型与 SC 递推。实验 A 使用项目的 Polar 位序和 AWGN 构造所得信息位集合。CRC 只在完整切片重组后检错。
- 实验 B 报告实际 FFmpeg 输出与应用层补帧。逐帧是否和无误码 HEVC 重建一致按亮度 MSE 判断，画质 PSNR 与 SSIM 另以原始视频为参照。

## CSV 字段

- AWGN 每行对应一个码长、信噪比和译码参数。WER 等于 `block_errors / frames`，CSV 中字段名为 `BLER`。SCL 图的实心点表示相应运行在达到目标错帧数前停止。
- 任务 A 的 `blocks.csv` 每行对应一个码块和一个列表大小。配对键是 `sequence, seed, p_i, frame, block`。两个 L 共享接收串，长度与实际 I/D/S 事件数可逐行核对。`bit_errors` 排除末块补零，`k_bit_errors` 和 `block_error` 按整个 256 位输入统计。译码计时字段为纳秒，汇总计时排除每次试验的首块以规避编译缓存加载。
- 任务 A 的 `frames.csv` 同时记录切片 CRC、是否恢复到原切片字节、FFmpeg 是否输出和应用层补帧。亮度 PSNR 汇总先合并像素 MSE。配对区间对同一序列和工作点的 20 个种子重采样，差值方向为 (L=8) 减 (L=1)。
- 任务 B 的 `loss_position.csv` 使用从零编号的原始显示时隙，保存原始及无误码 HEVC 两套参照的亮度指标。图截取帧 15 至 33，CSV 保留全部 64 个时隙。
