<!-- 翻译自 README.md(2026-12-11 版)。只翻 "For AI agents" 以上的章节，英文版更新时一起改。 -->

<div align="center">

<h1>wifi-wall-mapping</h1>

<p><strong>模拟一台 Wi-Fi AP 用 CSI 多路径找出房间墙面能有多准。</strong></p>

[![License](https://img.shields.io/github/license/zyx1121/wifi-wall-mapping?style=flat-square)](LICENSE)

[English](README.md) | [繁體中文](README.zh-TW.md) | **简体中文**

</div>

![Wall detection rate against bandwidth, for 2, 4 and 8 AP antennas and 5 estimators](results/stage2/detect_vs_bw.png)

单一 client 位置、SNR 30 dB 下的墙面侦测率(每个点 100 个随机位置)。天线数和带宽一样有用：用 MUSIC 时，8 根天线 80 MHz 找到的墙比 4 根天线 160 MHz 多。

看 3 台 AP 在一个人走过每个房间时画出整间公寓。页面显示墙面、房间与信号图：[dev.zyx.tw/wall-mapping](https://dev.zyx.tw/wall-mapping)。

家用 AP 会把每面墙看成 client 的一个回波。这个 repo 量测 AP 算出的墙面离真实位置多近，并看它如何随带宽、天线数、估计器与硬件误差改变。

## 功能

- **合成 CSI**：6.425 GHz 下 80、160、320 MHz 的 802.11 子载波，用精确的宽带数组响应。
- **比较 5 种估计器**：IFFT、OMP、NOMP、角度与延迟联合的 MUSIC，以及 Matrix Pencil。
- **加入硬件误差**：随机封包相位、时间偏移、天线相位、AGC、8 比特量化与 RF 链涟波。
- **融合多个 client 位置**：把候选墙面分群、检查一致性，并解出未知的 LoS 长度。
- **围出房间**：用墙线切开平面，再合并走路路径连起来的区块。
- **模拟墙面材质**：依 ITU-R P.2040 算多层墙的反射与穿透。
- **拟合墙面损耗**：用直射路径的振幅算出每面墙的损耗与信号图。
- **追踪手机**：EKF 融合手机的航位推算、AP 的直射路径角度与 FTM 距离。

## 结果

各阶段的问题、数据表与图在[英文版的 Results](README.md#results)。参考设置是 160 MHz、4 根天线、30 dB。

## 重现

```sh
uv sync
cd experiments
uv run python stage1.py
uv run python stage2.py 100
uv run python stage3.py 100
uv run python stage4.py 12
uv run python stage5.py
uv run python stage6.py
uv run python stage7.py
uv run python stage8.py
uv run python stage9.py
uv run python stage10.py
uv run python swiss_pick.py 12 0
uv run python stage11.py
```

Stage 11 需要 [Swiss Dwellings v3.0.0](https://zenodo.org/records/7788422) 的 `geometries.csv`(CC BY 4.0，1.1 GB)。把 `SWISS_CSV` 设成它的路径。预设路径是 repo 旁边的 `../data/swiss-dwellings/geometries.csv`。Git 不保存这份数据。

每个 script 把 JSON 与 PNG 写到 `results/<stage>/`。`demo_walk.py` 写出 `demo/` 网页 demo 播放的走路路径。在 8 核 CPU 上，stage 2 要 29 分钟，stage 3 要 15 分钟。stage 4 要 28 分钟，stage 5 要 7 分钟，stage 6 要 15 分钟。stage 7 与 8 重用 stage 6 的连接。stage 9 约 25 分钟，stage 10 约 20 分钟。stage 11 约 1 小时。

## 运作方式

```mermaid
flowchart LR
  A[Room and client position] --> B[Image-source paths]
  B --> C[CSI with hardware errors]
  C --> D[Estimator: angle and delay per path]
  D --> E[Mirror image of the client]
  E --> F[Wall = bisector of client and image]
  F --> G[Fuse many client positions]
```

模型是 2D。AP 装在一面墙上，用线性数组，所以只量得到角度的余弦。Wi-Fi 给的延迟是相对于 LoS 路径，所以 LoS 长度必须已知，可用 FTM 量，或靠融合解出。地板与天花板的反射是可选的干扰(2.5D)。

## 其他

给 AI agent 的结构化信息与开发说明在[英文版](README.md#for-ai-agents)。

## 授权

[MIT](LICENSE)。Stage 11 读的 Swiss Dwellings 数据维持 CC BY 4.0。
