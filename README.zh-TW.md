<!-- 翻譯自 README.md(2026-12-11 版)。只翻 "For AI agents" 以上的章節，英文版更新時一起改。 -->

<div align="center">

<h1>wifi-wall-mapping</h1>

<p><strong>模擬一台 Wi-Fi AP 用 CSI 多路徑找出房間牆面能有多準。</strong></p>

[![License](https://img.shields.io/github/license/zyx1121/wifi-wall-mapping?style=flat-square)](LICENSE)

[English](README.md) | **繁體中文** | [简体中文](README.zh-CN.md)

</div>

![Wall detection rate against bandwidth, for 2, 4 and 8 AP antennas and 5 estimators](results/stage2/detect_vs_bw.png)

單一 client 位置、SNR 30 dB 下的牆面偵測率(每個點 100 個隨機位置)。天線數和頻寬一樣有用：用 MUSIC 時，8 根天線 80 MHz 找到的牆比 4 根天線 160 MHz 多。

看 3 台 AP 在一個人走過每個房間時畫出整間公寓。頁面顯示牆面、房間與訊號圖：[dev.zyx.tw/wall-mapping](https://dev.zyx.tw/wall-mapping)。

家用 AP 會把每面牆看成 client 的一個回波。這個 repo 量測 AP 算出的牆面離真實位置多近，並看它如何隨頻寬、天線數、估計器與硬體誤差改變。

## 功能

- **合成 CSI**：6.425 GHz 下 80、160、320 MHz 的 802.11 子載波，用精確的寬頻陣列響應。
- **比較 5 種估計器**：IFFT、OMP、NOMP、角度與延遲聯合的 MUSIC，以及 Matrix Pencil。
- **加入硬體誤差**：隨機封包相位、時間偏移、天線相位、AGC、8 位元量化與 RF 鏈漣波。
- **融合多個 client 位置**：把候選牆面分群、檢查一致性，並解出未知的 LoS 長度。
- **圍出房間**：用牆線切開平面，再合併走路路徑連起來的區塊。
- **模擬牆面材質**：依 ITU-R P.2040 算多層牆的反射與穿透。
- **擬合牆面損耗**：用直射路徑的振幅算出每面牆的損耗與訊號圖。
- **追蹤手機**：EKF 融合手機的航位推算、AP 的直射路徑角度與 FTM 距離。

## 結果

各階段的問題、數據表與圖在[英文版的 Results](README.md#results)。參考設定是 160 MHz、4 根天線、30 dB。

## 重現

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

Stage 11 需要 [Swiss Dwellings v3.0.0](https://zenodo.org/records/7788422) 的 `geometries.csv`(CC BY 4.0，1.1 GB)。把 `SWISS_CSV` 設成它的路徑。預設路徑是 repo 旁邊的 `../data/swiss-dwellings/geometries.csv`。Git 不保存這份資料。

每個 script 把 JSON 與 PNG 寫到 `results/<stage>/`。`demo_walk.py` 寫出 `demo/` 網頁 demo 播放的走路路徑。在 8 核 CPU 上，stage 2 要 29 分鐘，stage 3 要 15 分鐘。stage 4 要 28 分鐘，stage 5 要 7 分鐘，stage 6 要 15 分鐘。stage 7 與 8 重用 stage 6 的連線。stage 9 約 25 分鐘，stage 10 約 20 分鐘。stage 11 約 1 小時。

## 運作方式

```mermaid
flowchart LR
  A[Room and client position] --> B[Image-source paths]
  B --> C[CSI with hardware errors]
  C --> D[Estimator: angle and delay per path]
  D --> E[Mirror image of the client]
  E --> F[Wall = bisector of client and image]
  F --> G[Fuse many client positions]
```

模型是 2D。AP 裝在一面牆上，用線性陣列，所以只量得到角度的餘弦。Wi-Fi 給的延遲是相對於 LoS 路徑，所以 LoS 長度必須已知，可用 FTM 量，或靠融合解出。地板與天花板的反射是可選的干擾(2.5D)。

## 其他

給 AI agent 的結構化資訊與開發說明在[英文版](README.md#for-ai-agents)。

## 授權

[MIT](LICENSE)。Stage 11 讀的 Swiss Dwellings 資料維持 CC BY 4.0。
