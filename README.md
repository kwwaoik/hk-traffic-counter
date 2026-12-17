# HK Traffic Vision — 香港交通流量 AI 統計與即時學習平台

純瀏覽器本地運算的香港交通調查 Web App：打開網頁即用，**免安裝、免公司電腦 Admin 權限、影片全程不離機、零雲端 API 費用**。

- **線上使用網址 (GitHub Pages)**：https://kwwaoik.github.io/hk-traffic-counter/

---

## 核心功能與特色 (v2 全面提速與鏡頭防震版)

1. **多核 CPU 加速與免安裝私隱架構**
   - 透過同源 `coi-serviceworker.js` 自動解鎖跨來源隔離（COOP/COEP），喺 GitHub Pages 亦可啟用 **多執行緒 WASM SIMD（如 6 核 i5-8500 自動使用 5 核推論）**；支援 WebGPU 自動加速。
   - **順序串流解碼（`requestVideoFrameCallback`）**＋**過線單次裁圖**，配合 **3 FPS 省時抽幀**、**分析時隱藏即時預覽**及 **極速純 YOLO 大類模式**，文書機亦可高速跑片。
   - 影片完全留在本機硬碟處理，**零上傳、免 Admin 權限**；支援 **公司防火牆離線 `.onnx` 匯入**（右上角「模型與離線匯入」）。

2. **輕量級鏡頭防震追蹤（背景靜態錨點補償）**
   - 專為戶外天橋微震、風吹腳架或輕微手持晃動設計：自動抽取 `160×90` Sobel 邊緣圖並**遮罩排除移動車輛／巴士區域**，對齊靜態背景邊緣計算即時位移 `(dx, dy)`（每幀僅約 1.5 ms）。
   - 虛擬偵測線會自動「黐實」震動緊嘅路面同步偏移，並將泊喺線邊嘅死車鎖定於基準座標，杜絕震動誤數。

3. **多段影片調查專案 & 香港 11 類標準即時學習**
   - 支援一次加入多條分段影片（GoPro / CCTV / 手機）自動串連成完整時間線，並設定真實開拍時間。
   - 分類清單：`PC` 私家車、`Taxi` 的士、`PLB` 公共小巴、`LGV` 輕型貨車/Van、`MGV` 中型貨車、`HGV` 重型貨車、`SB` 單層巴士、`DB` 雙層巴士、`MC` 電單車、`Cycle` 單車、`Ped` 行人。
   - 採用高速 **`SigLIP 2 (patch32-256 int8)`** 視覺模型＋ **Google Photos 式聚類批量覆核**：1 鍵批量確認即寫入 **k-NN 指紋庫**，並即時重算其餘待覆核目標。

4. **團隊零私隱共用 & 專業 Excel 報表**
   - **零私隱團隊指紋庫 (`.hkbank.json`)**：只含純數學向量與標籤（零相片、零車牌風險）。
   - **本機 YOLO 訓練集匯出 (`.zip`)**：原始車輛截圖只留本機，可打包匯出或一鍵清空。
   - **格式化 Excel 報表 (`.xlsx`)**：自動切分每 15 分鐘時段、分方向統計、自動計算最高峰連續 1 小時 **Peak Hour** 及 **PHF**、支援即時修改香港 **PCU 當量**，並提供「中英雙語」或「純英文標準簡稱」匯出選項。

---

## 本機開發 (Local Development)

```bash
npm install
node scripts/download-models.mjs
npm run dev
```

執行單元與防震測試、模型驗證及實片管線測試：

```bash
npx tsx scripts/test-core.ts
node scripts/verify-models.mjs
npx tsx scripts/verify-video-pipeline.ts
```
