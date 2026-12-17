# HK Traffic Vision — 香港交通流量 AI 統計與即時學習平台

純瀏覽器本地運算的香港交通調查 Web App：打開網頁即用，**免安裝、免公司電腦 Admin 權限、影片全程不離機、零雲端 API 費用**。

- **線上使用網址 (GitHub Pages)**：https://kwwaoik.github.io/hk-traffic-counter/

---

## 核心功能與特色

1. **免安裝・私隱零上傳架構**
   - 採用 **ONNX Runtime Web (WebGPU 優先，自動降級 CPU WASM)** 於瀏覽器本機運行 **YOLOv10 + ByteTrack + SigLIP 2**，影片完全留在本機硬碟處理。
   - 支援 **同網域模型快取** 與 **公司防火牆離線 `.onnx` 匯入**（於右上角「模型與離線匯入」一鍵匯入本機模型包）。

2. **多段影片調查專案 & 虛擬偵測線**
   - 支援一次加入多條自動分段影片（GoPro / CCTV / 手機），自動串連成完整時間線（例如 2 小時調查），並可設定真實開拍時間。
   - 可在畫面上自由繪製多條虛擬偵測線、命名雙向方向（A→B / B→A）、限定車／人過線計數、儲存常用鏡頭範本；未畫線時亦支援全畫面自動計數。
   - 長片分析定時將斷點進度儲存於瀏覽器 IndexedDB，支援暫停／續傳。

3. **香港運輸署 11 類標準分類 + Google Photos 式即時學習**
   - 分類清單：`PC` 私家車、`Taxi` 的士、`PLB` 公共小巴、`LGV` 輕型貨車/Van、`MGV` 中型貨車、`HGV` 重型貨車、`SB` 單層巴士、`DB` 雙層巴士、`MC` 電單車、`Cycle` 單車、`Ped` 行人。
   - **三階段離線即時學習**：對模型信心度較低的目標自動按外觀聚類分組 → 1 鍵批量確認 → 寫入本機 **k-NN 車種指紋庫** → 即時重算其餘未覆核目標，越用越準、無需重新訓練。
   - **QA 抽查修正**：點擊任何車輛縮圖即時跳轉原片該秒重播核對，支援行內改類、刪除誤數及 `+1` 手動補漏數。

4. **團隊公私分離共用 & 專業 Excel 報表**
   - **零私隱團隊指紋庫 (`.hkbank.json`)**：只包含純數學向量與分類標籤（**零相片、零車牌私隱風險**），方便團隊互相匯入合併。
   - **本機 YOLO 訓練集匯出 (`.zip`)**：原始車輛截圖只留本機，可打包匯出供日後微調或一鍵清空。
   - **格式化 Excel 報表 (`.xlsx`)**：自動切分每 15 分鐘時段、分方向統計、自動計算最高峰連續 1 小時 **Peak Hour** 及 **PHF**、支援即時修改香港 **PCU 私家車當量**，並提供「中英雙語」或「純英文標準簡稱」匯出選項。

---

## 本機開發 (Local Development)

```bash
npm install
node scripts/download-models.mjs
npm run dev
```

執行單元測試與實片管線驗證：

```bash
npx tsx scripts/test-core.ts
npx tsx scripts/verify-models.mjs
npx tsx scripts/verify-video-pipeline.ts
```
