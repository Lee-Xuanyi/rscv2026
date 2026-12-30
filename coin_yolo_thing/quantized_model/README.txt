OPEN160 台幣硬幣辨識｜KV260 測試與 DPU 效能比較

1. 先檢查 B4096
B4096/ 內含 NEEDS_REVIEW_B4096.zip 的全部檔案。已編譯的模型是 OPEN160_B4096.xmodel。
請先讀 report.json。狀態為 REVIEW_PARTITIONS，尚未上板測試。
請核對板上載入的 DPU fingerprint 是否符合 0x101000016010407。
全圖有 58 個 DPU 子圖、71 個 CPU 子圖、1 個 USER 子圖。請確認執行程式能處理完整運算圖及子圖間傳遞，只跑一個 DPU 子圖無法完成辨識。
本包未附板端執行程式或硬體 overlay。comparison.csv 為離線比較，不能當作板端實測。

2. 換 DPU 架構時再用 RECOMPILE_ONLY/
quantized.xmodel 是 INT8 量化後、指定硬體編譯前的模型。使用各目標對應的 arch.json 分別編譯，再配合相符的板端硬體配置測試。每個版本分開保存，重新檢查子圖。
比較時請使用相同測試圖片、前後處理與計時範圍，記錄架構、時脈、核心數、延遲及 FPS。

3. 核對推論設定
類別 ID 0、1、2、3 依序對應 1、10、5、50 元。詳見 classes.json 和 inference.json。
輸入為 640×640，等比例縮放補邊 114，RGB，除以 255。實際張量排列和定點縮放須依編譯結果處理。
核對輸出名稱及順序，依 stride 8、16、32 解碼，使用 DFL 16、sigmoid、跨類別 NMS，conf 0.25、IoU 0.5，最後依面額加總。
