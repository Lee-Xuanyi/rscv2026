# OPEN+160｜KV260 部署前檢查

這是部署準備包。尚未完成 INT8、XMODEL 編譯或上板。原始權重來自 OPEN+160_CONFO25_50_val.zip，和門檻 0.35 的版本逐位元相同。

## 1　準備 Ubuntu
將 ZIP 複製到課程 Ubuntu 的 Vitis-AI 專案目錄，在該目錄執行以下指令。課程 Lab 4-2 第 13 頁使用 2.5.0 映像，請先確認課程虛擬機有此映像與對應版本的 docker_run.sh。

    unzip OPEN160_KV260_start.zip
    python3 coin_kv260/check.py --files-only
    docker images
    ./docker_run.sh xilinx/vitis-ai:2.5.0

若已在容器內，直接從下一節開始。若容器看不到 coin_kv260，檢查專案掛載目錄。

## 2　先跑浮點檢查
在容器內執行

    conda env list
    conda activate vitis-ai-pytorch
    cd /workspace/coin_kv260
    python check.py

若專案掛載路徑不同，改用實際路徑。程式先核對檔案，再從 model/fused.npz 重建 raw_model.py，對比一張驗證照的六個原始輸出與本機 NumPy 參考值。最後檢查 Inspector 是否可匯入及編譯器路徑。未指定目標時略過 DPU 檢查。發生差異或套件錯誤請先保留完整輸出，不必在舊容器升級 PyTorch。

## 3　確認單一 DPU
在已載入預期 overlay、有 VART 工具的板子上執行 xdputil query，或取得該硬體設計對應的 arch.json。arch/course_reference.json 取自現有 KV260_calibration.zip，僅作參考。未核對前請勿假定適用。確認後在容器執行下列指令，將 VERIFIED_TARGET 改成確認的 fingerprint 或目標名稱。

    python check.py --target VERIFIED_TARGET

查看報告中特別是 SiLU、切分、上採樣、串接和 CPU 子圖。只在確認運算支援及分區可行之後，才用 pytorch_nndct 依序進行 calib、test、export_xmodel，再用 vai_c_xir 與對應 arch.json 編譯。此包不含量化、編譯或板端推論程式。

## 4　資料與模型
- model/best.pt 保留原權重。model/model.yaml 取自 checkpoint。model/fused.npz 將 BN 併入卷積並用 float32 儲存，保留 SiLU。這是額外的部署實驗版本，尚待真實 PyTorch 與 Vitis AI 驗證。
- 來源為 YOLOv8n，Ultralytics 8.4.262，PyTorch 2.14.1+cu130，Python 3.13.18，50 輪。未記錄 Git commit。OPEN+160.ipynb 保留 Colab 程式，訓練紀錄內的暫存路徑已失效。
- calibration.txt 指向 dataset/train/images 的 201 張訓練圖。依 OPEN+160 的公開照片清單與自拍資料重建。驗證 28 張、測試 20 張均不參與校正。公開資料授權及變更見 records/source.txt。dataset/data.yaml 採相對路徑，若使用 Ultralytics 驗證請設定 path 為容器內 dataset 的絕對路徑。
- 固定輸入 1×3×640×640，等比例縮放、置中補邊 114、RGB、除以 255。固定方形與 Colab 單張推論的最小補邊可能不同，先重測相同前處理的浮點基準。板端依實際張量布局、量化尺度處理。
- 六個輸出依次為 stride 8、16、32 各一對框分布與分類 logits。框為 4×16 通道，類別為 4 通道。CPU 仍需 DFL 解碼、分類 sigmoid、跨類別 NMS（IoU 0.50）、還原座標、計算金額。依模型 ID 0、1、2、3 對應 1、10、5、50 元，使用門檻 0.25。板端需重新核對輸出順序與反量化。
- 原始 Colab 驗證金額 25/28，平均絕對誤差 0.50 元。另存的測試報表 12/20，平均絕對誤差 4.05 元。測試 ZIP 未含權重，無法只用該 ZIP 驗證模型身分。保留測試集做最終比較，請勿用來調整門檻。
- AMD UG1414 https://docs.amd.com/r/2.5-English/ug1414-vitis-ai/Inspect-Float-Model-Before-Quantization
- AMD UG1414 https://docs.amd.com/r/2.5-English/ug1414-vitis-ai/PyTorch-Workflow
- AMD UG1354 https://docs.amd.com/r/2.5-English/ug1354-xilinx-ai-sdk/Using-the-xdputil-Tool
