# segdx 工具建構說明書

> 給實作者（Claude Code）的完整規格。本文件是唯一權威來源。
> 文件中標示 **[已定案]** 的決策不要自行更改；標示 **[待實測]** 的才是可以調整的部分。
> 每個設計決策都附了理由——理由存在是為了防止「順手優化」把刻意的設計改掉。

---

## 0. 專案目標

診斷 3D 細胞分割模型「分數為什麼不理想」，並量化前處理（CLAHE / dark）對模型表現的影響。

取代既有的 `segdiag` 專案。`segdiag` 的核心配對邏輯正確（已修過 2D/3D 計數 bug），但輸出組織混亂、體積過濾採破壞性刪除、缺少像素層指標、缺少計數層的結構化分析。segdx 保留其正確的部分，重做其餘。

**這個工具不做的事**：不評估 instance 分割品質（IoU 分佈、邊界精度等不是重點）。重點是**計數**——模型有沒有算對細胞數量，以及畫出來的 mask 位置對不對。

---

## 1. 資料與環境

### 1.1 目錄結構

```
<base_dir>/
  1/                                                  # sample 資料夾，名稱為 "1".."4"
    Flatten_561/                                      # 原始影像 (raw)，25 張 .tif
    Flatten_561_dark/                                 # 前處理影像（dark），25 張 .tif
    Flatten_561_mask/                                 # GT，25 張 .tif
    Flatten_561_v12_unet_baseline_mask.scroll-tif/    # 預測，25 張 .tif
    Flatten_561_v12_unet_clahe_mask.scroll-tif/
    Flatten_561_v12_unet_dark_mask.scroll-tif/
    Flatten_561_v12_unet_clahe_dark_mask.scroll-tif/
    Flatten_561_v12_swin_unetr_baseline_mask.scroll-tif/
    Flatten_561_v12_swin_unetr_clahe_mask.scroll-tif/
    Flatten_561_v12_swin_unetr_dark_mask.scroll-tif/
    Flatten_561_v12_swin_unetr_clahe_dark_mask.scroll-tif/
  2/ 3/ 4/                                            # 同上
```

- 每個 sample 25 張 z-slice，影像尺寸使得 `25 × H × W = 80,000,000` voxel
- 4 個 sample × 8 個模型 = 32 個評估組合
- **GT 在八個模型間完全相同**（`gt_count` 分別為 sample 1=141, 2=201, 3=759, 4=497）

### 1.2 實驗設計：2×2×2 析因

| 因子 | 值 |
|---|---|
| `arch` | `unet` / `swin_unetr` |
| `clahe` | `false` / `true` |
| `dark` | `false` / `true` |

- **`dark`** 是資料夾層級的前處理。訓練/推論時若 `dark=true`，自動改讀 `{raw_name}_dark` 資料夾。因此 `input_dir` 由 `dark` 旗標推導，**不要讓使用者手打**。
- **`clahe`** 是 pipeline 內即時套用的變換，磁碟上沒有對應資料夾。`clahe_dark` 的實際輸入是「`Flatten_561_dark` 再即時套 CLAHE」。
- 預測資料夾名稱前綴一律是 `Flatten_561`，**與實際使用的輸入無關**。因此檔案系統上沒有記錄推論用了哪份輸入，這個知識只存在於模型名的後綴約定裡。

---

## 2. 現有資產與 repo 定位

### 2.0 三個 repo 的位置關係

三個 repo 都在同一個 `projects/` 資料夾底下，彼此平行：

```
projects/
  Chulab-Signal_Segmentation/     # 訓練/推論/官方評估的主專案
    analysis.py                   # 官方評估腳本
    utils/metrics.py              # 官方指標函式庫
    evaluation_report.xlsx        # 黃金檔（實際位置依產出時的 --base_dir 而定）
  segdiag/                        # 舊診斷工具，唯讀參考，不修改
  segdx/                          # ← 本規格要建的新工具
```

**segdx 是獨立 repo，不要建在 `segdiag/` 裡面。** 理由：

1. 本規格的 §5 整節在說明 segdiag 做錯了什麼。若檔案放在 segdiag 內，實作者會同時看到「不要用 lexicographic sort」與隔壁正在使用它的 `io_utils.py`，容易誤判成「去改掉既有檔案」，進而牽動 segdiag 的 10 個 check。
2. segdiag 的 check 全部繞著 FN 分析與 instance 品質建立，共用 `InstanceRecord` schema；segdx 的 `instances.parquet` 欄位不同。同一 package 內要嘛維持兩套 schema，要嘛改 schema 後修 10 個 check，兩者都是與目標無關的工。
3. segdiag 已產出過結果（v12_diag 那批）。就地改寫會失去重跑舊診斷、與新結果對照的能力，寫論文時會需要。
4. 這不是重構：破壞性過濾 → 標注式、flat 輸出 → run_id 目錄、collect/check/writer → parity/診斷兩層。核心幾乎整個替換。

segdx 需要同時參照 `Chulab-Signal_Segmentation` 與 `segdiag` 兩個外部專案，獨立 repo 是最自然的定位。

### 2.1 不要修改（外部依賴，唯讀）

| 路徑 | 角色 |
|---|---|
| `../Chulab-Signal_Segmentation/analysis.py` | 官方評估腳本。parity 層必須完全複現其輸出。 |
| `../Chulab-Signal_Segmentation/utils/metrics.py` | 官方指標函式庫。parity 層使用，不要重寫。 |
| `evaluation_report.xlsx` | 由上述兩者產出的黃金檔，parity 層的 CI 驗收基準。複製一份到 `tests/golden/` 納入版控。 |

### 2.2 `metrics.py` 採 vendored，不用相對路徑 import

**[已定案]** 複製一份到 `vendor/metrics.py`，不要用 `sys.path` 指到 `../Chulab-Signal_Segmentation/utils/`。

理由：parity 層的正確性定義是「複現黃金檔」。若用相對路徑 import，哪天 `Chulab-Signal_Segmentation` 那邊改了 `metrics.py`，parity 層的行為會跟著變，但黃金檔測試**仍然會通過**（因為黃金檔是舊的），此時測試已經失去意義卻不會有任何提示。Vendored 一份則讓 parity 層的行為被凍結在版控裡。

配套要求：

- `vendor/metrics.py` 頂端註明來源 repo、複製日期、來源檔案的 SHA-256
- `run.json` 記錄 `vendor/metrics.py` 的 hash
- 加一個 `make check-vendor` 或等效指令，比對 vendored 版本與上游現況；不一致時**只警告不失敗**——升級是有意識的決策，需要同時更新黃金檔

### 2.3 移植清單（來自 `segdiag`，唯讀複製）

以下邏輯已驗證正確，複製過來即可，不需重新設計。**每個移植檔案頂端註明來源路徑與複製日期**，方便日後追溯。

| 來源（`segdiag/src/segdiag/`） | 移植到 | 備註 |
|---|---|---|
| `core/matching.py` 的 `CC3D_TO_SKIMAGE_CONNECTIVITY_3D` 與 `cc3d_to_skimage_connectivity()` | `labeling.py` | 6/18/26 → 1/2/3 轉換表，原樣移植 |
| `core/matching.py` 的 `_one_to_one_match()` | `matching.py` | 貪婪配對，已逐行比對確認與 `compute_object_metrics` 行為一致 |
| `core/io_utils.py` 的 `find_gt_folders` / `find_pred_folders` / `extract_model_name` | `io.py` | **移植時必須拿掉**：img_dir 的 fallback 探測（§5.3）、`_matches_filter` 子字串篩選（§5.4） |
| `checks/raw_image_quality.py` 的 `compute_image_quality_metrics()` | `quality.py` | §4.8 的共變量分析需要 |
| `checks/_visualization.py` | `plots.py` | z-context montage 繪圖，之後人工看圖時用 |
| `pyproject.toml`、`.pre-commit-config.yaml`、`.github/workflows/ci.yml` | 根目錄 | 直接沿用，省設定時間；改掉 package 名稱即可 |

**不要移植**：`core/pipeline.py`（collect 架構被兩層架構取代）、`core/schema.py`（欄位定義不同）、`core/writers.py`、`core/reporting.py`（輸出組織方式改為 run_id 目錄）、`checks/` 底下其餘全部（重點不是 instance 品質）。

---

## 3. 已確認的事實（不要重新推導）

### 3.1 `analysis.py` 執行時的實際參數

**跑 `evaluation_report.xlsx` 時沒有帶 `--config`**，所以全部走預設值：

| 參數 | 值 | 說明 |
|---|---|---|
| `min_iou` | `0.5` | |
| `min_size` | `0` | **不過濾**。`compute_object_metrics` 內是 `if min_size > 0` 才啟動過濾，所以完全沒觸發 |
| `connectivity` | `None` | skimage 預設 → 3D 陣列上等同 **26-connectivity**（滿連通） |
| `hd_percentile` | `95.0` | |
| 二值化 | `arr > 0` | 不是 `> 0.5 × max` |

### 3.2 `analysis.py` 的計算方式

- `accuracy` / `precision` / `recall` / `f1`：**整個 volume 的 tp/fp/fn/tn 累加後才算一次**（micro / global）
- `mcc` / `hausdorff` / `cldice` / `pr_auc`：**逐 2D slice 算完再取平均**（macro over slices）
- `obj_f1` / `gt_count` / `pr_count`：所有 slice 疊成 `(Z, Y, X)` 後**只呼叫一次** `compute_object_metrics`
- 跨 sample 的 summary：對上述結果取 `np.mean` / `np.std`

### 3.3 `metrics.py` 的已知 quirk（parity 層必須原樣複製）

| Quirk | 說明 | segdx 的處理 |
|---|---|---|
| `compute_mcc` 分母為 0 時回傳 `0.0` 而非 `NaN` | 導致 `analysis.py` 裡 `if not np.isnan(mcc)` 這道過濾**從未生效**，空白 slice 會以 0.0 計入平均，拉低整體 mcc。`hausdorff` 則正確回傳 `NaN` 被排除——兩者處理不一致。 | 數字原樣複製，欄位改名為 `mcc_incl_empty_slices`，並在文件註明 |
| `compute_pr_auc` 對二值化預測恆回傳 `0.0` | `np.unique(y_scores).size <= 2` 直接 return 0。加上 `analysis.py` 的 `if prauc > 0` 才計入，這欄實質是死欄位（黃金檔 32 列全為 0） | 原樣複製，欄位註明 `always_zero_for_binarized_input` |
| `compute_robust_hausdorff` 用 `distance_transform_edt(1 - gt)` 對**整個 GT 區域**算 | 不是對邊界算。落在 GT 內部的預測點距離為 0。這不是標準的 boundary HD95 | 原樣複製，欄位改名為 `hd95_mask_based` |
| 沒有獨立的 dice 欄位 | binary 情況下 `f1` 在數學上就是 dice | 不另外加 dice 欄位，避免兩個名字指同一個數 |

### 3.4 從黃金檔推導出的初步發現

`obj_f1 = 2·tp/(gt_count + pr_count)` 是代數恆等式（因為 `tp + fp = pr_count`、`tp + fn = gt_count`），所以物件級 TP 可以從報告**精確**反推。結果：

| 模型 | count_ratio | pixel f1 | obj_recall | obj_precision |
|---|---|---|---|---|
| unet_baseline | 7.59 | 0.527 | 0.318 | 0.106 |
| unet_clahe | 5.32 | 0.581 | 0.348 | 0.126 |
| unet_dark | 1.04 | 0.628 | 0.252 | 0.274 |
| unet_clahe_dark | 1.87 | 0.612 | 0.260 | 0.172 |
| swin_baseline | 10.45 | 0.517 | 0.291 | 0.071 |
| swin_clahe | 11.08 | 0.436 | 0.259 | 0.047 |
| swin_dark | 1.92 | 0.554 | 0.197 | 0.126 |
| swin_clahe_dark | 5.05 | 0.591 | 0.262 | 0.085 |

**三個觀察，直接決定了工具的重點：**

1. **`obj_recall` 在所有 32 格中都落在 0.12–0.42**，而 `count_ratio` 變動了 30 倍。前處理幾乎只作用在誤報側，對「找到細胞」沒有實質幫助。
2. **pixel f1 ≈ 0.6 但 obj_recall ≈ 0.3。** `unet_dark` 的 `count_ratio` = 1.04（數量幾乎完美）卻只有 25% 的 GT 配對成功——「數量湊巧對上」的典型案例。
3. **存在交互作用。** unet 上 `dark` 讓 obj_f1 從 0.152 → 0.252，但 `clahe_dark` 只有 0.191（CLAHE 疊在 dark 上有害）。swin 上 CLAHE 單獨使用把 obj_f1 從 0.109 壓到 0.077。

**但這些數字有一個重大不確定性**：因為 `min_size = 0`，`pr_count` 包含所有一兩個 voxel 的雜訊斑點。sample 1 的 `pr_count = 4391`（GT 只有 141）很可能大半是雜訊而非真正的過度分割。這會讓 `obj_precision` 被嚴重低估，也讓「dark 大幅改善 precision」有一個比較平淡的替代解釋（dark 只是減少了雜訊斑點）。

**這就是為什麼「工具 1（體積分佈）」必須最先做**——見 §8 實作順序。

---

## 4. 核心設計決策 [已定案]

### 4.1 雙層架構

**parity 層**：唯一職責是完全複現 `analysis.py` 的數字。直接 import `vendor/metrics.py`（見 §2.2），不重寫任何指標。輸出欄位就是 `DETAILED_HEADERS` 那一組。

**診斷層**：所有新分析。不受 parity 層的參數約束。

理由：parity 層可以拿來驗證整條管線。同一份資料跑兩邊，32 列 × 20 欄逐一比對，差異必須為零。之後任何重構都不會偷改官方數字。診斷層數字與 parity 對不上時，永遠知道那是設計差異而非 bug。

### 4.2 體積過濾：標注，不刪除

`segdiag` 和 `metrics.py` 都是「label 之後把不合格元件從陣列裡刪掉」。segdx **不刪除**。

理由（這是本專案最重要的設計決策，不要改掉）：

> 一個過度分割把整排細胞黏成一團的 pred，體積 12000 > max_volume 被刪除 → 它覆蓋的 GT 現在沒有任何重疊對象 → `best_iou = 0` → 被判為「模型完全沒看到」。但模型明明看到了，只是黏成一團。**欠分割問題被報告成漏檢問題，處置方向完全相反。**

作法：

1. label 之後算出每個元件體積，寫進表，加欄位 `size_class ∈ {too_small, in_range, too_large}`
2. **配對用全部元件跑，不刪任何東西**
3. 聚合時才用 `size_class == 'in_range'` 篩選，即可複現 MARS 對齊的數字

### 4.3 雙軌配對

因為過濾與否會改變**配對結果本身**（不只是改變聚合），單純事後篩掉列會讓 GT 側和 pred 側的 TP 對不起來。所以：

1. IoU / 重疊矩陣**只算一次**（全部元件都在裡面）
2. 貪婪配對第一次：**全元件** → `matched_all`
3. 貪婪配對第二次：**只用 `in_range` 元件** → `matched_filtered`

兩軌的差集本身就是診斷輸出：

- `matched_all=True, matched_filtered=False` → 這顆 GT 被偵測到了，只是配對對象被體積門檻刪掉（假漏檢）
- `matched_all=False, matched_filtered=True` → 過濾反而幫上忙（大團塊移除後競爭消失）
- 差集大小 → 體積門檻對結論的影響有多大，可量化

### 4.4 計數分析：重疊圖 + 群集拓撲

**不要用一對一配對來回答計數問題。** 一個 pred 黏住 3 顆 GT，一對一配對會記成 1 TP + 2 FN（「漏了 2 顆」），但模型三顆都畫到了，只是沒分開。病因是欠分割，卻被報告成漏檢。

正確作法：建二部圖，節點是 GT 元件與 pred 元件，邊是「有重疊」。取連通群集，每個群集必為六種拓撲之一：

| 拓撲 | 結構 | 計數貢獻 `Δ` | 病因 |
|---|---|---|---|
| `one_to_one` | 1 GT ─ 1 pred | 0 | 正常 |
| `missed` | 1 GT ─ 無 | −1 | 真的漏檢 |
| `spurious` | 無 ─ 1 pred | +1 | 憑空多畫 |
| `split` | 1 GT ─ k pred | +(k−1) | 過度分割 |
| `merged` | m GT ─ 1 pred | −(m−1) | 黏連 / 欠分割 |
| `tangled` | m GT ─ k pred | +(k−m) | 混合，需個案看 |

**關鍵性質**：每個元件屬於且僅屬於一個群集，而且

```
Σ (n_pred − n_gt) over all clusters  ≡  n_pred − n_gt
```

是**恆等式，不是近似**。計數誤差可以被完整拆解成具名、帶正負號的成分，加總必然等於總差異。沒有殘差項，沒有歸不了類的元件。實作時**必須加一個 assert 驗證這個恆等式**——它是整個計數分析的正確性保證。

### 4.5 分類體系由拓撲導出

GT 側的 `failure_mode` 與 pred 側的 `fp_mode` **都從同一個群集分割導出**，不要各寫一套規則。

理由：逐 GT 局部判斷會自相矛盾——一顆 GT 看起來像 `split`，但它的 pred 同時碰到另一顆 GT，從那顆看又像 `merged`。用同一個 partition 導出，兩側保證一致。

`failure_mode` 取值：`one_to_one` / `missed` / `split` / `merged` / `tangled`，外加 `boundary_error`（拓撲是 `one_to_one` 但 `gt_coverage` 低於門檻）。

### 4.6 邊的定義：全記錄，τ 在分析階段套用

- 邊表記錄**所有 `intersection > 0` 的配對**，一條都不丟
- 每條邊存 `intersection` / `iou` / `gt_coverage` / `pred_purity`
- 拓撲判定時才依門檻 τ 篩邊。τ 是**分析階段參數**，不是計算階段參數
- 報告同時給 τ = 0（全連）/ 0.1 / 0.5 三組拓撲統計，看結論對 τ 敏不敏感
- 改 τ 不需要重讀影像，只是重算一次圖的連通元件

**τ 的邊權用 `gt_coverage`**（`|GT ∩ pred| / |GT|`），不用 IoU。理由：IoU 對大小懸殊的配對不敏感。一顆 50 voxel 的 GT 被蓋住 40 個（80% 覆蓋），若那個 pred 本身有 1000 voxel，IoU 只有 0.038 會被判為「沒碰到」，但它明明蓋住了。

**風險警告**：連通群集會串連。A 的 pred 碰到 B、B 的 pred 碰到 C，整串變成一個巨大 `tangled` 群集。密集細胞資料很容易發生。**群集大小分佈必須當成輸出**——若 τ=0 時出現吃掉半數元件的巨型群集，代表必須調高 τ，這件事要看得見而不是靜默發生。

### 4.7 3D 連通元件

- `connectivity` **不接受 `None`**，強制顯式指定 6 / 18 / 26。理由：skimage 的 `None` 在 2D 是 8-connected、3D 是 26-connected，同一個值在不同維度意義不同，是 bug 溫床
- 載入時 `assert vol.ndim == 3`
- **z 軸各向異性**：顯微鏡 z-step 通常遠大於 xy pixel size，26-connectivity 在物理上不對稱（xy 相鄰可能是 0.3 µm，z 相鄰是 2 µm）。config 記錄 `voxel_size = [z, y, x]`，體積同時輸出 voxel 數與 µm³
- **必做 connectivity sweep**：同一份資料用 6 / 18 / 26 各跑一次，只比 `gt_count` 與體積分佈。三者差異小 → 細胞分離良好；差異大 → 資料本身黏連嚴重，這個數字本身就是診斷資訊
- **connectivity 與體積門檻是耦合的**：改 connectivity 會改變元件大小 → 改變哪些元件落在門檻內。`(connectivity, min_volume, max_volume)` 三元組必須寫進每份輸出的 metadata

### 4.8 析因設計的統計呈現

- 主表以 **sample 為單位配對**，不是跨 sample 聚合平均。GT 在八個條件下完全相同，是完美的重複量測設計
- 輸出 per-sample 的 `Δ = treatment − baseline`，看差值分佈是否穩定同向
- **不要跑 ANOVA、不要報 p 值**。4 個 sample、3 個因子加交互作用，檢定力低到數字沒有意義；加上十幾個指標，多重比較會讓偽陽性遍地
- 正確呈現：per-sample 配對差值的分佈圖（4 個點畫出來看是否同向）+ 效應量（差值平均與範圍）。「4 個 sample 全部同向」這個敘述本身就有說服力
- 額外角度：`Flatten_561` 的逐 slice 影像品質（SNR、laplacian variance）是 **sample 層級共變量**，八個模型共用同一組值。把 baseline 影像品質當 x 軸、該 sample 的前處理配對差值當 y 軸——若前處理的幫助集中在原本最糟的 sample，是機制上自洽的證據

---

## 5. 已知陷阱（必須修掉，不要沿用）

### 5.1 z-slice 排序用 lexicographic sort

`analysis.py::list_files` 和 `segdiag::list_tif_files` 都用 `sorted()`。檔名若沒有 zero-padding（`z1.tif`, `z10.tif`, `z2.tif`），z 順序會亂掉，**3D 連通元件全錯，而且不會有任何錯誤訊息**。

→ segdx 用 **natural sort**，並額外驗證解析出的 z index 連續遞增。

### 5.2 缺片被靜默塞進 3D stack

`segdiag::collect()` 的 `common_files` 會把沒有對應預測的 slice 丟掉，剩下的直接 `np.stack`。這讓 z=5 與 z=9 變成物理相鄰層，**製造出實際不存在的連通**。目前只 log 一行 warning 就繼續算。

→ segdx **預設 fail loud**（缺片直接報錯）。若真要容忍，必須以空層填補保持 z 幾何，並在輸出記錄 `n_missing_slices` / `z_gaps`。資料完整性檢查結果要落地成一張表 `data_integrity.csv`，不只是 log。

### 5.3 img_dir 的 fallback 不確定

`analysis.py` 找不到 `Flatten_561` 時，會退而取「parent 底下任何不含 `_mask` 的資料夾」。在本專案的目錄結構裡 `Flatten_561_dark` **符合這個條件**，選誰取決於 `iterdir()` 順序——不確定。

實測誤判後果：`extract_model_name('Flatten_561_dark', 'Flatten_561_v12_unet_dark_mask.scroll-tif')` → regex 不匹配走 fallback → 模型名變成 `Flatten_561_v12_unet_dark`，與 config 宣告的八個都對不上。

→ segdx 直接用 config 宣告的 `raw_name`，**不提供 fallback**，找不到就報錯。

### 5.4 模型篩選用子字串比對會混淆對照組

實測 `segdiag::_matches_filter` 在本專案的八個模型名上：

```
v12_unet_clahe   -> 2: [v12_unet_clahe, v12_unet_clahe_dark]   ← 致命
unet             -> 8: 全部（"swin_unetr" 字面上含 "unet"）
v12_unet         -> 4: 四個 unet 全中
clahe            -> 4  /  dark -> 4  /  baseline -> 2
```

第一個會**把要比較的另一個條件混進同一組**，而輸出看起來完全正常，沒有任何警告。

→ segdx **不做名稱推斷**。八個模型在 config 明寫，載入時驗證組合齊全、無重複、與掃到的資料夾一一對應，缺任何一個直接 fail。`extract_model_name` 只用來對應資料夾，不用來決定因子。

### 5.5 joint histogram 在不過濾時會 OOM

`metrics.py::compute_object_metrics` 建的是密集矩陣：

```python
joint = np.bincount(pair_idx, minlength=(num_gt + 1) * (num_pr + 1))
```

大小是 `(num_gt+1) × (num_pr+1) × 8` bytes。在有 `min_size` 過濾時元件數是幾百，`500 × 500` 只有 2 MB，完全沒問題（**這就是為什麼現行評估跑得很順，那不是 bug**）。

但 segdx 採「不刪除、只標注」，雜訊碎片會全部進來。若元件數上升到數萬，`50000 × 50000` 就是幾十 GB，直接 OOM。

→ 診斷層改用 `np.unique(pair_idx, return_counts=True)` 取代 `np.bincount`，只實體化**實際存在的重疊配對**，組成 sparse matrix。重疊配對數受限於實際接觸的元件對，與元件數的乘積無關。仍是單次 O(volume) 掃描，行為完全等價。

**parity 層不受影響**——它原樣呼叫 `compute_object_metrics`，`min_size=0` 但實際元件數在安全範圍（黃金檔已證實跑得完）。

### 5.6 快取被寫進結果目錄

`segdiag` 把 `{tag}__collect_cache.instances.parquet` 直接寫進 `--output-dir`，跟報告混在一起。而且快取失效要靠使用者記得下 `--refresh-cache`——改了 connectivity 卻忘記加 flag，就會拿到舊參數算出的數字而毫無提示。

→ segdx：快取放專案根的 `.cache/segdx/`（加進 `.gitignore`）或 `--cache-dir` 指定，**絕不出現在 results/ 裡**。快取 key = `hash(輸入檔案清單 + mtime + 參數三元組)`，參數一改自動失效，不需要手動 flag。

---

## 6. Config schema

`segdx.toml`：

```toml
[dataset]
base_dir   = "/path/to/testing-data_v12"
raw_name   = "Flatten_561"        # 釘死，不做 fallback 探測
mask_name  = "Flatten_561_mask"
voxel_size = [2.0, 0.3, 0.3]      # [z, y, x]，單位 µm；用於 volume_um3

[topology]
connectivity = 26                  # 僅接受 6 / 18 / 26（cc3d 慣例）
tau          = [0.0, 0.1, 0.5]     # 邊權門檻掃描，用 gt_coverage
edge_metric  = "gt_coverage"

[size_class]
# 僅用於標注，不刪除任何元件。開區間，與 segdiag 的 MARS 對齊慣例一致
min_volume = 40
max_volume = 10000

[parity]
# 這一組固定，複現 evaluation_report.xlsx。不要從其他區段繼承
min_iou      = 0.5
min_size     = 0
connectivity = null                # 傳給 skimage 的原樣 None
hd_percentile = 95.0

[[models]]
name  = "v12_unet_baseline"
arch  = "unet"
clahe = false
dark  = false
# input_dir 由 dark 推導，不要手打：dark=false -> raw_name, dark=true -> raw_name + "_dark"

[[models]]
name  = "v12_unet_clahe"
arch  = "unet"
clahe = true
dark  = false

[[models]]
name  = "v12_unet_dark"
arch  = "unet"
clahe = false
dark  = true

[[models]]
name  = "v12_unet_clahe_dark"
arch  = "unet"
clahe = true
dark  = true

[[models]]
name  = "v12_swin_unetr_baseline"
arch  = "swin_unetr"
clahe = false
dark  = false

[[models]]
name  = "v12_swin_unetr_clahe"
arch  = "swin_unetr"
clahe = true
dark  = false

[[models]]
name  = "v12_swin_unetr_dark"
arch  = "swin_unetr"
clahe = false
dark  = true

[[models]]
name  = "v12_swin_unetr_clahe_dark"
arch  = "swin_unetr"
clahe = true
dark  = true

[output]
results_dir = "results/"
cache_dir   = ".cache/segdx/"
```

**載入時的驗證（全部 fail-fast）：**

1. `connectivity ∈ {6, 18, 26}`
2. 八個 model 條目存在，`(arch, clahe, dark)` 組合齊全且無重複
3. 每個 model 都能對應到實際存在的預測資料夾
4. 每個 model 推導出的 `input_dir` 資料夾實際存在
5. `min_volume < max_volume`

---

## 7. 模組結構與資料 schema

```
segdx/
  segdx.toml
  src/segdx/
    config.py          # dataclass + toml loader + 上述五項驗證
    io.py              # natural sort、z 連續性檢查、raw_name 釘死、TIFF 讀取
    labeling.py        # 3D label + size_class 標注（不刪除）
    overlap.py         # sparse 重疊矩陣（np.unique 版）、邊表建構
    topology.py        # 群集分割、拓撲分類、Δ 恆等式驗證
    matching.py        # 貪婪一對一配對（移植自 segdiag），雙軌
    parity.py          # analysis.py 復刻層，import vendor/metrics.py
    factorial.py       # per-sample 配對差值、主效應、交互作用
    plots.py
    report.py
    cli.py
  tests/
    test_parity_golden.py     # 對 evaluation_report.xlsx 逐欄位比對
    test_topology_identity.py # Δ 恆等式的合成資料測試
    test_z_ordering.py        # natural sort + 缺片 fail loud
```

### 7.1 `instances.parquet` — 元件明細

一列 = 一個 3D 連通元件（GT 或 pred）。

```
sample            str      # "1".."4"，注意用字串，資料夾名是數字容易被讀成 int
model             str      # GT 列此欄為 null
role              str      # "gt" | "pred"
instance_id       int
volume_voxel      int
volume_um3        float
size_class        str      # too_small | in_range | too_large
centroid_z/y/x    float
bbox_min_z/y/x    int
bbox_max_z/y/x    int
touches_border    bool
n_overlap_partners int     # 有重疊的對側元件數（τ=0 時）
best_iou          float
best_partner_id   int
matched_all       bool     # 貪婪一對一 @ IoU 0.5，全元件
matched_filtered  bool     # 貪婪一對一 @ IoU 0.5，僅 in_range
cluster_id        int      # 所屬群集（依 config 的預設 τ）
failure_mode      str      # 由群集拓撲導出
```

### 7.2 `overlap_edges.parquet` — 所有重疊配對

一列 = 一組 `intersection > 0` 的 (GT, pred) 配對。

```
sample, model, gt_id, pred_id,
intersection      int
union             int
iou               float
gt_coverage       float    # intersection / |GT|
pred_purity       float    # intersection / |pred|
```

**[待實測]** 若這張表過大，加一個「`intersection == 1` voxel 的邊不記錄」的下限。先做成參數，實測資料量級再定預設值——不要預先設限。

### 7.3 `clusters.parquet` — 群集拓撲

```
sample, model, tau, cluster_id,
n_gt              int
n_pred            int
topology          str      # one_to_one | missed | spurious | split | merged | tangled
count_delta       int      # n_pred - n_gt
gt_ids            list[int]
pred_ids          list[int]
total_gt_volume   int
total_pred_volume int
```

### 7.4 `count_reconciliation.csv` — 主表

一列 = 一個 (sample, model, tau)。

```
sample, model, tau,
n_gt, n_pred,
naive_count_ratio            # n_pred / n_gt
structural_count_accuracy    # one_to_one 群集裡的 GT 數 / n_gt
delta_one_to_one             # 恆為 0，留著當 sanity check
delta_missed, delta_spurious, delta_split, delta_merged, delta_tangled
delta_total                  # 上述加總，必須 == n_pred - n_gt
n_cluster_one_to_one, n_cluster_missed, ...   # 各拓撲的群集數
largest_cluster_size         # 巨型群集偵測用
```

`naive_count_ratio` 與 `structural_count_accuracy` **必須並列呈現**。兩者的落差就是「數量湊巧對上」的量化值：帳面 1.00 但結構只有 0.35，代表計數是靠正負誤差互相抵銷湊出來的。

### 7.5 `gt_volume_distribution.csv` — 工具 1 輸出

```
sample, role, model,
volume_bin,               # 共用的分箱定義，三個工具一致
n_instances,
n_instances_cumulative,
pct_of_total_volume,
n_below_min_volume,       # < 40 voxel 的數量
n_above_max_volume
```

### 7.6 `parity_metrics.csv` — parity 層

欄位完全等同 `analysis.py::DETAILED_HEADERS`，但三個欄位改名（見 §3.3）：

```
parent_folder, image_folder, model_name, files_evaluated, pixels_total,
tp, fp, fn, tn, accuracy, precision, recall, f1,
mcc_incl_empty_slices, hd95_mask_based, cldice, obj_f1, pr_auc, gt_count, pr_count
```

### 7.7 `factor_effects.csv`

一列 = 一個 (sample, metric, factor, holding)。

```
sample, metric, factor,       # factor: clahe | dark | arch
holding,                      # 其他因子的固定值，例如 "arch=unet,dark=false"
value_baseline, value_treatment, delta
```

---

## 8. 輸出目錄結構

```
results/
  2026-07-29_143022__v12/
    run.json                    # 參數快照：config 全文 + 工具版本 + 輸入檔案清單 hash + 時間
    data_integrity.csv          # z 排序、缺片、shape 不符的檢查結果
    tables/
      instances.parquet
      overlap_edges.parquet
      clusters.parquet
      count_reconciliation.csv
      gt_volume_distribution.csv
      parity_metrics.csv
      factor_effects.csv
    figures/
      01_gt_volume_hist.png           # log x 軸，疊上 min/max_volume 兩條垂直線
      02_pred_volume_hist.png
      03_volume_ecdf.png
      04_connectivity_sweep.png
      05_count_reconciliation.png     # 堆疊長條，各拓撲的 Δ 貢獻
      06_structural_vs_naive.png
      07_factor_effects_paired.png    # per-sample 配對差值，4 個點
      08_cluster_size_distribution.png
      09_tau_sensitivity.png
    report.html
.cache/segdx/                   # 不在 results/ 底下
  <hash>.instances.parquet
```

**規則：**

1. 快取絕不進 `results/`
2. 檔名不用 `{tag}__` 前綴平鋪。source tag 上升成 run_id 資料夾名
3. figures 用編號前綴，閱讀順序固定
4. 每張圖對應 `tables/` 裡的一張表，圖從哪張表畫的一目了然
5. 每個 run 一份 `run.json`，任何一張圖都能追回是用哪組參數算的

---

## 9. 實作順序與驗收條件

### 階段 1：config + IO

- [ ] `config.py`：toml 載入、dataclass、§6 的五項驗證全部 fail-fast
- [ ] `io.py`：natural sort、z index 連續性驗證、缺片 fail loud、`raw_name` 釘死不 fallback
- [ ] `data_integrity.csv` 產出
- **驗收**：對 4 個 sample × 8 個模型跑一次探索，`data_integrity.csv` 顯示 32 組全部 25 張 slice、z 連續、shape 一致

### 階段 2：工具 1（體積分佈）—— **做完先停下來看結果**

- [ ] `labeling.py`：3D label + `size_class` 標注
- [ ] GT 側與 pred 側的體積分佈、ECDF、分箱表
- [ ] connectivity sweep（6 / 18 / 26）
- [ ] 空 slice 統計（GT 與 pred 都沒東西的 slice 數，供 §3.3 的 mcc quirk 解讀用）
- **驗收**：`figures/01`、`02` 產出，圖上有 40 / 10000 兩條垂直線

**這一步做完必須暫停回報，不要直接往下寫。** 需要先看到：

- sample 1 的 `pr_count = 4391` 裡有多少 > 40 voxel。若剩兩三百，§3.4 那個 31 倍的 count_ratio 就是假象，真正的問題規模小得多
- `gt_count = 141` 有多少 > 40。若 GT 幾乎全部通過，`obj_recall ≈ 0.3` 就是可信的真實數字
- 兩條分佈的重疊程度，決定體積門檻值不值得設

這三個答案會改變階段 4 的重點。

### 階段 3：parity 層

- [ ] `parity.py`：import `vendor/metrics.py`，複現 `analysis.py::evaluate_triplet`
- [ ] `test_parity_golden.py`：對 `evaluation_report.xlsx` 的 Detailed Evaluation 分頁，32 列 × 20 欄逐一比對
- **驗收**：浮點容差 `1e-9`，整數欄位完全相等。任一格不符即失敗

### 階段 4：診斷層

- [ ] `overlap.py`：sparse 重疊矩陣、邊表
- [ ] `topology.py`：群集分割、拓撲分類
- [ ] `test_topology_identity.py`：合成資料驗證 `Σ Δ ≡ n_pred − n_gt`
- [ ] `matching.py`：雙軌貪婪配對
- [ ] `count_reconciliation.csv` + 相關圖表
- **驗收**：恆等式 assert 在全部 32 組真實資料上通過；巨型群集偵測有輸出

### 階段 5：析因分析與報告

- [ ] `factorial.py`：per-sample 配對差值、主效應、交互作用
- [ ] `report.py`：HTML 報告
- **驗收**：`factor_effects.csv` 產出，圖 07 顯示 4 個 sample 的配對差值。**報告中不出現任何 p 值**

---

## 10. 測試要求

| 測試 | 內容 |
|---|---|
| `test_parity_golden` | 對 `evaluation_report.xlsx` 32×20 逐欄位比對 |
| `test_topology_identity` | 合成 volume（含刻意造出的 split / merged / tangled），驗證 `Σ Δ` 恆等式 |
| `test_z_ordering` | 檔名 `z1/z2/z10` 的資料夾必須被 natural sort 正確排序；缺片必須 raise |
| `test_3d_not_2d` | 造一個跨 4 層 z 的假細胞（`gt[1:5, 5:10, 5:10] = 1`），驗證 3D 標記算出 1 個 instance 而非 4 個。**這是 regression test，防止退回逐切片標記** |
| `test_size_class_no_deletion` | 驗證 `too_small` / `too_large` 元件仍然出現在 `instances.parquet` 且參與配對 |
| `test_config_validation` | 缺一個 model 條目、重複組合、connectivity=7 等情況必須 fail |

---

## 11. 給實作者的提醒

- **不要「順手優化」§4 的設計決策。** 特別是「標注不刪除」和「拓撲導出分類」——它們看起來比直接刪除/直接判斷麻煩，但那個麻煩是刻意的，理由寫在各節裡。
- **不要在 parity 層做任何改進。** 那一層的正確性定義就是「跟 `analysis.py` 一模一樣」，包括它的 quirk。改進屬於診斷層。
- **階段 2 做完要停。** 不要一路寫到底再回報。
- 本專案的核心問題是**計數**，不是 instance 分割品質。`best_iou` 是診斷欄位，不是報告頭條。
