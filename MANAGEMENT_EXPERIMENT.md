# 人力與庫存決策自由度實驗

可從主專案資料夾執行。新版共用原有 `CafeEnv` 的三班、顧客隊列、評價影響後續客流、貓區與市場突變。班次操作由相同 `operate` 規則執行接待、結帳、清潔、照護和買貓糧。新入口與模型檔使用獨立路徑，原本的 `--pricing`、`--manual`、`--showcase` 等入口仍可使用。

## 訓練與重現

在專案資料夾中，以已安裝 `requirements.txt` 的 Python 執行：

```powershell
python check_management.py
python train_management.py --versions V1 V2 V3 --seeds 42 43 44 --episodes 1200 --eval-every 100 --out results/management
python evaluate_management.py --input results/management --market-seeds 60 --holdout-seeds 60
python plot_management.py --input results/management
python main.py --management V3 --management-root results/management --training-seed 42 --scenario lunch-rush --seed 2026 --device cpu
```

快速檢查可將訓練改成 `--episodes 30 --eval-every 10 --validation-markets 3 --out results/management_smoke`，評估改為 `--input results/management_smoke --market-seeds 8 --holdout-seeds 8`。用獨立 `--out` 保存其他實驗。`--management V1`、`--management V2`、`--management V3`、`--management fixed`、`--management rule` 可切換展示。指定 `--scenario dual-rush` 可播放未見的午班與晚班混合尖峰情境。省略 `--management-root` 會優先使用正式訓練資料夾，否則用短訓練資料夾。

## PPO 與 DQN 的同預算比較

下列指令用相同的 V3 環境、90 種離散組合、狀態、獎勵、訓練市場序列及驗證市場，訓練 DQN V3 和 PPO V3。輸出存入獨立目錄。

```powershell
python train_management.py --versions V3 --ppo --seeds 42 43 44 --episodes 1200 --eval-every 100 --out results/ppo_comparison
python evaluate_management.py --input results/ppo_comparison --market-seeds 60 --holdout-seeds 60
python plot_management.py --input results/ppo_comparison
python main.py --management PPO-V3 --management-root results/ppo_comparison --training-seed 42 --scenario lunch-rush --seed 2026 --device cpu
```

加入 V1 和 V2 可使用 `--versions V1 V2 V3`。隨附的快速驗證位於 `results/ppo_smoke`，每個種子 30 局，900 次每日決策，驗證每 10 局、每情境 3 個市場。評估使用每個熟悉情境 8 個市場及 8 個留出市場。若要展示該模型，把上述展示指令的 `results/ppo_comparison` 換成 `results/ppo_smoke`。

PPO 的 actor 為 90 類機率分布，critic 估計狀態價值。收集最多四個完整 episode 後，以 GAE 計算優勢並執行四輪裁切目標更新。驗證點和預算末尾會先更新剩餘軌跡。驗證及測試時凍結模型，取最高機率動作。DQN 與 PPO 的訓練獎勵含各自的探索方式，正式比較策略表現時請同時參考驗證及測試成績。

### 店長體驗與配對案例

展示案例使用事先指定的午餐尖峰市場 `202612101`。AI 助手逐日擔任店長，每天只接收 V3 可見狀態和已發生的營運結果，再輸入下一天的四項決策。原始逐日紀錄是 `results/manager_trial/assistant.jsonl`，可由程式逐筆重播驗證。DQN V3 和 PPO V3 各使用三個既有訓練種子，在相同市場以凍結模型推論。案例標示為 **Assistant manager**，沒有真人參與。單一市場只用於展示決策過程，整體泛化表現請使用多市場評估。

```powershell
python compare_managers.py results/manager_trial/assistant.jsonl --models results/ppo_smoke
python manager_trial.py results/manager_trial/practice_demo.jsonl --start --kind practice --seed 2026 --scenario normal --play
python manager_trial.py results/manager_trial/formal_demo.jsonl --start --kind formal --seed 123456 --scenario lunch-rush --play
```

四個輸入依序是價格 `4–8`、休息 `0–1`、額外人力等級 `0–2`、補貨等級 `0–2`。每晚顯示已發生的營運結果，並寫入可續玩的 JSONL。續玩時以同一檔案執行 `--play`，省略 `--start`。正式參與者應使用事前排定且未出現在訓練與練習中的市場。既有多市場 CSV 中的固定價與人工規則仍可當附錄比較。

### 既有規則策略

主要對照使用已實作的固定價和規則策略。固定組只在驗證集選價。規則組由明文且可重跑的人工作業規則決策，與兩個模型使用相同市場種子、經濟條件和班次操作規則。報告可稱它為「人工設計的規則策略」。

若另做真人實驗，請先鎖定情境、種子、每人局數、練習規則和計分方式，再請數名未見過測試市場的同學各玩多局。每局保存每日決策、種子、原始結果及完成狀態，按預先定下的規則納入結果。DQN 與 PPO 跑同一批案例。真人需要和模型一樣能選擇價格、貓區、人力與補貨，並看到相同的預報和經營資訊；現有手動模式的決策權限不同，不能直接拿它的分數當 V3 的同條件真人對照。

## 狀態、動作與環境

`management.py` 提供日級 Gymnasium 介面。三版有相同 26 維觀測，涵蓋預報、已完成天數、現金、欠款、庫存、在途庫存、當前與近期星等、清潔度、昨日前次定價與貓區狀態、昨日來客、營收、淨利、等待、流失與服務率，以及人力與貓咪幸福度、疲勞和飢餓。原有可見情境特徵保留，未見混合尖峰不額外提供身分特徵。比率除以自然上限，現金和營收採飽和縮放，昨日淨利用帶正負號的飽和縮放。昨日等待量是點餐與結帳等候累計除以來客及固定班次尺度。隱藏需求、突變時間、價敏等環境資訊只會在事件記錄和事後圖表出現。

| 版本 | DQN 可選的每日決策 | 動作數 |
|---|---|---:|
| V1 | 價格、貓區 | 10 |
| V2 | 價格、貓區、人力 | 30 |
| V3 | 價格、貓區、人力、進貨 | 90 |

每天開店前解碼一次。價格為 $4 至 $8，貓區開放或休息。低、中、高對應 0、1、2 名額外員工，店長始終在場。薪資 $4／人／天，資金不足時只排得起可支付的人數。補貨目標為 0、8、18 件，每件 $2，會受扣除欠款、當天基本開銷與薪資承諾後的可用現金，以及容量限制。進貨下單當天扣款，次日營業前收貨。展示同時顯示規劃與實際出勤，以及當天收到和明天預計到貨數。V3 所選的補貨量不由班次規則覆蓋，其他模型剩餘權限也只由相同的每日規則決定。付款日與收貨日不重複扣款，期末庫存與在途存貨沒有殘值。

貓咪的接觸前檢查包含本次互動的福利代價。會使幸福度低於門檻或疲勞超過門檻的貓不參與互動。早上若沒有符合條件的貓，強制安排當天休息。補貨、人力、福利門檻、初始化、固定費用、持有成本、留出情境和日級獎勵都在 `management_config.json`。原始顧客耐心與服務流程在所有版本共用 `environment.py`。

每日淨利 = 銷售收入 − 薪資 − 進貨 − 持有費 − 其他成本。

每日持有費為收盤庫存量乘 $0.10 後向上取整，現金不夠支付時列入欠款。日獎勵沿用淨利加 4 倍幸福度與 75% 的差；期末評價每少於 3 星 1 分扣 25、平均幸福度每低於 75% 1 個百分點扣 0.8。日級 DQN 使用原本的經驗回放、目標網路、epsilon-greedy、64/64 隱藏層與折扣 0.98。

## 公平實驗

固定組只在驗證集挑價格，其他決策交由共享規則。規則組會看預報調價，再用同一套人力、休息和庫存規則。模型以相同每日步數訓練，三班是一步的環境轉移。訓練時間扣除驗證和存檔；驗證門檻預設同時要求平均淨利非負、星等至少 3、幸福度至少 75%。零步若已達標會記 0，至上限未達的留空，圖以叉號顯示。不從測試集挑模型。不同訓練、驗證、測試與泛化集使用不重疊的 seed 區段，且同一種子會跨策略配對。最終模型只做貪婪推論。

CSV 包括逐局 `evaluation.csv`、逐日 `daily.csv`、訓練／驗證紀錄、每組訓練 seed 的平均 `seed_means.csv`、測試結果平均與標準差 `summary.csv`、及採用的種子。短訓練的 10 張圖位於 `results/management_smoke/plots/`，分別比較學習曲線、淨利、星等、幸福度、人力與客流、補貨與庫存、定價與需求、市場突變前後、訓練效率、成本與收入。圖中的測試標準差是描述統計，跨訓練種子的標準差單獨記錄。市場突變圖比較前後各七天，揭露實際日期只用於事後分析。



## 隨附的短訓練結果

每版以三個種子訓練，每種子 30 局、900 個每日決策步與 322 次梯度更新。測試使用 24 個熟悉情境市場及 8 個未見混合尖峰市場，同一市場跨策略配對。

| 策略 | 熟悉市場平均淨利 | 未見市場平均淨利 | 熟悉市場平均星等 | 熟悉市場平均幸福度 |
|---|---:|---:|---:|---:|
| 固定價 | -$1.83 | $354.13 | 2.97 | 79.4% |
| 規則 | $46.33 | $407.88 | 3.07 | 79.4% |
| V1 | -$0.65 | $312.33 | 2.96 | 84.6% |
| V2 | $47.71 | $378.79 | 3.23 | 85.9% |
| V3 | -$227.50 | -$82.79 | 1.72 | 84.6% |

V3 在這個早期預算下的淨利較低，熟悉市場的淨利在三個訓練種子間的標準差為 $88.76，V2 為 $33.10。這些結果只描述短跑，不能推到正式訓練的長期排名。未見情境有較高基礎客流，請在同一欄比較不同策略。
