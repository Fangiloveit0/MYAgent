# 主流構築變體（variant）牌表

同一 archetype 在實戰中有大量變體：核心卡固定、彈性位互換、
tech 卡增減。`meta_decks/*.txt` 每套只有一份代表構築；
belief 推斷若把代表構築當確定牌表，曝光一張表外卡就會過度
排除該 archetype（Step 38 修正）。

## 目前狀態（誠實標示）

**尚無真實 variant 牌表蒐集。** 在補齊前，belief 以啟發式
彈性位模型推估變體不確定性（代表表 3 張卡 inclusion 0.94、
2 張 0.80、1 張 0.58；表外同職業卡視為可能的 tech 卡輕罰），
記牌器與狀態列標示「變體推估·彈性約X張」。這是推估模型，
不是實測變體頻率。

## 加入真實變體

把同 archetype 的其他完整構築（40 張、日文卡名，格式同
`meta_decks/*.txt`）放入對應 slug 目錄，一檔一份：

```
meta_decks/variants/<slug>/<任意檔名>.txt
```

13 套 slug 對照：

| Archetype | slug |
|---|---|
| Combo Forestcraft | `combo_forestcraft` |
| Tempo Forestcraft | `tempo_forestcraft` |
| Clue Swordcraft | `clue_swordcraft` |
| Pirate Swordcraft | `pirate_swordcraft` |
| Sephie Runecraft | `sephie_runecraft` |
| Earth Rite Runecraft | `earth_rite_runecraft` |
| Spellboost Runecraft | `spellboost_runecraft` |
| Ramp Dragoncraft | `ramp_dragoncraft` |
| Face Dragoncraft | `face_dragoncraft` |
| Midrange Abysscraft | `midrange_abysscraft` |
| Rabbit Havencraft | `rabbit_havencraft` |
| Fusion Portalcraft | `fusion_portalcraft` |
| Artifact Portalcraft | `artifact_portalcraft` |

檔頭註解格式（`#` 開頭）：

```
# variant_name: 高速版
# weight: 1.0
# 來源: https://example.com/deck
# 2026-12-12 蒐集

牌組名稱: Combo Forestcraft 高速版

卡名A x3
卡名B x2
...
```

- `variant_name` 缺漏以檔名計；`weight` 為相對權重（缺漏 1，
  反映該變體在環境中的相對常見程度，不確定就留 1）。
- 亦支援單檔寫法 `variants/<slug>__<variant名>.txt`。
- 底線開頭的檔案（如 `_example.txt`）會被忽略，可作範本。

加入後執行 `python main.py --mode build-meta`：build-meta 會
合併 variant 牌表、對應 card_id、計算 empirical inclusion
頻率（代表表 + 各 variant 加權，啟發式先驗平滑）寫入
`data/meta_archetypes.json`；belief 似然、ISMCTS 隱藏池抽樣
與訓練輪替都會使用變體分布。`python main.py --mode
check-meta` 會一併檢查 variant 牌表張數與蒐集日期。

## 策展彈性位（無完整變體牌表時）

也可在 `meta_archetypes_draft.json` 的 arch 內明示：

```json
"flex_cards": [
  {"name_ja": "替代卡日文名", "p_include": 0.35, "count": 2}
],
"inclusion": {"<card_id>": 0.6}
```

`flex_cards` 為代表表外可能被帶的替代/tech 卡與其 inclusion
機率；`inclusion` 覆寫表內卡 inclusion。數值須有依據，
不確定時寧可不寫、交給啟發式推估並標示。
