# scripts 索引

独立試験用の [H-chain 最小実行系](rpe_minimal_runner.md) に、入力形式と同一予約での引き継ぎ案を記す。

H-chain PR-DF の保存済み判断を再生するには、リポジトリのルートで
`PYTHONPATH=src python scripts/replay_rpe_hchain_decisions.py snapshot.json.gz output.json` を実行する。
入力には物理候補の保存済みショット・MSE 状態、登録時と更新後のラウンド別 X/Y 単価、
論理 κ 系列・各 wave・旧報告の順位と frontier を含める。価格単位は RZ で、未確定の単価は null。

同じ入口に `--price-inputs`、`--ledger-dir`、`--phase2-shadow` を渡すと、保存済みの価格証拠から
(手法, M) ごとの費用区間・候補一覧・次の一手を再生する。台帳ディレクトリは本番から独立した手元のものを使う。
決定フェーズの MSE worker は `run_rpe_phase2_mse.py`。固定された元の要求・INCONCLUSIVE の結果・精度段を含む
パケットを受け、固定 decoder と独立版の評価器で MSE 区間と打ち切り状態を出す。
独立SHADOWで評価器を比較・診断する場合は `run_rpe_phase2_resolution.py`（rank / compare / exact / terminal）。
terminal は固定デコーダの最終分枝を全列挙し、厳密MSE下限からFAILを判定する。
固定された保存要求・OUTCOMEから読み、別ディレクトリへ配分単位の結果と厳密V2のround checkpointを保存する。
rankは固定4096標本の順序付け専用であり、除外・合格の根拠にはしない。通常controllerのV1入口は変更しない。
旧報告の再現を通過すると、新しい出力ファイルに両方の判断と差分を保存する。
比較は受理済み試行と各時点までに追加済みの κ 点を対象とする。[再生モジュール](../src/trottertracks/rpe_hchain_decision_replay.py)

### 保存配分の絞り込みとH4の厳密閉包

実行許可のある範囲で、固定入力の写しを使う。各入口は独立しており、候補一覧からの自動投入、本番台帳の更新、価格の昇格は行わない。以下はリポジトリルートで `PYTHONPATH=src` を設定した場合の引数。

1. `python scripts/run_rpe_phase2_screen.py RUN JOBS OWNER OUT [--terminal DIR] [--closure FILE] [--prices FILE]`。採用済みの同一スナップショットから、比較対象の合格と保留を両方含める。JOBS は1行1件の JSON で `method, job, request_id` を指定する。RUN は既存の独立評価器と同じ `jobs/<method>/<job>/{RESOLVED_REQUEST,OUTCOME}.json` の配置。参照を解決し、固定リスク版の view を用意する。OWNER は固定 PLAN の owner。M=0〜12、正の対称ショットを扱う。OUT は RUN 外の新規ディレクトリ。
2. `decisions.jsonl` に配分ごとの根拠、`counts.json` に手法・M別件数、`confirmation.json` に合格構成の未確認ラウンドと不足する直接価格を出す。閉包の同一物理IDは先の構成にまとめる。保留は構成内で最少総ショットの1点を先にし、他は DEFERRED とする。後続の不合格は推定しない。先頭が未決着なら後続も待機のまま残る。
3. 終端下限を計算する場合だけ、選択した `terminal-tasks.json` の項目を配列で `run_rpe_phase2_resolution.py terminal RUN TASKS DIR --workers N` に渡す。再集計で `--terminal DIR` を付ける。下限が閾値を超えた場合だけ FAIL に更新する。残る UNRESOLVED、計算対象外の TERMINAL_UNSUPPORTED は次の検討対象。
4. H4の閉包を計算する場合だけ、`python scripts/run_rpe_phase2_raw_closure.py PLAN CASE REQUEST ASSETS PROVIDER M_ROUND ...` に固定PLAN、対象のcase単体、解決済み要求、固定アセット、固定providerディレクトリ、対象ラウンド番号を渡す。対象は scoped PR-DF と固定PFの raw 信号。標準出力の JSONL を物理IDごとに1件ずつまとめて `--closure FILE` で読む。raw との一致と独立伝播したベクトルの閉包を別々に確認する。
5. `--prices FILE` は同じ owner の確認済み価格を1行1軸とした JSONL。共通項目は `owner, physical_id, axis, source, stage, point`。P4 は `basis.paths, lo, hi` も必要。値は整数・分数文字列または分子分母で渡す。今回の比較では両軸各8経路以上のP4だけを費用上限に使い、合格と全ラウンドの厳密閉包を要求する。下限は確認済みP4の寄与だけを積み上げる。未測定部分を含む総費用とは区別する。点価格と元の登録費用は確認順に限る。検証用の測定CSVはP4として直接読み込まない。

人工データによる確認は `tests/test_rpe_phase2_screen.py` と `tests/test_rpe_hchain_q3_route.py` の H4 scoped PR・PF 試験にある。

### 第1フェーズの自動絞り込み

独立PBSで [通常の探索](run_rpe_hchain_round.py) が part 内のQ3選択と準備を終え、既存要求を再確認した時点で動く。終端下限と費用比較の準備は、個別の設定で先行できる。既定は無効。科学計算の許可範囲内で、対応する共通controllerとworkerを固定したプロファイルの `pbs.offline_phase1_screening` に以下の4項目と任意の並行設定を指定する。SHADOW、決定フェーズ、価格改訂との併用は不可。

| 項目 | 指定内容 |
| --- | --- |
| `plan_sha256` | この探索の固定PLANのSHA256 |
| `risk_view` | 計算ノード上の固定評価器 `cbc471c913072de45c25a0ed22d51dff8a9b7034` の絶対パス |
| `actions` | 許可された項目のリスト。全項目なら `["TERMINAL", "STRICT_CLOSURE", "PRICE"]` |
| `budget` | part ごとの追加要求数の正整数上限、または明示的な `UNLIMITED`。PRICEは物理ラウンドの一組の経路を1要求と数える |
| `parallel_terminal` | 任意、既定は `false`。`actions` に `TERMINAL` を含む場合のみ `true` を指定できる |
| `parallel_cost` | 任意、既定は `false`。`actions` に含めた `STRICT_CLOSURE` と `PRICE` のうち少なくとも一方が必要。両方を指定すると厳密閉包から直接価格取得まで進められる |

通常の探索中は、同じキュー世代の最新の資源報告を使い、全方式の通常Q3と準備を優先する。CPU・起動・メモリの余裕を確認し、割り当て時にも再確認する。通常の仕事が戻ったら追加の発行を休止し、発行済みの仕事は回収する。並行時と終了後で所有、予算、受理結果を共有し、最終の引き継ぎは通常処理終了後に確定する。

- `parallel_terminal` は保留配分の構成別の先頭を調べる。通常のコンパイルがメモリ待ちのときも空き枠を利用できる。
- `parallel_cost` は通常のコンパイルがメモリ待ちのときには起動しない。再生・新規受理した合格候補から手法とMごとに厳密閉包を確認し、登録価格がある物理回路の不足経路を取得する。比較上限を得た後は保留構成の代表配分も測定順の選択に使う。結果は通常探索後に全対象で再比較する。モデル価格は順序とメモリ見積もりに用いる。別予約の検証価格は取り込まない。
- 先行する直接価格のメモリ見積もりは、登録されたX/Yの単価の大きい方に2,050バイトを掛けて11億バイトを加え、未測定コンパイルの既定値を下限にする。厳密閉包には同じ既定値を使う。実測ピークの保証はない。workerが総量と使用中のメモリを照合した要求だけを割り当てる。

継続RUNでは同一PLANへの初回追加に限り、通常のrelease更新でROUNDの設定と専用の `determination` worker規則を移行する。既存の方針やworker規則を上書きしない。後述の価格比較設定のみ、明示した更新で未指定の項目を追加できる。配備前に既存の準備要求が後継版でも実行可能かを照合する。

[選択処理](../src/trottertracks/rpe_phase1_screening.py) は対称配分で M ≤ 12 を追加確認の対象とする。保留配分は構成ごとに総ショット数の少ない先頭点から終端MSE下限を調べる。下限が閾値を超えた点を除外して再選択し、決まらなければ後続点も保留する。合格配分は手法・M別に有力候補から厳密閉包を確認する。直接価格による費用上限には合格・全ラウンドの厳密閉包・X/Y各8経路以上の直接価格P4が必要。候補の直接価格下限が上限を厳密に超える場合に除外する。既定ではモデル価格は確認順にだけ使う。直接価格の追加取得は固定PLANが8経路以上のPR-DFに限る。

[投入・回収](rpe_hchain_auto_screen.py) と [worker](run_rpe_phase1_screen_worker.py) は受理済み結果を再利用して再判定する。元のQ3判定、登録価格、κは維持する。part 内の `phase1-screen/STATUS.json` に進捗・保留・予算状態、処理終了時の `HANDOFF.jsonl` に対象配分ごとの判断理由と費用境界を出す。`PHASE_ONE_EXHAUSTED` は指定項目で追加投入が尽きたことを示す。保留点や未確認点は不合格に数えず、高精度MSEは実行しない。[模擬試験](../tests/test_rpe_phase1_screening.py)。

#### 再開時の照合と第1フェーズの価格比較

- 再開時には未着手の `QUEUED` のうち、元の要求・固定PLAN・入力ハッシュ・評価器・配分が一致するTERMINALだけを既存のジョブIDに再接続する。新規の予約は作らない。旧版のジョブIDも結果もない保留は、通常の候補選択で再び先頭になったときだけ再照合する。失敗時は `work.result` に理由と元の参照を残す。試行済みの失敗は再投入しない。
- `phase1_screening.p4_mode` は `DEFER` で追加の直接価格を次段へ送る。取得済みの直接価格は比較に使う。`IMPACT` は直接価格で上限があり、同じ物理回路の推定寄与だけで費用差を超え得る配分が `p4_min_affected` 件以上ある場合に限る。推定寄与だけで除外しない。従来の指定なしは `LEGACY` を保持する。[P4専用worker](run_rpe_phase1_price_worker.py) が固定版にない場合は追加のP4を保留する。イベント列は各経路の `events.inline_json_xz` にJSONをXZ圧縮しBase64で格納する。圧縮バイトの長さとSHA256を併記する。
- [固定Rモデル](../src/trottertracks/rpe_phase1_model.py) は既定で無効。H4 PR-DF、K=2 の検証結果の採用後、明示した `DEFER` または `IMPACT` と共に `fixed_r_model` に `directory`（絶対パス）、`final_sha256`（FINAL.json）、`groups`（採用する公式/R層の文字列の配列）を指定する。FINALからDESIGN.jsonとPLANを照合し、確認済みの整数幅だけを使う。開発時の提案幅や未確定の群は使わない。
- 同一公式・分割・厳密な実刻み・Rごとに、q=1,2,4のX/Y各8経路の直接単価で切片あり直線を当てはめる。予測対象は検証設計にあるq=8と、minimum・midでは64、large・tailでは16に限定する。別予約の較正値を明示的に使う場合は、検証ディレクトリ内の `CALIBRATION.json` の `calibration_sha256` を指定する。同ファイルの `design` はDESIGNのハッシュ、`paths` は物理IDごとに経路順で `sha256`（sources.jsonと同じ原本ハッシュ）、`X`、`Y`（RZ数）を並べた配列を持つ。較正値を本番の直接価格には登録しない。
- 手法・Mごとに、MSE合格かつ厳密閉包済みの上限と候補の下限を比較する。全ラウンドが揃い下限が最小上限を厳密に超える場合、`HANDOFF.jsonl` に `PRICE_MODEL_CONDITIONAL` として比較相手・区間・根拠を残す。境界一致、重なり、較正不足、適用外はモデルで除外しない。経験的な条件付き判定であり、元の合否・直接価格・候補を保存して再比較できる。検証資料を読めない場合は `STATUS.json` の `model_error` に記録し、直接価格の比較を継続する。

### その他の実行入口


[H4の3方式・離散130条件](../docs/research/h4_three_method_discrete_20261120/HANDOFF.md)：通常 `run_rpe_search.py` の `delta_over_h_values` とPR-DF絶対κの `values`、保存候補の厳密な離散制限。

`ensure_rpe_relay_transport.py` は通常Start/Resume後に指定runの配送版を選ぶ中央運用helper。固定科学コードを保ち、既存Stop・所有照合でrelayのみ切り替え、同じinvocation内の区間切替にも追従する。設定と検収は上記H4 HANDOFF、人工検査は `tests/test_rpe_relay_transport_*.py`。

`prepare_rpe_mixed_df_release.py` は通常releaseを基礎に、PBSで検収済みのDF固定SOURCE・工程別profile・入力配布・資源見積りを新しい混在運用版へ組み込む。設定生成のみで、起動・registry変更は行わない。[手順と検収](../docs/research/rpe_reviewed_fleet_20261118/HANDOFF.md#mixed-df-portable)、人工回帰は `tests/test_rpe_mixed_df_release.py`。

[最新通常入口とPBSの接続](../docs/research/rpe_pbs_current_integration_20261118/HANDOFF.md)：既存Gateway/共通CLIからPBSへ人工taskを配送し、component版・保存exact回収・再開を検収。保存値だけの回収検査callerは同資料のharvest節。

[価格検証統合と4環境配置](../docs/research/rpe_price_release_integration_20261118/HANDOFF.md)：`prepare_rpe_release_fleet.py`、`manage_rpe_release_deployment.py`、`run_rpe_search.py` が既存registry・workerを使って固定版を配置・照合し、操作をRomuTailへ送る。

[RomuTail中央管理への移行](../docs/research/rpe_romutail_controller_20261118/HANDOFF.md)：通常schedule/Gateway、`check_rpe_romutail_distributed.py` の実3ホスト人工検収、状態移送・配置・保存結果公開の補助CLI。

[信号・compile・監査とQ3の共通分散実行](../docs/research/rpe_distributed_preparation/HANDOFF.md)：通常schedule入口、準備stage adapter、人工検収、local0一括配置・検査。

[候補別のdry-check PASSホストへのQ3割当](../docs/research/rpe_q3_host_eligibility/REPORT.md)：保存READINESSを通常準備へ結合し、新規claim直前に現在の実行環境も照合。実H4起動0、人工queueで検査。

[H4の高速な準備](../docs/research/rpe_h4_readiness_fast_20261117/README.md)：`run_rpe_schedule_search.py --plan-only --prepare-readiness --preparation-cache DIR` で保存履歴差分→選定→乾式検査→READY。既定の科学経路と旧遠隔配布物は保持する。

[実H4分散runの事前検査](../docs/research/rpe_distributed_h4_plan_20261117/REPORT.md)：`check_rpe_q3_host_readiness.py` は固定workerのSOURCE/入力照合と既存adapterの明示dry-checkだけを呼ぶ。queue/worker/execute/collectは起動しない。[local0運用](../docs/research/rpe_distributed_h4_plan_20261117/LOCAL0_DRY_CHECK.md)。

[分散Q3運用](../docs/research/rpe_distributed_q3/HANDOFF.md)：`run_rpe_q3_worker.py` はHTTP pull/SSH mailbox、`run_rpe_q3_relay.py` はローカル0のqg1/qg2中継、`check_rpe_distributed_q3.py` は通常schedule入口の人工検収。中央探索・予算はserver2のみ。

`check_rpe_distributed_prefix.py`：固定SOURCEを指定し、分散worker経由の既存guarded DPを人工表で検査。host別cacheのHIT・逐次exact一致・再開0を確認する。実H4を評価しない。

`show_rpe_controller_status.py`：PBS独立探索の中央制御が書く `CONTROLLER_STATUS.json` を要約する。ログインノードでは `cat` だけを使い、計算ノードへの接続やキューDBの読取りは不要。[運用ルール](../docs/research/rpe_distributed_operations.md)の「計算ノードに入らずに状態を確かめる」、人工検査は `tests/test_rpe_controller_status_reader.py`。

[H-chain探索マップ](../docs/research/rpe_distributed_operations.md#ブラウザで中央の保存結果を確認)：`serve_rpe_search_map.py` で中央の最新の保存結果を閲覧。

[run_rpe_schedule_search.py](run_rpe_schedule_search.py)：PR複数要求幅と共通queue/DP cache、PF/B0Iの元method CLIへのdispatch。[統合HANDOFF](../docs/research/pr_width_throughput_integration_20261117/HANDOFF.md)。

`collect_saved_rpe_costs.py`：[固定入力と同一commandによるH4保存比較](../docs/research/h4_saved_rpe_cost_catalog_20261116/HANDOFF.md)。INPUTS.sourcesに固定SHA/pathを追加して再実行。出力は候補CATALOG/方式別最安/REPORT。Q3/価格の計算、solverや探索は起動しない。

`reassess_full_h_m0_zero_zz.py`：[採択規則による保存m0再判定・固定総額](../docs/research/full_h_m0_zero_zz_admission_total_20261116/REPORT.md)。run01完了、再実行しない。旧会計を無変更で再利用し、sampling/QPY parse/build/compile/予測/fit/Q3は呼ばない。旧保留run01は別pathで保全。

`account_full_h_reference_scenario.py`：[保存m0 STOP受入・会計準備](../docs/research/full_h_m0_reference_total_20261115/REPORT.md)。固定Git readerとexact表現を再利用。run01は0受入/2保留で加算前にnullを返して完了、再実行しない。正の集計経路は人工価格のみで検証。

`run_full_h_f1_diagnostic.py`：[F1結果](../docs/research/full_h_f1_model_diagnostic_20261115/REPORT.md)。固定D7特徴量・exact predictを再利用し、26軸gateとm6部分額のみ。run01完了済み、再実行しない。

`admit_full_h_d7_holdout.py`：[D7の保存受入・26軸接続](../docs/research/full_h_d7_holdout_admission_plan_20261115/REPORT.md)。既存Git evidence readerを再利用。保存比較を転記し、予測/平均/誤差/Gを再計算しない。

`freeze_pf_closure_prices.py`：[PF条件付き価格60軸](../docs/research/pf_closure_prices_20261115/REPORT.md)。既存exact predictを再利用。metadata準備/実行を分け、run01は完了済み・再実行不可。fit/compile/N/Gなし。

`admit_pr_df_ld1_f0.py`：[F0のC受入](../docs/research/pr_df_ld1_f0_admission_20261115/HANDOFF.md)。既存固定JSON readerを再利用し、保存診断・上界をcandidate/axisへmetadata接続。確率/価格の再計算なし。

`freeze_full_h_d7_models.py`：[D7の受入/2fit/4予測固定](../docs/research/full_h_d7_model_freeze_20261115/REPORT.md)。固定Aのfit_identified→C exact fit/predictを再利用し、公開JSONを元D1 metadata gateへ接続。準備はmetadataのみ、固定run01は完了済み・再実行禁止。holdout科学処理なし。

`admit_pr_df_ld1_m4_holdout.py`：[LD1 m4の保存receipt/比較受入](../docs/research/pr_df_ld1_m4_holdout_admission_20261115/HANDOFF.md)。既存reader/path_bindingを再利用し、8元receiptと2保存exact比較を照合・copyする。平均/誤差/予測/fitは計算せず、元凍結値とD2結果を保持する。

`freeze_pr_df_ld1_residual_models.py`：[LD1残差2モデルとm4予測固定](../docs/research/pr_df_ld1_residual_freeze_20261115/REPORT.md)。--prepareはmetadata照合のみ。--executeの固定run01は完了済み、再fit/予測/上書き禁止。price_model_validationのexact solverを再利用。m4観測reader/compile/CI/Gなし。

`admit_pr_df_ld1_q3_prices.py`：[LD1固定Q3と保存価格のmetadata接続](../docs/research/pr_df_ld1_q3_price_admission_20261115/REPORT.md)。元receipt copyと26軸索引のみ。実物理kernel・sampling・価格平均・fit・費用会計は呼ばない。受入正本 c99d511e2、STOP。

`freeze_pf_m9_predictions.py`：[m9の固定12予測](../docs/research/pf_m9_prediction_freeze_20261115/REPORT.md)。引数なしは入力metadata確認のみ。元係数のexact predictを12回実施済み、run01の再実行・上書き禁止。fit/観測readerなし、観測取得・判定はD後続。

`admit_pf_m3_saved_prices.py`：[m3の保存PF価格受入](../docs/research/pf_m3_saved_price_admission_20261115/REPORT.md)。metadata bundle作成と固定evidenceへのguard結合だけ。受入済み結果は上書きせず、新compile/fit/予測/Gは起動しない。

`freeze_pf_stage1_models.py`：[固定PF Stage1の12モデル凍結](../docs/research/pf_stage1_model_freeze_20261115/REPORT.md)。既存C exact fit/predict、D受入済み24価格を使用。引数なしはmetadata確認のみ。承認済みrun01は完了済み、再fit・holdout・他roundを起動しない。

[最新Full PF metadata接続](../docs/research/full_pf_latest_price_guard_20261114/BUILD_COVERAGE.py)：旧coverage builderを再利用。科学runnerの新設なし。

[B0I・Full-Hの全13round Raw signal取得](../docs/research/truncated_fullh_signal_results_20261114/REPORT.md)（2026-11-14）：固定H4 DF10のB0I p7/S2/Δ.1とFull-H finite-K2/q=2^m/R448を各13round、一回評価。SOURCE5a172629d、26件すべて元数値gate PASS、Raw/corrected/reference/normalizationとB packetを保存。人工caller3件PASS、数値module不変、context復元1、旧signal受入/retry0。数値誤差・law距離・state誤差は未資格、MC/N/価格/G0。旧c546/6306計画・STOPを保全し公開後mandatory STOP。

[全方式の平均compiled価格モデル技術準備](../docs/research/rpe_mean_price_model_preparation_20261113/REPORT.md)（2026-11-13）：外部係数の加法式・境界covers・既存S＋単一C−S・4方式の受動B接続を追加。人工新11＋既存27＝38 PASS。全モデル未資格、実H4/H6の新S/C・保存再解析・sampling/compile/fit/G0。C1係数/26 E[S]/D requestと既存STOPを保全、公開照合後STOP。

[D価格adapterとRPE pipelineの統合](../docs/research/d_price_pipeline_integration_20261113/REPORT.md)（2026-11-13）：公開D candidate_price_adapterをC price_requestsへ接続。A固定LD1/LD2の13round metadataとD path→pending/外部mean→B会計を照合し、新8＋既存36＝44 PASS。path/S/finite cohortを適格E[C]へ昇格せず、軸・SOURCE/law/preparation/compiler/loweringを保持。実H4/preparation/sampling/compile/保存再解析/実N・G0、D物理資格と平均/N証拠は後続。

[RPE総コストpipelineの人工統合](../docs/research/rpe_optimization_integration_20261113/REPORT.md)（2026-11-13）：A PR・C baselineの全round signalをB shot配分/cost/selectへ接続。D向け未評価requestとphysical/lowering bindingを整備。人工新10＋B metadata2＋C/M5回帰24＝36 PASS、4方式の人工全13round・shot最小/G最小・点/区間・未資格/欠測を区別。実H4/saved再解析/実N・価格・G0、科学N資格producerとD価格は未取得。

[ベースラインsignal pipelineの技術準備](../docs/research/baseline_signal_pipeline_preparation_20261113/REPORT.md)（2026-11-13）：ベースライン全round signal経路を既存B/D/数値部品から接続。H4 DF10のFull PF・B0/B0I・Full-H pure RTE、S2/Y4/M5・prefix・明示q/R・有限Kを扱う。人工新12＋既存回帰12＝24 PASS、数値失敗値/欠測/未資格を保持。実H4・保存再解析・残screen・sampling/compile/N/RMSE/G0。

[H4 PR全13roundの平均構造RZ結果](../docs/research/h4_structural_schedule_results_20261113/REPORT.md)（2026-11-13）：固定H4 DF10/S2/p1/δ.1/K2・同preparationで残11lawのK0全PASS、新22 E[S]を取得。m0/m6四値を再実行せずcopyし全13round/26軸が同canonicalへ接続。SOURCE de2427d4a、99 wire-law検査、最大mass defect1.714e−12（tol1e−10）。元Sのideal有限law平均でE[C]/Gはnull。新sampling/full-path S/build/compile/fit/N/G0、計算再起動0、旧STOP保全。公開照合後mandatory STOP。

[H4構造価格・全13round経路の技術準備](../docs/research/h4_structural_schedule_preparation_20261113/REPORT.md)（2026-11-13）：固定B3216/同canonicalの13round metadataを接続し、m0/m6四値は83d219cc6からcopy専用。残11lawのK0→PASS時K1 batchを既存core/MeanKernelで準備、new8＋回帰18＝26技術test PASS。R255等を保持し、実T/terminal入力・同γ16外向き二乗法で巨大qR展開を回避。実新K0/E[S]/sampling/compile/fit/N/G0。最大22新Sの一括計画を公開、残差はD担当、公開照合後STOP。

[H4 kernel run02：K0 PASS・K1平均構造RZ四値](../docs/research/h4_structural_kernel_20261113/run02/REPORT.md)（2026-11-13）：SOURCE19b95d8b3で同H4 DF10/S2/p1/δ.1/K2・1prep/2lawを一回実行。K0全9wire PASS、kernel/状態辞書を保存後、m0/m6×XYの実E[S]四値を取得（各mでX=Y、1743.6682557187337/1764659.275564426）。数値区間・元Accounting parityを保存。sampling/full-path S/build/compile/fit/N/G0、E[C]はnull・C1未資格のまま。旧run01/STOP保全、公開照合後mandatory STOP。

[H4 K0入力STOPと技術修正版](../docs/research/h4_structural_kernel_20261113/REPORT.md)（2026-11-13）：K0→PASS時K1 runnerと数値契約を実装、新8（人工7/固定metadata1）＋旧10技術test PASS。SOURCE0f7d65d5fはB configuration locator誤りで物理K0前にUNKNOWN STOP。実descriptor/kernel/parity/平均S四値は未実施・null。参照chainを修正版19b95d8b3でmetadata照合し、科学再実行なし。指示§4 STOP保全、run02案のみ公開。新sampling/full-path S/compile/fit/N/G0。

[H4 PRの物理閉状態診断](../docs/research/h4_pr_physical_closure_20261113/REPORT.md)（2026-11-13）：固定H4 DF10/S2/p1/δ.1/K2の1prep・R2/R128を診断。324非identity/9basis、reset/phase/head境界からS observableの有限wire-marginal状態の十分条件を確認（tail enclosure80〜120）。物理kernel/parity/実平均S/Cは未取得、MODEL false。最終10技術test PASS。初回seed設定STOPを保全し同scope修正、成功SOURCE eeccdf18e・縮約解析2b3b0ee7f。新sampling/full-path S/build/compile/fit/N/G0、旧S0a等を保全、公開照合後STOP。

[固定H4 S0の平均compiled価格検証計画](../docs/research/h4_s0_mean_price_plan_20261113/REPORT.md)（2026-11-13）：SOURCE bdd2b9356。固定A S0のexactκ/M12・H4 m0(q1/R2)/m6(q64/R128)を公開B V2へmetadata接続。新7技術test PASS、13round価格null。両候補の一致direct/modelは公開索引に未確認。閉状態診断1prep/2law・compile0を第一案、別案は有限4path/最大8wrapper。新S/価格再解析/sampling/compile/fit/N/G0、C1未資格・S0a履歴を保全し、公開照合後STOP。

[B V2価格接続と長q平均価格の次段階設計](../docs/research/bv2_mean_price_validation_design_20261113/REPORT.md)（2026-11-13）：SOURCE58382c54c。固定B6a9 V2 MeanPriceLookupを再利用するC受動入口を追加、新12人工/metadata結合test PASS。値ありrecordに平均compiled quantity明示を要求し、S0a/旧ID付替え/資格昇格を拒否。旧118候補/236軸と4方式の資産/欠測を静的整理。実平均S/C・物理閉包は未取得、選択B domainのclosure診断等4候補を未承認計画化。新S/C再解析/sampling/compile/fit/N/G0、旧結果/STOP保全、公開照合後STOP。

[S0a run02：実保存8件の構造S照合](../docs/research/s0a_saved_structure_results_20261113/run02/REPORT.md)（2026-11-13）：修正版SOURCE9516351e6で保存normal index0の4path×XY8 Sを一回評価し、元C1保存Sと8/8整数完全一致。各X/Y SはH4 q8/R8=21664、q16/R8=46559、H6 q1/R32=158669、q2/R32=321151。input/preparation/law/phase/allocation/digest検査を通過、元roleとrun01失敗STOPを保全。平均S/C・物理閉包・モデル資格は未取得、qualified=false。新sampling/compile/fit/N/G0、公開照合後STOP。

[S0a run01の設定エラーと技術修正](../docs/research/s0a_saved_structure_results_20261113/REPORT.md)（2026-11-13）：SOURCE11cb91a65でrun01を1回起動、context exec scopeのast渡し漏れでS開始前に失敗STOP。新S0/8、保存S照合0、全4path未評価。修正版SOURCE9516351e6と人工14件PASSを公開、run02案はmetadata準備だけで未実行。旧STOP/role/モデル資格を保全、修正版再試行はユーザー判断、公開照合後mandatory STOP。

[S0a保存構造価格の実行準備](../docs/research/s0a_saved_structure_preparation_20261113/REPORT.md)（2026-11-13）：SOURCE11cb91a65。固定C1の保存4path/XY8計数に向けreader・law/identity検査・S専用runnerを準備。新13＋旧9＝22技術test PASS。raw/inputは所在のみ確認、実S・保存S比較は未実行。元係数/資格/平均provider不変、内容hashと実contextは実行時検査。初回人工importのlowering副作用と修正をREPORTへ記録。明示科学許可待ち、公開照合後STOP。

[C1状態閉包とStreaming計数の技術検証](../docs/research/c1_physical_state_stream_preparation_20261112/REPORT.md)（2026-11-12）：SOURCE c1135fdb9。C1のpending basis/Z・tail phase・terminalをSOURCEで調査し、元計数wordへforward-only tailを渡す最小consumerを追加。新9＋旧3＋sampler toy1＝13技術test PASS。単純縮約の人工反例は確認、実H4/H6の閉包・event生成なしの平均S/compiled価格は未確認。consumerは全event処理時間が残り、producer全接続は未実装。S0a保存4path/XY8件は未実行案、実科学計算・再解析・compile・fit・N/G0、公開照合後mandatory STOP。

[長q・大Rの平均compiled価格の技術準備](../docs/research/mean_compiled_price_preparation_20261112/REPORT.md)（2026-11-12）：SOURCE09489eedb。C1 Accounting/旧局所期待formを再利用し、closed-state期待報酬の二乗合成と受動c_providerを実装。新15＋旧pure3＝18技術test PASS、人工全列挙と一致。固定状態ならqR展開を避けられるが、実C1の累積Z/phase閉包・平均S・compiler残差は未資格で実価格missing。C−S残差のみを扱い二重計上を拒否。κ scheduleはB外部contextのcopy、M/N最適化なし。旧40/16案は非実行、将来S0保存再解析等は別許可。実科学計算/compile/価格fit予測/N/G0、公開照合後STOP。

[A P1対応・長q/大R価格検証の準備](../docs/research/r_price_longq_largeR_preparation_20261111/REPORT.md)（2026-11-11）：公開A71ba49bbの12候補・同policy条件付きNを無変更copy。C1価格との重複はH6 m4/R16,R32の校正2点。第一案はH4 m6/H6 m8のbaseline＋R128、4セル・最大40 wrapper、原因分離R-onlyと短時間各16は別の任意案。metadata SOURCE f0daeb96b、8技術test PASS。構造Sのstream化/局所境界法を比較し、m12やR256を自動compile/外挿しない。新科学計算・価格予測・再解析・N/G0、科学実行未承認、公開照合後STOP。

[R価格Phase 1実行結果](../docs/research/r_price_phase1_results_20261111/REPORT.md)（2026-11-11）：Linear H4/H6・1Å・STO-3G・保存DF10/19、H4 S2/δ.1/p1/K2とH6 m5_best/δ1.6/p7/K2。SOURCE1a87e5331で通常64＋別rare16 compile、保存C/S59 path再利用。係数を7eeabf0aで検証取得前に凍結し再fitなし。独立n8の相対RMSEはH4 q16/R8で1.039841%、H6 q2/R32で0.229959%。有限cohort観測、採用閾値未設定・model未採用、全law/長q-R/総CI/全Gは未資格。新signal/N/G0、公開照合後mandatory STOP。以下の準備記録・過去STOPは履歴として保持。

[R価格Phase 1の実行準備](../docs/research/r_price_phase1_preparation_20261111/REPORT.md)（2026-11-11）：保存C/S接続・paired3係数fit・Git凍結後validation・別unit rare診断の専用runnerを準備。公開A/B metadata整合、新14＋旧R回帰9＝23人工/mock PASS。固定SOURCE/PLAN、最大64＋16 wrapperの科学scopeは未実行。実分子sampling/S再計数/compile/fit/価格予測/再解析/N/G0、公開照合後STOP。

[R可変compiled価格の調査・設計](../docs/research/r_variable_compiled_price_design_20261111/REPORT.md)（2026-11-11）：H4 S2/δ.1/p1/K2・H6 m5_best/δ1.6/p7/K2の固定Rモデルを保全し、構造価格＋少数compiled残差補正を提案。R binding/保存lookup adapter、人工/mock9件PASS。新R Cはnull、実科学計算・価格取得/予測/fit/G0。最小新q×R/希少event計画は未承認・未実行、公開照合後STOP。

[H6 provider統合・H4/H6全13round N/C coverage](../docs/research/h6_provider_integration_nc_coverage_20261111/REPORT.md)（2026-11-11）：固定B cb2 APIへ保存lookup factoryを追加。C provider/テストをbyte一致再利用、24技術test PASS。H4公開89c91c69の整数検証済みNとH6公開f4c0bdaのNを静的転記し52行条件付きPASS。直接CはH4 5候補/H6 8候補、PR全law/長q/共有CI/全RPE採用は未資格。新科学計算・実N×C/G0、B実行領域へ非介入、公開照合後STOP。

[H4価格providerのB接続](../docs/research/h4_price_pipeline_integration_20261110/REPORT.md)：科学runnerは追加せず、Bのh4_saved_price_providerをrun_missingのC callbackへ渡す。lookupのみ、null/資格不足の自動再呼出しなし。

`run_h6_df19_rpe_m8_12.py`の[完了結果](../docs/research/h6_df19_rpe_m8_12_results_20261110/REPORT.md)：SOURCE fca50d36fの一括10候補全ideal条件付きPASS。保存m0..7を再計算せず26候補/13roundのNを取得。価格/G/最適化へ自動進行せず、再実行しない。

`run_h6_df19_rpe_m8_12.py`：[残5roundのN専用一括準備](../docs/research/h6_df19_rpe_m8_12_preparation_20261110/REPORT.md)。既存`run_missing/H6ActionBatch`を1回呼び、保存m0..7を再計算せず13round coverageへ接続する。追加人工7件PASS。実行は明示許可後だけ、C/G・retry/resumeなし。

`plan_pf_pr_rpe_cost.py`：[統合REPORT](../docs/research/pf_pr_rpe_cost_integration_20261110/REPORT.md)。固定Git JSONからH4/H6 schedule・candidate・保存N/C・不足batchを静的に出力する。実signal/N/価格予測/G実行modeなし。数値入口は`pf_pr_rpe_pipeline.run_fixed_evaluation`で、実データ使用には別途科学scopeが必要。

`run_h6_df19_rpe_m7.py`の[完了結果](../docs/research/h6_df19_rpe_m7_results_20261110/REPORT.md)：SOURCE dcd6a7c87の固定2候補を一回評価、ideal条件付きNは各軸PF705/PR846。旧roundは再計算せず保存値へ接続。m8以降・価格へ自動進行しない。

`run_h6_df19_rpe_m7.py`：[m7準備](../docs/research/h6_df19_rpe_m7_preparation_20261110/REPORT.md)。T12.8/qPF8の固定PF/PR各1候補だけを旧D2 actionへ接続する。`check_h6_df19_rpe_m7.py`の人工3件PASS、旧m6/D2 guard不変。実H6は明示許可後にfresh outputで実行し、m8以降・価格へ進まない。

`run_h6_df19_rpe_m6.py`の[完了結果](../docs/research/h6_df19_rpe_m6_results_20261110/REPORT.md)：SOURCE c9aa89548で固定2候補を一回評価し両方ideal条件付きPASS、PF/PR各軸N705/772。旧結果とrun01を保全、m7以降・価格へ自動進行しない。

`run_h6_df19_rpe_m6.py`：[m6準備](../docs/research/h6_df19_rpe_m6_preparation_20261110/REPORT.md)。既存D2のaction/geometryを変更せず、T6.4・PF/PR各1候補だけへ接続する。`check_h6_df19_rpe_m6.py`の人工3件PASS。実H6は別途明示許可後にfresh outputで一回実行し、価格・m7以降へ進まない。

`run_h6_df19_rpe_d2.py`の[完了結果](../docs/research/h6_df19_rpe_d2_results_20261110/REPORT.md)：SOURCE e0503b769、固定8候補を一回評価し全てideal条件付きPASS。run01と旧D1/計画を保全、m6以降・価格・全Gへ自動進行しない。

`run_h6_df19_rpe_d2.py`：[固定D2計画](../docs/research/h6_df19_rpe_d2_preparation_20261110/REPORT.md)の4round・8候補だけを実行する入口。保存H/stateとtail定数、T=.4 reference、D1政策を再利用し、対角化なしの行列指数/Taylor作用と既存D1 geometryでNを評価する。科学実行は利用者の明示許可範囲に限り、fresh outputを指定する。sampling/build/compile/fit/Gなし。人工7件の記録は[こちら](../docs/research/h6_df19_rpe_d2_results_20261110/synthetic_tests.txt)。

`run_h6_df19_rpe_d1.py`：[係数prior・D1一括計画](../docs/research/h6_df19_rpe_prior_execution_preparation_20261110/REPORT.md)。保存係数prior→h=.8/.1→固定4点N→条件付き部分費用の明示入口。今回実行したのは`--help`と人工testのみ。実H6入力を渡す実行は別途科学許可が必要。

[H6 RPE D1](../docs/research/h6_df19_rpe_d1_20261110/REPORT.md)：今回追加したのはAPIと人工test。`python -B tests/check_h4_df10_rpe_connection.py -v`／`python -B tests/check_h6_df19_rpe_connection.py -v`で人工25件。実H6の数値driverは起動していない。[別許可後の計画](../docs/research/h6_df19_rpe_d1_20261110/D1_PLAN.md)。

[Track D×元PR/RPE共通interface](../docs/research/track_d_resource_interface_20261110/REPORT.md)（2026-11-10）：Strong／whole-path Referenceの科学inputs・control価格を分離し、既存総集計へ薄く接続。固定H4/CDF8/LD2/S2/s1/r32/K0/h=.1・元H ground/準備費除外・13round/P0/C1 OFFは旧N/価格/総値の読取専用。人工＋read-only 24 test method PASS、実H4の新N・再集計・回路・fit0。他algorithm統合なし。次候補は同条件r16（未実行）、公開確認後STOP。 実装：`trottertracks.track_d_resource_interface`、読取CLI：`scripts/inspect_track_d_resource_interface.py`、test：`tests/check_track_d_resource_interface.py`。

[Track D run内部再走査削減](../docs/research/track_d_bridge_run_reuse_20261110/REPORT.md)（2026-11-10）：Linear H4／1Å／STO-3G／Nα=Nβ2・元H／number-CDF8／元順LD2／S2/s1/r32/K0／h=.1、保存q4/cut2・q8/cut4各sample00／C1 OFF、元H ground仮定・準備費除外。run内部再走査削減で旧新の各反復word／位相／全56資源一致、70人工回帰＋保存54case PASS。前回高速版に比べnative段階q4 1.15〜1.18倍・q8 1.32〜1.33倍、q8 RSSは4〜8%増。全unit epochとCX frontier再構築／最悪O(RL)/O(L)は残る。A/F/S不変、新P0／sampling／q16以上0、公開照合後STOP。 実装：`src/trottertracks/track_d_bridge_run_reuse.py`、`scripts/run_track_d_bridge_run_reuse.py`、`tests/check_track_d_bridge_run_reuse.py`。

[Track D stream bridge性能結果](../docs/research/track_d_stream_bridge_fast_20261110/REPORT.md)：`run_track_d_stream_bridge_fast.py`の固定入力準備・人工54比較、旧keyword不備を保全した`complete_track_d_stream_bridge_benchmark.py`、同時主比較`measure_track_d_stream_bridge_paired.py`。最初のfrozen runnerのbenchmark keyword不備は履歴として保持し、完成済みCLIを再開しない。新しい実行ではmodule APIと互換adapterをscopeに合わせて再利用する。原本／run01／run02／STOP保持、新P0=0。

`run_track_d_phase_q8_transfer.py`：[Phase＋q8結果](../docs/research/track_d_phase_q8_transfer_20261110/REPORT.md)。selectで価格非依存にq8先頭IDを固定、executeでq4 phase4＋q8 raw予測4、予測commit後のみcompare。旧q4観測／counterを再利用し、新P0は呼ばない。run01の初回preflight失敗／修正／結果／STOPを保持し、追加pathやq16以上へ自動進行しない。

`run_track_d_h4_native_bridge.py`：[保存H4 q4結果](../docs/research/track_d_h4_native_bridge_20261110/REPORT.md)。predictはraw4のみ、比較前にcommitで固定し、compareが既存compiled4と照合。`check_track_d_h4_native_phase.py`は固定予測word／compiledのread-only順序・角・phase診断だけ。run01／旧STOPを保全し、再開／追加pathへ自動進行しない。

`run_track_d_native_emitter_development.py`：[技術結果](../docs/research/track_d_native_emitter_development_20261109/REPORT.md)。固定54保存人工raw QPYをhash照合し、最大5qubitのnative lowering／部分bridge／位相付き作用／保存価格を確認した完了済みrunner。新P0・H4・sampling・fit/N0。run01／STOPを保全し、追加実行へ自動進行しない。

`run_track_d_t1_h0.py`：[固定PLAN](../docs/research/track_d_t1_h0_p0_bridge_20261109/PLAN.md)の保存54人工case、指定3人工P0、保存H4 q4_sample00/q64_sample00だけを扱う完了済み一括runner。新sampling/H4 compile/H4 simulationは行わず、原本はread-only。run01/STOPを保持し、再開・追加実行しない。[結果](../docs/research/track_d_t1_h0_p0_bridge_20261109/REPORT.md)。

[Track D T0](../docs/research/track_d_t0_native_resources_20261109/REPORT.md)：新しい科学runnerは追加せず、`python3 -B tests/check_track_d_native_resources.py NativeTests`と既存環境の`python -B tests/check_track_d_native_resources.py QiskitNativeTests`で人工計数／readerを検査する。新P0・H4・simulationなし。既存設計mockも回帰実行し合計29件PASS。

[O5 C1実H4/q4結果](../docs/research/track_d_o5_c1_head_tail_h4_q4_20261108/REPORT.md)：Linear H4/1Å/STO-3G/Nα=Nβ=2・元H/Number-CDF8/元順LD2/S2/s1/r32/K0/δ=.1、保存q4_sample00/cut2・元H ground仮定/準備費除外。全256 raw/新4 post PASS、両方式CX−30、depthはStrong−178/Reference−81、相対depth差縮小97・CX差不変。旧4適格再利用、新P0合計4。χ要約の配列形状エラーSTOPを保全し保存結果集約のみ完了、科学retry0。全law/全RPE未資格、原本非公開・公開照合後STOP。

`run_track_d_head_tail_artificial.py`：固定q2_mixedの一回限定C1比較。局所/全入力PASS後だけP0、旧C7-2 baseline適格再利用、公開後STOP。

`run_track_d_o5_q4_metadata.py`：保存C6a q4全16本のevent-only読取、固定selector/featureへの薄い接続と集計。

`run_track_d_c8_1_completion.py`：保存sample00の最終pairedχを入口とし、PASS後だけ保存残7raw/最大28P0・post、全8適格時だけ価格統計。

`run_track_d_c8_1_nofusion.py`：旧診断完了後、保存q64の4 postcheckだけをsimulation fusion無効で再検証しSTOP。

`run_track_d_c8_1_diagnostics.py`：承認済み保存q64 postcheckの失敗診断、数値条件不変。

[C8-1停止済み結果](../docs/research/track_d_c8_1_q64_20261108/REPORT.md)：旧SOURCE6b1d613d sampling/raw/P0と新SOURCE8a6bbdac postの来歴を保全。sample00 post全4が固定observable許容値で不成立、残7未開始。両runnerは再実行・resumeしない。次の数値診断はユーザー/GPTの新しい明示許可後のみ。

[C8-1高速化引継ぎrunner](run_track_d_c8_1_accelerated.py)：[承認済みPLAN](../docs/research/track_d_c8_1_q64_20261108/ACCELERATED_COMPLETION_PLAN.md)。旧controllerのactive task drain/STOPを待って未着手taskだけ継続する。compile予約1、raw/post native並列、sampling0/完了済み再実行0。旧SOURCE/STOPを保持、sample00 gate・固定精度・総32 compile上限は不変。

[B/C固定scalar runner](run_track_d_bc_total.py)：[PLAN](../docs/research/track_d_bc_total_20261108/PLAN.md)の保存N/直接平均/固定A・F・Sによる一campaign。`--preflight`はmetadata照合、`--execute`は全13-round条件付き会計。新回路/fit/Nなし、失敗後retry/resume禁止、公開照合後mandatory STOP。

[B6b明示runner](run_track_d_b6b.py)：[固定PLAN](../docs/research/track_d_b6b_bc_integration_20261108/PLAN.md)の固定Git metadata/coverageと4人工case・最大16 P0 wrapperだけ。実H4のsampling/build/compile・価格再解析・N算定・全RPE集計を実行しない。人工検証後は結果公開とmandatory STOP。

`run_track_d_c6b_accelerated.py` は[利用者承認済みSOURCE引継ぎ](../docs/research/track_d_c6b_q8_20261107/ACCELERATED_COMPLETION_PLAN.md)の残task専用入口。固定済みeventを読み、完了済みraw/compile/postcheckを再実行しない。新sampling0、旧新128 compile上限。

`run_track_d_c6b.py` is the explicit q8/n32 exploratory runner, separate from the frozen C6a q2/q4 entry. See [fixed scope](../docs/research/track_d_c6b_q8_20261107/PLAN.md). Canonical sampling, C3/C5 builders and the existing P0/checker are reused. Raw PASS gates each path's maximum four compiles; no automatic additional stage after STOP.

C6a結果のC6b提案整理は `summarize_track_d_c6a.py`（完全pilotの既存統計・モデルだけ、q8実行なし）。[結果](../docs/research/track_d_c6a_paired_price_20261106/RESULT.md)。

C6a専用入口：`run_track_d_c6a.py`。[固定PLAN](../docs/research/track_d_c6a_paired_price_20261106/PLAN.md)。既存canonical sampler/CAR/C3/C5/P0を再利用し、明示実行だけ。

[C5結果](../docs/research/track_d_c5_q2_20261106/RESULT.md)：共通request入口・人工16件・固定q2 raw/4postcheck PASS。strong手動境界融合/位相集約を統一し、P0後7価格は旧C2と一致。有限fixture限定、C6未実施、mandatory STOP。

[run_track_d_c5_q2.py](run_track_d_c5_q2.py)は[C5固定q2 PLAN](../docs/research/track_d_c5_q2_20261106/PLAN.md)専用。共通ordered requestでrawを検査し、PASS時だけ最大4 wrapper。完全byte一致のC2 compiled保存回路は再利用し、新samplingやq4/q8再実行はしない。

[C3 q4/q8補完結果](../docs/research/track_d_c3_q4_q8_20261106/COMPLETION_RESULT.md)：raw両q・全8 postcheck・最終paired/χ照合PASS。強いstep境界融合を維持して両fixtureでCX/depth減、qubits+8。中断後は保存回路の最後の検証のみ、新compile0。固定fixture限定・mandatory STOP。 補完入口は[`complete_track_d_c3_run02.py`](complete_track_d_c3_run02.py)、保全回帰testは`tests/check_track_d_c3_completion.py`。

Track D C3は[`run_track_d_c3_q4_q8.py`](run_track_d_c3_q4_q8.py)。[固定PLAN](../docs/research/track_d_c3_q4_q8_20261106/PLAN.md)でq4/q8だけを扱い、既存compile/postcheckを再利用する。通常testから科学実行しない。
[run_track_d_b4_2.py](run_track_d_b4_2.py)は[B4-2固定PLAN](../docs/research/track_d_b4_2_rpe_shots_20261106/PLAN.md)の保存B1→元H ideal統計専用。明示`--execute`、fresh run01、retry/resume0、mandatory STOP。一般testや旧runnerから自動実行しない。

[Track D B4-1](../docs/research/track_d_b4_1_rpe_statistics_implementation_20261106/REPORT.md)は科学runnerを追加しない。人工検証入口は `PYTHONPATH=src python -B -m pytest -p no:cacheprovider -q tests/check_track_d_original_h_accuracy.py`。実H4評価は別許可。

[C2固定q2結果](../docs/research/track_d_c2_q2_compile_20261106/RESULT.md)：4 wrapper compile/postcheck PASS。ReferenceはCX4100→3860・depth6096→3014、RZ/qubits増。固定fixture限定、mandatory STOP。

[Track D C2固定q2 compile](../docs/research/track_d_c2_q2_compile_20261106/PLAN.md)：C1の保存rawを使う2方式×X/Yの4 wrapper限定。P0・cut・phase固定、公開後mandatory STOP。

[B1/C1結果](../docs/research/track_d_b1_c1_validation_20261106/RESULT.md)：元H向け13-round条件付きoperator十分条件成立、固定q2 raw correctness PASS。compile・新sampling・N評価0、B2/C2未実施、mandatory STOP。

[Track D B1/C1固定検証](../docs/research/track_d_b1_c1_validation_20261106/PLAN.md)：保存13-roundの元H向けoperator誤差接続と、sample00→01・q2のwhole-path raw correctnessだけ。B2/C2・compile・新samplingは対象外。

[Stage A結果](../docs/research/track_d_h4_paired32_reference_20261106/RESULT.md)：保存32本すべてでCX/depth減、RZ増、qubits9→17。32 precompile／128 postcheck PASS、有限cohort限定、mandatory STOP。

[run_track_d_h4_paired_reference.py](run_track_d_h4_paired_reference.py) は[Stage A保存32 path](../docs/research/track_d_h4_paired32_reference_20261106/PLAN.md)専用。元SOURCE・保存events/reference/rawを必要とし、全precompile PASS後だけ最大128 wrapper compile。新sampling・RPE統計／全費用へ進まない。

[run_track_d_h4_reference.py](run_track_d_h4_reference.py) は[実H4固定word02](../docs/research/track_d_h4_reference_validation_20261106/PLAN.md)のcorrectnessとPASS時6 full-wrapper compileに限定する。元SOURCEと保存結果の隔離入力が必要で、終了後mandatory STOP。

[run_track_d_minimal_reference.py](run_track_d_minimal_reference.py) は[固定人工path](../docs/research/track_d_minimal_reference_validation_20261106/PLAN.md)のcorrectnessとPASS時の6 wrapper compileだけを実行し、mandatory STOPする。通常の回帰testではない。

`scripts/` はコマンドラインから実行する入口を置く。研究ロジックの本体は原則として
`src/trotterlib/` にあり、runnerは条件の読込み、呼出し、成果物保存を担当する。

最新の研究段階は[`../docs/research/研究概要・現状.md`](../docs/research/研究概要・現状.md)、
各runnerと成果物の対応は[`../artifacts/validation_manifest.json`](../artifacts/validation_manifest.json)を
参照する。下記の「現行」は、最終科学結論を意味せず、現在の近似検証で使う経路を表す。

## 現行の検証runner

### PF誤差係数

| runner | 用途 |
|---|---|
| `run_pf_delta_validation.py` | 小規模系でPF係数の定義・delta依存・参照値を比較 |
| `run_pf_c_system_size_validation.py` | H-chainの系サイズ方向とstate-action経路を検証 |
| `run_df_ground_state.py` | DF Hamiltonianの基底状態snapshotを作成 |
| `benchmark_df_ground_state.py` | 基底状態計算経路の計測 |
| `validate_pauli_partial_cgs_all_prefixes.py` | Pauli partial回路係数のprefix検査 |

### finite RTE

| runner | 用途 |
|---|---|
| `run_finite_rte_signal_validation.py` | 演算子誤差、状態上の複素期待値、半径、位相上界を検証 |

### コンパイル後回路コスト

| runner | 用途 |
|---|---|
| `run_random_circuit_cost_validation.py` | イベント単純加算と一体コンパイルを比較 |
| `run_rte_boundary_cost_validation.py` | 2・3イベントの境界補正を検証 |
| `run_rte_boundary_cost_replication.py` | 境界分類を別乱数seedで再検証 |
| `run_hierarchical_cost_validation.py` | 局所補正、長さ、制御付き反復をまとめて検証 |
| `run_rte_order_stratified_cost_validation.py` | 低確率Taylor次数を条件付き抽出して検証 |
| `run_rte_connected_cluster_cost_validation.py` | 1--3イベント境界補正の運用推定を検証 |
| `run_rte_connected_cluster_transfer_validation.py` | $L_D$・短時間幅が異なる条件へ移した場合を検証 |
| `run_rte_connected_cluster_holdout_supplement.py` | 独立検証の標本を補充 |
| `run_rte_connected_cluster_k4_calibration.py` | 不通過条件の4イベント係数を較正 |
| `run_rte_connected_cluster_k4_extrapolation_diagnostic.py` | 4イベント補正の外挿診断 |
| `run_rte_paired_k4_l8_validation.py` | 同一イベント列で4イベント補正の構造残差を検証 |
| `run_controlled_repetition_holdout.py` | 制御付き反復回路の反復数依存を検証 |
| `run_rte_cost_angle_invariance_validation.py` | 回転角をまたぐmetric cache再利用可否を検証 |
| `run_h5_system_size_cost_validation.py` | H5の対応あり構造検証 |
| `run_h5_independent_cost_validation_batch.py` | H5の独立係数較正・未使用回路検証 |

### RPE信号・測定回数・1 shotコストへの接続

| runner | 用途 |
|---|---|
| `run_rpe_round_cost_connection_validation.py` | 短いRPE段で信号半径、shot数、回路costを接続 |
| `run_rpe_hadamard_failure_validation.py` | 仮想Hadamard測定と失敗確率を検証 |
| `run_rpe_hadamard_proxy_resource_validation.py` | $q=8$の1 shot cost proxyと資源集計を検証 |
| `run_rpe_allocation_sensitivity_validation.py` | 位相誤差・失敗確率配分の感度を比較 |
| `run_rpe_four_round_accounting_validation.py` | $q=1,2,4,8$の限定4段を集計 |
| `run_rpe_four_round_phase_validation.py` | $q=8$物理信号と4段の分枝付き位相復元を検証 |
| `run_rpe_target_round_horizon_validation.py` | 目標精度から必要round数を決め、固定設定の長$q$可否を行列診断 |
| `run_rpe_delta_round_schedule_validation.py` | 実行済み$\delta$をPFでscreeningし、round別$(r_m,K_m)$ scheduleを行列検証 |
| `run_rpe_delta_compiled_cost_validation.py` | 検証済み局所境界係数をround scheduleへ接続し、中央RTEブロックのcompiled-cost proxyを比較 |

## 長時間・複数条件のbatch runner

次のrunnerは、上記の検証を複数jobで実行・再開するためのもの。単独の数値だけで結論を
判断せず、対応する検証文書とmanifestを読む。

- `run_parallel_validation_batch.py`：共有サーバー向けtask manifest生成、dry-run、bounded実行、resume、status
- `run_rte_cost_data_batch.py`
- `run_rte_cost_followup_batch.py`
- `run_df_anchor_refinement_pipeline.py`
- `run_df_ld_window_cgs.py`
- `run_df_screening_anchor_cgs_h3_h14.py`
- `run_h5_df_cgs_gpu_slopes.py`
- `run_h9_ld5_df_cgs_ground_cache_slope_check.py`

## 診断・変換・可視化

| script | 用途 |
|---|---|
| `retire_archived_remote_branches.py prepare / tags / delete` | 固定済みの承認済みbranch整理計画を段階実行する。先に完全バックアップと保存tagを検証し、公開台帳とSHAが一致する旧branchだけを削除する。[引き継ぎ](../docs/research/branch_archive_20261102/HANDOFF.md)を読む |
| `check_validation_manifest.py` | manifestのschemaと参照パスを検査 |
| `check_partial_randomized_diagnostics.py` | partial-randomized計算の診断値を確認 |
| `analyze_df_ld_direction_trend.py` | $L_D$方向の傾向を解析 |
| `compare_df_error_budget_rules.py` | 誤差予算規則を比較 |
| `compare_df_error_budget_rules_from_summaries.py` | 保存済み要約から誤差予算規則を比較 |
| `cache_grouping_step_costs.py` | grouping step costをキャッシュ |
| `export_df_cgs_cost_table.py` | CGS cost表を書き出す |
| `plot_df_optimized_costs.py` | DF最適化costを可視化 |
| `plot_df_partial_grouping_cost_comparison.py` | partial grouping間のcostを比較 |
| `profile_h5_8th_cgs.py` | 旧高次PF経路のH5 profiling |

## 旧経路・現在の結論に直接使わないrunner

次は履歴・比較・再現のため残している。出力を現行結果として使う前に
[`../VALIDATION_STATUS.md`](../VALIDATION_STATUS.md)を確認する。

- `run_partial_randomized_pf.py`
- `run_df_screening_cost_minimization.py`
- `run_grouped_uwc_pf_qpe.py`
- `run_grouped_uwc_theta_sweep.py`
- `run_uwc_grouped_alpha_h2_h6.py`

特に旧DF screeningの入力表は基底状態不一致のため失効しており、UWC数値は参照raw artifactが
未登録である。runnerが存在することと、研究結果として利用可能であることを混同しない。

## runnerを追加するとき

新しい検証runnerは、可能なら次の同名セットを用意する。

```text
src/trotterlib/<validation_name>.py
scripts/run_<validation_name>.py
tests/test_<validation_name>.py
docs/<validation_name>.md
artifacts/<validation_name>/
```

結果を研究上の証拠へ加える場合は、`VALIDATION_STATUS.md`、研究概要、研究ノート、
`artifacts/validation_manifest.json`も更新する。

## 過去の研究SOURCEの保存

[G6 technical runner SOURCE](tracks/algorithm_codesign/g6_return_generator_audit.py)を元の内容で収録した。
[収録範囲と元snapshot](../docs/research/main_collection_20261103.md)を参照。元の一回実行・SOURCE/runtime binding・marker・STOPを継承し、今回の収録では実行していない。

## main集約の版差と原SOURCE（2026-11-03）

[索引の統合・SOURCEの版差・保存原版](../docs/research/main_collection_versions_20261103.md)から、同名ファイルの各公開版とmainの配置を確認できる。
過去のSOURCE・test・結果は元snapshotの条件で読む。科学実行と元の研究testの再実行は行っていない。

## P1・研究C SOURCEの組（2026-11-03）

[選定したSOURCEと依存版・検査範囲](../docs/integration/main_p1_c_price_cohorts_20261103.md)を参照する。P1は人工・mock検査79件PASS、研究Cはpassive importと静的互換を確認した。
共有coreの変更前版は保存済み。過去の科学SOURCE・入力・結果・契約・STOPは元snapshotを使う。

## サーバー照合からの成果収録（2026-11-03）

[収録ファイル・保存版と確認範囲](../docs/research/main_server_results_collection_20261103.md)から、過去の公開成果と元SOURCEを辿る。
既存mainの科学ファイルは上書きせず、研究test関連の原版は実行contextと分けて保存する。新科学計算は行っていない。

## ローカルSOURCE入口の収録（2026-11-03）

[AX-2A metadata-only writer](resource_applicability/prepare_track_a_ax2a.py)と[AX-2B metadata-only writer](resource_applicability/prepare_track_a_ax2b_preflight.py)の原版を追加した。[原本対応と未検証範囲](../docs/research/main_local_results_collection_20261103.md)を参照する。既存moduleの存在と構文だけを確認し、runner・研究test・科学計算は実行していない。


## 保存済み公開ファイルの固定commit照合

[`verify_archived_publication_bytes.py`](verify_archived_publication_bytes.py)は、E-R3準備版とB3 API preflightの
既存公開リストを使い、固定commitの文書・SOURCE・小さなmetadataのbytesを読み取り専用で確認する。
使い方・対象外ファイル・原検証との違いは[固定commit参照の案内](../docs/research/branch_reference_navigation_20261103.md#削除したbranchへ問い合わせない公開bytes確認)を参照する。
科学runnerや原結果の再解析は実行しない。

[Track D C7-1 q16](run_track_d_c7_1_q16.py)：[固定PLAN](../docs/research/track_d_c7_1_q16_20261107/PLAN.md)の16 fresh whole-path・raw PASS後最大64 P0 wrapperだけ。凍結C6aモデル/CX残差、既存高速化再利用、公開後mandatory STOP。通常testから分子実行しない。

[C7-2人工runner](run_track_d_c7_2_toy.py)／[結果projection](summarize_track_d_c7_2_toy.py)：[固定54case](../docs/research/track_d_c7_2_cx_structure_20261107/PLAN.md)だけを実行。実H4 input/イベントは読み込まず、旧研究runnerのmainを呼ばない。post/source/phase照合後STOP、q32実行なし。

[C7-3 q32明示runner](run_track_d_c7_3_q32.py)：[PLAN](../docs/research/track_d_c7_3_q32_20261107/PLAN.md)の8 fresh whole-path/cut16、raw PASS後最大32 P0。旧scheduler/compile/state-action再利用、構造feature/凍結モデル診断、通常testから分子実行しない。

[C7-3高速化completion](run_track_d_c7_3_accelerated.py)：旧raw8再利用、未着手P0/postを別taskで実行。旧SOURCE/STOPは不変、[承認済み切替PLAN](../docs/research/track_d_c7_3_q32_20261107/ACCELERATED_COMPLETION_PLAN.md)と引継ぎhashを固定して明示起動する。

[C7-3停止済み結果の収録](collect_track_d_c7_3_q32.py)／[scalar報告書](summarize_track_d_c7_3.py)：SOURCE94e94のSTOP後だけ、旧sampling/raw35bfdと新compile/post94e94の来歴・160 payload member hashを整理。保存check・統計の読取りのみ、回路/統計の再計算なし。

## Track D O5 cut：人工専用入口

`run_track_d_cut_artificial.py --output <新directory>`：事前固定2ケースのdescriptor選択→既存builder/checker→P0 full wrapper→STOP。旧H4 loaderやsamplingは呼ばない。実行済み結果は[報告](../docs/research/track_d_cut_artificial_20261108/REPORT.md)。

[O5 q4移送preflight STOP](../docs/research/track_d_cut_h4_q4_20261108/REPORT.md)：C6a保存event/QPY原本が未取得のため、既存runner再実行・新runner追加は行っていない。原本回収が先。

## O5 q4保存原本の限定接続

`run_track_d_cut_h4_select.py`：hash一致したq4_sample00だけから不変ruleで一回decisionを価格参照前に保存。`run_track_d_cut_h4_reuse.py`：中央cut選択時だけ、旧QPY/PASS/全7価格を照合して新compileなしでSTOP。[完了済み結果](../docs/research/track_d_cut_h4_q4_completion_20261108/REPORT.md)。再実行しない。
[C7-4保存再解析runner](run_track_d_c7_4.py)／[結果projection](summarize_track_d_c7_4.py)：保存88 pathのみの探索fit/CV/bootstrapと固定人工6系列/短P0 2本。新H4 sampling/build/compileなし。既存runのmain/guardを変更しない。

- `run_rpe_schedule_search.py` の `search_overrides.requested_widths` は両PR方式の要求幅を通常の準備・価格・V2 shot/Q3へ渡す。保存照合は `check_pr_requested_width_saved.py`。[SOURCEと起動方法](../docs/research/pr_requested_step_search_20261117/HANDOFF.md)。

- `summarize_rpe_q3_timing.py RUN --output FILE`：通常distributed runの配送・Q3 body・受領・探索採用をhost/attempt別に集計する。SOURCEと時計domainの条件は[HANDOFF](../docs/research/rpe_q3_timing_20261117/HANDOFF.md)。
- `rpe_pbs_settle_preparations.py` は同一PBS予約の版切り替えで、旧セッションの割当済みsignal・compile・auditの受領が滞ったときに使う。所有ノードで元のjob、attempt、REQUEST SHAを明示し、受領済み結果とメモリ保護による解放済み試行を確認する。`--execute` では通常の受理・公開・再発行の処理を使い、採用は後継に任せる。
- `summarize_rpe_q3_timing.py RUN --forecast` は、キューのQ3候補についてX/Yカウント表の総セル数と実行時間の概算を表示する。`--job-id JOB_ID` を指定すると個別候補を確認できる。同じ実行系・CPU枠の回収済み実測を参照し、近いセル数の実測をセル数の比で換算する。実測件数と参照した範囲を併記し、範囲外は外挿と表示する。時間はQ3の実行時間で、キュー待ちや準備時間を含まない。
- RomuTailの独立H2拡張探索は、候補の選択とQ3割当にこの時間推定を使う。同じ \(M\) では \(k\) の小さい候補を先にし、異なる \(M\) の先頭候補は予測時間で比較する。最短の予測から10%以内では小さい \(M\) を優先する。

Local0 absolute-kappa interval through the normal physical schedule entry (metadata-only acceptance): `docs/research/rpe_local0_absolute_kappa/README.md`.
- 分散Q3の自動割当・自動同時枠と計時：[HANDOFF](../docs/research/rpe_q3_auto_allocation/HANDOFF.md)。新run既定auto、保存runの上限保全。実H4起動0。

ローカル起点の簡易価格検証：`reconcile_rpe_price_validation_store.py` は既存ModelStoreを原要求・所有者ごと引き継ぐ。`prepare_romutail_controller_deployment.py` が全release/run共通storeを通常入口へ設定する。[配置・検収](../docs/research/h4_price_validation_local_controller_20261118/REPORT.md)。
# PBS計算先（2026-11-18）

通常探索は引き続き`run_rpe_schedule_search.py`。PBS割当はcontrollerが自動投入・回収し、
計算ノードで`run_rpe_pbs_worker.py`を実行する。管理ホストの`rpe_pbs_gateway.py`は
PBS照会と共有spoolの配送だけを担当する。`prepare_rpe_pbs_readiness.py`は固定SOURCEの不足Git object配置、
`prepare_rpe_pbs_release.py`は新しい固定releaseの設定作成、`check_rpe_pbs.py`は人工検収用。
実施範囲、開始・停止・再開、SOURCEとruntimeは[HANDOFF](../docs/research/rpe_pbs_worker_20261118/HANDOFF.md)。


### PBS管理型keeperの共通入口（2026-11-27）

通常の `rpe_pbs_gateway.py` は新規PBS予約を論理host別の常駐keeperから開始する。
`rpe_pbs_pilot.py` は物理予約とrun-scoped worker sessionの管理を共通で担当する。
`build_rpe_pbs_independent_gateway.py OUTPUT.pyz` は通常のrun-per-host管理型gatewayを
生成する。既存の意図的な共有物理pool用途だけ `--shared-pilot` を選ぶ。
新規予約前に `managed_capabilities` を照会し、旧gatewayでの直接worker起動を防止する。
worker版の更新は通常Stop/drainと所有・回収の照合後、通常Resumeで新sessionを接続する。
明示的な物理解放は通常のworker detachと別操作である。旧固定runへ遡及適用しない。
詳細は [分散探索の共通運用ルール](../docs/research/rpe_distributed_operations.md)。

### PBSだけで完結するRUNのファイル割当（2026-11-30）

新規PBS単独探索では `rpe_pbs_file_assignment.py` をRomuTail上で使用する。
既存の同一RUN・同一物理予約を新版へ切り替える場合は、`rpe_pbs_rollout.py` の計画表示と明示的な `--execute` を使用できる。必要なら `--stage-runtime` で固定版を構築・転送・配置し、その後のdrain・inventory・prepare・配送・適用を既存の入口でまとめる。
通常Prepareで固定したRUNを対象に、明示的な開始指示のもと `--prepare RUN --output PACKET
--remote-packet REPORT_DIRECTORY --remote-script GATEWAY.pyz --instruction ...` を実行する。
通常Startのpreflightと所有確認を経て、単一ノードならPBS全候補を1つの独立packageにまとめる。
複数ノードを明示した新規H-chain RUNでは、共通PLANの互いに素なpackageを各計算ノードが独立に取得する。
`ASSIGNMENT_PREPARED` はローカルの割当準備完了であり、計算開始ではない。

新規PLANの準備ワーカーは `--preparation-python` で共通のPython環境を指定できる。
信号・compile・auditがこのパスを使う。OpenBLASは準備ワーカーの設定に従う。
Q3ワーカーのPythonは `--q3-python` で計算ノード上の絶対パスを指定できる。

`prepare_hchain_exploratory_profile.py --early-signal-selection` は、新しいH2・H4・H6・H8の
固定PLANで、演算子を組み立てる前に信号計算方式を選ぶ。自動選択では、状態空間の次元、
係数行列の非ゼロ成分、反復規模とPLANのメモリ見積もりを共通の規則に入力する。
このオプションを使う場合は対応workerと組み合わせ、保存済みの固定入力で信号値とQ3判定を比較する。
`--preparation-openblas-core` で新規PLANの準備環境を固定できる。以前のH2のM/k探索から
新規PLANを作るときは、対象Mと保存済み候補のIDを保ち、共通のショット式を使う。
同じPBS資源を使う場合は `--pbs-operating-round` で既存の共通ROUNDから運用設定を引き継げる。
旧PBSのQ3を引き継ぐ場合は終了確認済みの試行の実ショット配分と固定入力を照合する。
新規の共通PBS PLANでは、候補順位を共通グリッドから算出する。位相をキャッシュする演算子は、
信号の計算前に不要なキーを除くことで、同じバッチ上限内で使う。
Q3の並列数は実測がないときは2を起点とし、以後はノード内の実測と割当資源から決める。

- 新しいkeeperは物理予約generationの `assignments/<session-token>` のファイルを処理する。
  `--remote-packet` はその `assignments` ディレクトリを指定する。
  `--publish PACKET` はSSH/SCPによる短時間の操作でpacketを公開し、Pythonは計算ノード内で動く。
- 既存固定keeperには、アップロード済みの新gateway zipappを呼ぶ `attach.pbs` を利用する。
  `--remote-packet` は専用packet保存ディレクトリ、`--remote-script` は新zipappの固定パスを指定し、
  `--publish PACKET --legacy-submit` で短時間の割当専用PBSジョブを投入する。既存物理予約は解放も再取得もしない。
  新規zipapp・必要runtime・入力は事前にファイル転送し、計算ノードで確認する。
- `--status PACKET` は保存済みの割当・開始・終了receiptを一度だけ取得し、
  `--stop PACKET` はSTOPを共有ファイルに配送する。いずれもログインノードでPythonを実行しない。
- 障害時に利用者が予約ごとの終了を明示した場合は、CodexがRomuTailから `--cancel-pbs-job PBS_JOB_ID --pbs-ssh-alias ALIAS --pbs-keeper-token TOKEN` を使う。対象の完全なPBSジョブIDと物理予約のtokenは、予約時の記録で照合する。
  PBSが示す所有者・ジョブ名・出力先を確認し、通常の `qdel` を対象の1件に送る。受付後も `PBS_EXIT_PENDING` の間は終了待ちで、`PBS_JOB_ENDED` が終了の確認を表す。応答が途切れた場合は `--pbs-job-status PBS_JOB_ID` に同じSSH別名と物理予約tokenを指定して照会する。
  予約を維持した停止には `--stop PACKET` を使う。PBSの終了確認後も、保存結果と未確定試行の照合は通常の回収・再開手順で行う。
- 複数ノードの直接inboxは `--remote-packet HOST=/absolute/assignments` をhostごとに指定する。
  共通upload先への `--legacy-submit` も利用できる。集約packetを指定した `--publish`・`--status`・`--stop` は全sessionを対象とする。
- 全sessionの終了後、割当済み計算ノード上で `--ended-inventory REMOTE_PLAN --session HOST=TOKEN ... --output INVENTORY` を実行し、RomuTailに明示的に転送したinventoryを用いて `--collect-reports PACKET --inventory-file INVENTORY` で保存済み集計を統合できる。
  未確定試行やexport遅れがあっても保存済み集計は `REPORTS_PARTIAL` で回収できる。raw結果の検証・採用は別に行う。集計のみでは終了・回収済みのRUN記録を作らない。
  終了receiptだけで科学結果の回収・所有解除を完了扱いにしない。

通常のログインgateway・定期回収はこの方式に使用しない。旧keeperとの互換制御ジョブの
実スケジューラ受付と結果の差分回収は別途実機確認する。人工試験は科学実行を含まない。

## H2のDF最適化

[H2の共通探索入口](h2_df/README.md) は保存DF3を読み、H-chain共通の方式別最適化器に候補・信号・RZ単価を渡す。

H4の共通探索用PLANで適応κを使う場合は、`prepare_h4_raw_signal_plan.py --prefix-inputs` に、各PR-DF接頭辞の固定 `configuration` Git参照を渡す。追加のテール係数原本を使う接頭辞には `tail_descriptor` のGit参照も指定する。元PLANの `adaptive_kappa_mapper` と保存λを照合してから `PLAN.json` と `H4_SIGNAL_REQUESTS.json` を出力する。通常の受付には、この索引と原本のコンテキスト・スナップショット・受領記録・対応workerを固定設定に含める。

`maintain_rpe_run_lifecycle.py` は独立PBS探索のRUNの終了状態を記録し（`RUN_END.json`）、閉じたRUNの確定済みデータを既存の終了part用ツールで可逆圧縮・パックする。置き換えられた試行（`SUPERSEDED`）の未転送の証跡は、記録を残してから削除する。整理が終わったRUNは封印し（`RUN_SEAL/`：全ファイルの一覧とSHA-256、整理の前後の容量）、容量計測はその小計を再利用する。割当内の保守スレッドが自動で呼ぶほか、`status`（読むだけ）、`hold`・`release`、計算ノードでの `record`・`waive-hold`・`pass`（`--run` で1つのRUNに限る）を持つ。区分と安全条件は [RUN保存データの管理](../docs/research/rpe_storage_lifecycle.md)。

`compact_rpe_pbs_delivery_cache.py` は終了済み独立PBS partの未参照配送bundleの圧縮用。既定は対象一覧のみ、`--apply` では所有・終了・QUEUE/readiness・SHAを照合し可逆archiveの復元を確認した分だけ整理する。原REQUEST・結果を変更しない。計算ノードでのみ実行し、元bundleの復元には `archive_rpe_preparation_inputs.py --restore-cache` を使用する。 共通のarchive実装（`rpe_delivery_archive.py`・`rpe_pbs_delivery_retention.py`）はPBS計算ノードの容量保守からも使用する。稼働中の分子共有CASでは未確定・QUEUED・受理済み出力・他packageの参照を保護し、古い終端入力のみに限定する。

The H-chain decision replay accepts optional `--price-inputs FILE --ledger-dir DIR` for an offline SHADOW comparison. The input adds physical cases, verified price evidence and optional external P4 receipts to the existing snapshot. Each phase reads the same physical-axis intervals.
