# H-chain RPE 最適化の実装と本番設定

**未配備の変更（親 `f037782242f`）**　H4 の固定格子で受理済みの終端下限を使い、全配分が不合格の構成を κ 選択と価格待ちに反映する。
行 15・23・36 に関係する。全敗の利用者しかいない同じ R の経路は新規発行を見合わせる。割り当て済みの仕事と他の利用者がいる経路は残す。
下の配備記録は変更前のもの。

**2026-12-15 16:13:38〜16:13:40 JST** に H4・H6・H8 の各配置から設定と status を読み取った。
基準は `codex/rpe-minimal-runner-20261214` の本表と同じ commit（親 `f9d2a8a0f5e`、以下「合格先行版」）。H4 は合格先行版、H6・H8 は
`d5978797992`。公開共通版は `0cceeaa9d212`。配置先と版番号は [§5](#5-分子ごとの本番の版) に示す。
同日 16:34 JST に H8 へ実行係を 1 台追加した。行 23・24・34・42・44 と §3・§5 は追加後の構成を示す。
合格先行版は行 15・23 と §5 に反映。方式・公式別版（f9d2a8a0f5e）は H4 の行 09・10・12・15・16・19・20・22・23・35 と §5 に反映。
同日夜の H4 の κ 較正版（3f0771bf5bf）は行 15・16・26・29、§3〜5 に反映。通常順への復帰は行 23・24・26・29 と §5 に反映。夕方の充填版（292c548fa06）は行 16・21・23・24・26・28〜31・39 と §5 に反映。status の値は冒頭の取得時点（H4 は 5f86c8c0cfa）のもの。

3 分子とも固定グリッドと相対 5% の適応 κ を使う。**同じ R の較正、独立判定、絞り込み後の P4 は H4 だけ**。
H6・H8 は直接 P4 の転用を許可しているが、供給する判定方針がない。H2 は別系列で、既存記録だけを参照した。

[運用手順](rpe_minimal_runner.md) ・ [実装の系列](#1-実装の系列) ・ [機能](#2-機能) ・ [外したもの](#3-意図して外したもの) ・ [未対応と未決定](#4-未対応と未決定)

## 1. 実装の系列

ブランチ名の先頭は特記がなければ `codex/`。先端は文書作成前の値。対応する作業ツリーは原則 `.worktrees/` 下の同名ディレクトリ。
参照専用の系列を含む。固定版の commit は、各ブランチの先端が動いても変わらない。

|ブランチ・作業ツリー|先端または固定 commit|役割|今の扱い・根拠|
|---|---|---|---|
|rpe-minimal-runner-20261214|合格先行版|計画係、実行係、keeper、選択器の接続と同じ R の較正|3 分子の本番系列。配備差は §5|
|rpe-minimal-baseline-20261214（detached）|7965e69443b|最小構成の分岐元|比較用|
|rpe-common-hchain-fleet-20261126|公開 0cceeaa9d212、手元 770d514bfb8|旧 PBS fleet、準備・価格・Q3 の固定版の系譜|旧 runner はこの 3 RUN で引退。公開版は参照用。手元の値は整理記録|
|compile-count-common-20261214（detached）|0cceeaa9d212|共通先端の計数統合を確認する作業ツリー|参照用|
|kappa-relative-20261213|2bb74026414|相対許容幅による残りの分割の見積もり|選択器の前身|
|kappa-5pct-h468-20261213|48a300973ce|再開・選択・再生の相対規則 v1|最小構成が規則を継承。`rpe_hchain_adaptive_scope.py`|
|kappa-late-price-reassess-20261213|7288162b7a6|後着価格による既存系列の再判定|旧系の参照。最小構成の接続は 5acb4ee331b|
|kappa-price-deferral-20261214|9abae98e52c|PR_DF の手法・M 別の価格による先送り|bfac6287239 に cherry-pick。判定本体を維持し、既存の配分分類と両立。5acb4ee331b で advance・run・finalists に接続〔接続〕|
|h4-model-exclusion-20261215|ce0d696be7b|モデルの幅と非正予測の調査用。先端は調査の基点|保存資料の参照用。独立の配備なし〔モデル〕|
|rpe-minimal-runner-20261214 の価格モデル履歴|98bf86e4698、7f315a856c2|同じ R の q 外挿の比較、時刻の照合、例外の局所化|比較入口は本番無効。外挿関数は再利用|
|同ブランチの本番較正履歴|c4b4a8cef70、5a502e127ba|直接価格優先、同じ R の較正、順序と幅の第 2 版|H4 の固定 adapter と表〔同R・順序〕|
|compile-count-merge-20261214|4d10ea505e2|回路走査をまとめた計数の比較|参照用。実行時は以下の固定版|
|compile-count-h4-prep-20261214|408c7f36885|H4 の通常 compile・audit の準備|固定参照。対象較正の compile だけ別 adapter|
|compile-count-h4-provider-20261214|4d5a78332cc|H4 価格 provider|固定参照。RUN.price_source.commit|
|compile-count-h6-provider-20261214|71a13a3471d|H6・H8 の外側の価格 provider|固定参照。両 RUN の price_source.commit|
|compile-count-h8-science-20261214|34cc05534dd|H8 の計数統合の科学側|固定構成の由来〔接続〕|
|compile-count-h68-payload-20261214|aa02adf76ee|H6・H8 の内側の payload|固定構成の由来〔接続〕。内側の実体は今回未確認|
|h2-shadow-determination-20261211|5ea59af5e87|旧 H2 の SHADOW 判定|記録のみ。旧予約は解放済み〔H2〕|
|h2-inconclusive-resolution-20261211|169c0f5bd9c|H2 の未確定判定の扱い|整理記録上の参照系列。現在の使用は未確認|
|h2-phase2-full-truncated-20261211|4040a439fcf|H2 の FULL・TRUNCATED の判定候補|記録のみ。候補と稼働実績を区別〔H2〕|

### RUN が固定する計算入口

`RUN.json` の `science_root`、`views`、`preparation_profile.preparation_profiles[]` を照合した。
工程欄の矢印は `source_commit` から `profile.preparation_adapter_manifest.commit` への対応。
括弧内は `profile.task_cpu_count`。計画係の予約コア数とは別に指定する。

|固定対象・ファイル|H4|H6|H8|
|---|---|---|---|
|PLAN（fixed_plan_sha256 の先頭）|84fc80698e42|831d46c41932|6226651f6109|
|Q3（science_root 下の scripts/rpe_hchain_q3.py）|4339868f4d|f726e81c4a|f726e81c4a|
|views の commit|23160cc876、27e70efe53、bd42dd1e95、cbc471c913|cbc471c913|cbc471c913|
|signal|4339868f4d → ae7e99d3a58 (2)|9aa6d186b45 → 9b1bcd459c3 (2)|9aa6d186b45 → 4060f72c24e (2)|
|compile・audit|4d5a78332cc → 408c7f36885 (2)|71a13a3471d → 9b1bcd459c3 (2)|71a13a3471d → 5aae39bb921 (2)|
|control.samer_price.adapter の compile 上書き|c4b4a8cef70|なし|なし|
|determination|4339868f4d → a5c4d8a9f5d (1)|工程なし|工程なし|
|preparation_root の末尾|minimal-runner-loop-20261214/h4-prep|node-only-common-9b1bcd459c-h68|node-only-common-5aae39bb92-h68|

## 2. 機能

**表の読み方**　「収録」は最小構成の基準版に実装があるかを示す。分子欄の「有」は設定と配備コードがその経路を使えることを表す。
条件付きの処理が実際に起きたかは status にある範囲で併記した。値の 0 は読み取り時の表示で、全期間の非発動を意味しない。
日付は 2026 年 JST。判断の記録がない機構は導入日を示す。

|略記|ファイル・値|
|---|---|
|R、O、C、S|各配置の `run/RUN.json`、`run/OPS.json`、`control/standalone.json`、`run/status.json`|
|A、B|C.code の版 A＝合格先行版、B＝d5978797992。独立の設定鍵がない処理はこの値で区別|
|K、T、J|R.kappa_price_screen、S.kappa_price_screen、C.samer_price。C に J がない場合は R の samer_price も確認|
|実装欄|短名 `planner` 等は `src/trottertracks/rpe_minimal_<短名>.py`。ほかの Python ファイルは同じディレクトリ、または明記した scripts 配下。commit は導入・接続・該当修正の版|

### 2.1 Q3 と κ、価格の先送り

|機能|実装・commit|収録|H4|H6|H8|決定日・理由|備考|
|---|---|---|---|---|---|---|---|
|01 固定グリッドの Q3|selector・loop 0e6435fffae、71adb4459c0|有|有 R.fixed_plan_sha256=84fc…、S.q3_last_hour=0|有 R.fixed_plan_sha256=831d…、同4369|有 R.fixed_plan_sha256=6226…、同4067|12/14 固定 PLAN 順を維持|H4 の格子は既報で消化済み〔判断〕|
|02 終端の床で対象外を区別|loop・wave 0154d6effdc|有|有 A、R.seed_floor_snapshot なし|有 B、同 final/snapshot/plan/events.jsonl|有 B、同 snapshot/plan/events.jsonl|12/15 対象外を点待ちに戻さない|未着手種の外部の床は H6・H8 のみ|
|03 相対 5% κ|rpe_hchain_adaptive_scope.py 48a300973ce、loop 71adb4459c0|有|有 R.kappa_rule v1、relative_percent=5|有 v1、5|有 v1、5|12/13〜14 過剰な細分化を抑える|費用差の保証には使わない〔判断〕|
|04 適応 κ の波と後着価格|loop・selector 5acb4ee331b、0154d6effdc|有|有 S.wave=77|有 S.wave=6|有 S.wave=18|12/14〜15 価格到着後に元の選択を再評価|独立判定を通常 κ の入力に混ぜない。表示は波番号|
|05 追加 κ 点の信号を先行|loop.signal_wave 5a06643de5f|有|有 A、追加信号だけ [0, …]|無 B、従来順位|無 B、従来順位|12/15 較正待ちで次点を塞がない|発行実績は今回未確認。D14 は既報の模擬確認|
|06 PR_DF の層許可|screen・rpe_kappa_price_screen.py bfac6287239、5acb4ee331b|有|有 K.layers=30 層|有 57 層|有 84 層|12/14 許可層に限定|層は分子・公式・prefix・K の組|
|07 直接 P4 の下限転用|rpe_kappa_price_screen.py bfac6287239|有|許可 K.layers=30、S.samer_price.cells.direct=415|許可 57、T.points=0|許可 84、T.points=0|12/14 既存価格を生かす|近い小 R の下限に 0.99 を一度だけ適用。direct 数は転用回数を表さない|
|08 モデル区間の許可|samer・rpe_h4_q_extrapolation.py c4b4a8cef70、5a502e127ba|有|有 K.model_layers=[]、J により実効26層〔監査B〕|無 []、J なし|無 []、J なし|12/15 検証範囲だけ幅を使う|表と許可層の積集合。各セルでさらに範囲を照合|
|09 L > U の後回し|rpe_kappa_price_screen.py・rpe_scaled_shots.py bfac6287239|有|有 T.points=91、spans=0、allocations=0|許可、T.points=0、区間なし|許可、T.points=0、区間なし|12/15 H4 は方式・公式別に全 M で首位の上限を比較|等値は残す。推定での先送りは可逆、厳密除外にはしない|
|10 CLOSED_BY_PRICE_RULE|rpe_hchain_adaptive_scope.py・screen bfac6287239、5acb4ee331b|有|有 T.closed=79、families.CLOSED_BY_PRICE_RULE=79|許可、T.closed=0|許可、T.closed=0|12/14 価格で閉じた系列を区別|確定首位の宣言とは別。T.pending_p4 は全分子 0|
|11 波ごとの価格の写し|loop・screen 5acb4ee331b、6392f058cc5|有|有 A、K.layers=30|有 B、57|有 B、84|12/14〜15 到着順の影響と再構築を抑える|波の境目・価格や首位の変化で再構成。投影は次の入力や索引へ保存しない|

### 2.2 価格の較正と独立判定

|機能|実装・commit|収録|H4|H6|H8|決定日・理由|備考|
|---|---|---|---|---|---|---|---|
|12 探索用の価格|loop.price_wave 0e6435fffae、c4b4a8cef70|有|PR_DF は J.name=h4_q_extrapolation_v1|通常経路 B、J なし|通常経路 B、J なし|12/14〜15 利用できる価格から先に進む|H4 は推定上位・比較相手を方式・公式で選ぶ。H6・H8 は従来の探索用コスト。独立 P4 の代用にはしない|
|13 同じ R の q 外挿|samer・rpe_h4_q_extrapolation.py c4b4a8cef70|有|有 J、S.samer_price.cells は点1370、区間630|無 J なし|無 J なし|12/15 基本モデルによる代用を終了|独立 P4・直接価格を優先。公式・L_D・実刻み・R を合わせ、q=1,2,4 に 8,8,24 経路。非正は保留|
|14 幅の表 v2|scripts/rpe_minimal_h4_samer_layers.json 5a502e127ba|有|有 J.validation_version と S.samer_price.version が §5 で一致|無 J なし|無 J なし|12/15 検証済みの大 R を追加|m5_best、L_D=1〜3、R=614〜1387、q=5〜16、表の実刻み内に ±4%。幅なしは順位用の点だけ〔順序〕|
|15 合格済みを先行し、次に小さい M を優先|samer.historical_costs・priority 5a502e127ba、κ 較正版|有|有 A＋J、S.samer_price.waiting=2350|無 J なし|無 J なし|12/15 旧上位の再比較を早める|合格済みの不足経路は合格の利用先の最小 M、次に通常の順位。通常は代表の M が先頭。帯内は引継ぎ PASS の旧最安で系列順を固定。系列内は小さい κ を先にして同じ κ なら従来順。共有経路の代表と系列間の順位枠を維持。446 は旧対象数|
|16 較正の要求作成と再訪|samer.fill・update・reconsider d5978797992、κ 較正版|有|有 J、S.samer_price.missing_paths=108189|無 J なし|無 J なし|12/15 例外で必要な組を失わない|offer 例外は次周に同順位で再訪。入力を読めなければ旧要求を保ち価格判定から外す〔メモリ〕|
|17 計数の一括走査|§1 の price_source と各固定 provider 4d5a78332cc、71a13a3471d|固定入口|有 R.price_source.commit=4d5a78332cc|有 71a13a3471d|有 71a13a3471d|12/14 compile・audit の重複走査を削減|固定入口への接続を確認。プロセス内の実行は未確認〔接続〕|
|18 TERMINAL|wave.screen・loop 0e6435fffae、ce0d696be7b|有|有 R.screen_files.TERMINAL、T.requests.TERMINAL=1403|無 R.screen_files=null|無 同 null|12/14 未確定の終端を判定|要求候補数。実行中の件数とは異なる|
|19 STRICT_CLOSURE|wave.screen・rpe_phase1_screening.py 0e6435fffae、5f86c8c0cfa|有|有 R.screen_files.STRICT_CLOSURE、T.requests.STRICT_CLOSURE=2|無 同 null|無 同 null|12/14〜15 閉包を別に確認|D9 の後続候補を含む|
|20 PRICE（直接 P4）|wave.price_cohorts・loop d2d4077b6d1|有|条件付 R.screen_files.PRICE 有、T.requests に PRICE なし|無 同 null|無 同 null|12/15 第1フェーズの絞り込み後に測る|H4 は方式・公式ごとに全 M の格子・入力・価格待ち等が解消し対象 κ 系列が閉じてから。既走分は維持。首位変更時は再選択〔P4〕|
|21 判定枠 28 / 96|planner.phase1_cpu_wait・loop.fill_checks d2d4077b6d1|有|有 A、記録時 T.phase1_cpu_wait=true、check_slots=28|無 R.screen_files=null、T に枠なし|無 同 null、枠なし|12/15 第1フェーズが CPU を待つ間だけ 3/10|96 CPU の場合、待ちなしは96件。メモリだけの待ち、判定自身、先読みは対象外。実行枠の保証なし|
|22 D9 の価格候補の置換|loop・rpe_phase1_screening.py 5f86c8c0cfa|有|有 A、T.requests.STRICT_CLOSURE=2|未配備 B、判定無|未配備 B、判定無|12/15 閉包の脱落を防ぐ|置換は PRICE だけ。対象外の PRICE で後続候補を打ち切らない〔再発行〕|

### 2.3 割り振り・資源・計画係の再利用

|機能|実装・commit|収録|H4|H6|H8|決定日・理由|備考|
|---|---|---|---|---|---|---|---|
|23 優先順と空きへの割当|planner・worker 55cd9b689a7、loop 5a06643de5f|有|有 A、O.nodes.cpucluster017.cpu=96|有 B、006 は96|有 B、019・041 各96。019 の計画係が両方へ割当|12/14〜15 小さい順位を先にする|priority 辞書順、同順位は見積秒の長い順、次にキー。同じ R は行15の先行分の後に M 昇順で大きい M も空きに割当。Q3 は保存順位、未設定は 0。判定は M 上限+1、先読みは最後。H4 の追加信号は行05|
|24 受け箱への先積み|planner 55cd9b689a7、6392f058cc5|有|有 O.ahead_seconds=900|有 1800|有 各ノード 1800 秒。受け箱と受信通番はノード別|12/14〜15 計画係が止まる間も供給|CPU 秒換算。起動時刻の保証なし。受信済み通番で二重計上を抑える。H4 は下記の修正を適用|
|25 候補の先読み|selector・planner e8a885ea8f5、55cd9b689a7|有|有 O.prefetch=true、S.prefetch.issued=0|有 true、0|有 true、0|12/14 通常要求で埋まらない空きを使う|不足判定は1800秒。通常順で採用、不要なら撤回。used は昇格・採用の両方で増え得る|
|26 同じ R の要求作成の窓|samer.fill・fill_gaps c4b4a8cef70、κ 較正版|有|有 J、O.ahead_seconds=900|無 J なし|無 J なし|12/15 必要分だけ組み立てる|各項を切上げ、96/予約CPU ＋ 96×900/(種類別秒×予約CPU)。窓の外から残りに収まる分だけ追加。全ノードの上限を超える分は窓に入れず S.samer_price.memory_held、memory_hold_reason に記録し毎周再判定|
|27 予約の初期値|planner 55cd9b689a7、d5978797992|有|有 O.default=1 CPU・8 GiB・60秒、R.samples=700件|有 同値、samples なし|有 同値、samples なし|12/14〜15 未学習の仕事を開始|全 O.resources で compile・audit は各2 CPU。実効値を学習後はそちらを優先|
|28 プロセス木のメモリ|worker・planner d5978797992|有|有 A、O.margin=1.25|有 B、1.25|有 B、1.25|12/15 子孫を含む消費を反映|準備の peak_tree_bytes、欠損時 peak_bytes。種類別直近4096標本の p95×margin。H4 の同じ R は待機中だけ同番号で予約更新|
|29 価格の大きさ比例|planner.estimates・store.price_units d5978797992|有|有 A、R.molecule=H4、専用初期値あり|条件付 B、H6、専用初期値なし|条件付 B、H8、専用初期値なし|12/15 大回路の過小予約を緩和|1万単位以上で bytes/単位の p95 を学習。種類別と比例値の大きい方。H4 の同じ R の compile は下記の形別を優先。H6・H8 の学習成立は未確認|
|30 H4 のメモリ初期値|planner.H4_PRICE_SEED d5978797992|有|有 R.molecule=H4、O.margin=1.25|無 H6|無 H8|12/15 009・017 の既存標本で補う|余裕前の bytes と bytes/単位は compile 6390366208・434648.419、audit 20227342336・683595.838。上限値ではない。形別は rpe_minimal_h4_compile_peaks.json と索引を使う|
|31 実効 CPU と 0.1 単位の切上げ|planner.estimates d0934f77dca、5f86c8c0cfa|有|有 A、O.effective_cores=true、時間平均|有 B、true、個別比 p95|有 B、true、個別比 p95|12/15 短時間の突出を抑える変更は H4 のみ|A は CPU 秒合計÷経過秒合計。両版とも最低1。S.effective_cores は H4 compile=1.4、H6・H8 PR_DF=1。H4 の大きい同じ R は例外で 1 CPU|
|32 秒数と期限表示|planner・worker 55cd9b689a7、samer c4b4a8cef70|有|有 O.margin=1.25、factor=5、grace=120|有 同値|有 同値|12/14〜15 長い仕事の見積もり|種類別 p95×margin。大きい価格の個別指定は max(60,15+0.05×単位数) 秒が優先。O.price_seconds_per_unit 省略。超過だけでは止めない|
|33 Q3 の DP 並列数|worker d5978797992|有|有 A、R.science_root=4339868f4d|有 B、f726e81c4a|有 B、f726e81c4a|12/15 予約の小数と実行数を分離|固定入口に整数 dp_workers=1。旧版も起動時には整数化していた〔メモリ〕|
|34 起動時の空き判定|worker 55cd9b689a7、6c8d9e071f2|有|有 O.nodes.cpucluster017.memory=340 GiB|有 006 同値|有 019・041 各340 GiB|12/14 収まる仕事だけを起動|予約残と MemAvailable の小さい方。全 O で end、disk_reserve、disk_per_task 未指定。D12 参照|
|35 価格依存と変更系列の再利用|loop・selector 6392f058cc5|有|部分 A、J 有、判定有、部分選択は無|有〔周回〕 B、R.screen_files=null、T.points=0|有〔周回〕 B、同 null、0|12/15 全系列の選び直しを減らす|配備中の B は変更系列と首位変化時の同 M を更新。A の差分処理では同じ組を更新。初回・波追加は全体〔周回〕|
|36 上端の厳密数の再利用|loop.terminal_bounds 5a06643de5f|有|有 A、R.screen_files.TERMINAL 有|未配備 B、判定無|未配備 B、判定無|12/15 巨大な分数の再変換を減らす|TERMINAL が必要とした受理済み Q3 の上端だけ。計画係内でキー別に保持|

行23の準備順は `scripts/run_rpe_hchain_round.py` の `dispatch_preparation_order` に従う。
同じ帯では信号の種別値が0、64単位以下の価格が1、それより大きい価格が2。
同じ R の昇格分には行15の順位が先に付く。Q3 は保存した構成別順位を使い、走行中の仕事は取り上げない。

**行 15**　同じ R の不足経路を使う構成に Q3 格子の合格があれば、通常の priority の前に 1 と合格先の最小 M を付ける。S.samer_price.passed_paths と passed_order_seconds に件数と時間を表示。共有代表、予約、先積み、空き埋め、保留、信号と Q3 の順位を維持〔合格先行〕。

**行 15・16・26**　H4 は同じ R の全依存構成がそれぞれの方式・公式で推定 L > U のときだけ要求を後回しにする。
格子上の合格・未確定配分を残し、価格か首位の変化で再判定。U 不在、例外、比較不能時は残す。
S.samer_price.price_deferred と price_defer_reason を参照。受け箱では同番号のまま起動対象から外し、再開可能。走行分は維持。
旧価格は同一帯の順位専用。後回しは除外の証明には使わない〔方式・公式〕。
S.leaders は Full PF、B0I、PR_DF（prefix ≥ 1）、RTE（prefix 0）と 2nd、4th、4th(m5_best) の組ごとの合格点の推定最安。
T.upper_by_group は厳密な閉包と価格幅がそろった組だけ。格子・較正・P4 に同じ組を使い、κ 系列の鍵は従来どおり。
S.samer_price.waiting_by_m は走行中と後回しを除いた経路数で、メモリ保留を含む。

**行 23・24**　H4 は 074773b03a5 を含む。先積み時間には全件を含め、現在の空きからは実行係の順で
CPU とメモリの両方に収まる分だけを引く。判定の優先順位を維持。較正は行 15 に従う。H6・H8 は従来どおり。

**行 28〜31**　充填版の `rpe_minimal_memory.CompileMemory` は method・公式・prefix ごとに
単位数を 2 倍刻みに分け、木の最大ピークを使う。最大実測を超えたら比例で延ばす。余裕 1.25 倍と種類別下限は維持。
並列見積もりが 68 GiB を超えると 1 CPU で X、Y の順に変換。初期は並列見積もりの 60% と種類別下限の大きい方で、その後は別に学ぶ。
形の実測なし（下記の 1 経路を除く）、または同じ形で停滞処理外の signal 9 が成功を挟まず 2 回なら従来式。行 39 の再予約下限を常に維持。

**行 23・24・26・29 の通常順への復帰**　H4 の既存経路 `7be3503557b32eb708f6-0`（4th・prefix 0）を通常の較正順に戻した。
帯 8 先頭への昇格、メモリ先取り、先積み上限の例外を廃止。後ろからの空き埋めにも使わない。
順位は S.samer_price.serial_path_priority。割り当てるときは 1 CPU・逐次変換の予約を維持する。
4th(m5_best)・prefix 0 の最大実測から比例で伸ばし、余裕 1.25 倍を維持。以後は大きな逐次変換に同じ形の逐次実測を使う。

### 2.4 失敗・起動・表示

ここでいう signal 失敗は準備プロセスの終了シグナルを指す。行05の「信号」は κ 点の計算入力を指す。

|機能|実装・commit|収録|H4|H6|H8|決定日・理由|備考|
|---|---|---|---|---|---|---|---|
|37 通常失敗と受付拒否|planner・worker 6c8d9e071f2|有|有 R.max_assignments=2|有 2|有 2|12/14 資源不足だけで打ち切らない|実行失敗を数え、受付拒否や撤回は除外。signal なしの受理済み科学的失敗は確定を維持|
|38 準備の signal 失敗を再発行|worker・planner d5978797992、5f86c8c0cfa|有|有 A、回数に含めない|有 B、回数に含む|有 B、回数に含む|12/15 一時的な異常終了で経路を塞がない|PREPARATION_FAILED かつ正の signal。H6・H8 へ後続2版を配備しない判断〔判断・再発行〕|
|39 再予約のメモリと打切り|planner.raise_memory・exhausted 5f86c8c0cfa|有|有 A、O.nodes の上限340 GiB|旧式 B、O.margin=1.25|旧式 B、同1.25|12/15 前回値のまま繰り返さない|A の形別見積もりにも適用。A は max(前回予約,木の peak)×1.25 以上に切上げ。全ノードに収まらなければ signal retry memory exceeds node。B は前回予約と peak×margin と見積もりの最大|
|40 旧版の .signal と起動時復元|store.legacy_failure・planner d5978797992、5f86c8c0cfa|有|有 A、旧失敗も回数外|旧式 B、回数に含む|旧式 B、回数に含む|12/15 元キーと要求を維持|索引の旧行と受け箱から復元。旧009の2件の退避は既報。今回の変更なし|
|41 止まった準備の自動停止|worker.sleeping_provider 5a06643de5f|有|有 A、C.state=running、S.stall_killed=0|無 B、欄なし|無 B、欄なし|12/15 子の消失後に残る待ちを解く|約30秒ごと。同じ木が10分以上全標本 S、合計1 CPU秒以下で再照合。包みと Q3 は対象外。D・読取失敗・木の交代・60秒超の間隔で取り直す|
|42 予約を保つ keeper|scripts/rpe_minimal_keeper.py・rpe_minimal_owner.pbs 55cd9b689a7、d0934f77dca|有|有 C.planner=cpucluster017、running|有 cpucluster006、running|有 019 は計画係と実行係、041 は実行係のみ|12/14 予約と RUN の切替を分離|O.nodes は H4・H6 各1台、H8 は2台。各予約の keeper は同じ RUN の C.planner に従う。版更新で keeper は交代しない|
|43 同一 RUN の版更新|scripts/run_rpe_minimal.py・keeper 55cd9b689a7、d0934f77dca|有|有 C.version=1797315133|有 1797307996|有 1797307996|12/14 実行中の包みを維持|新しい固定版を別置きし C.code・version を同時更新。旧版を保持。実行係が引き継ぎ、OPS と科学入口は別管理〔運用〕|
|44 単独予約の再投入と実行係の追加|scripts/standalone-v2.pbs d5978797992、scripts/standalone-worker-v1.pbs 80aa4c87ceb|単独用は基準版、追加用は別置き|単独用を配置|単独用を配置|041 で追加用を使用〔2台目〕|12/15 現行の版を維持|単独用は O.nodes が1台のときの再投入専用で、ホスト名と C.planner・state を更新。2台のまま使用不可。追加用は O と C を読み取るだけ|
|45 先着結果の公開・復元|store・worker・import 55cd9b689a7、e8a885ea8f5|有|有 A、S.differences=[]|有 B、同 []|有 B、同 []|12/14 重複しても上書きしない|科学キー、ロック、確定時ハッシュ、追記索引、plan/events.jsonl を使用。差異検出の限界は D8|
|46 ノード内作業と引継ぎ|local・worker・keeper 55cd9b689a7、0e6435fffae|有|有 A、C.run は §5|有 B、同左|有 B、同左|12/14 共有領域の細かい書込みを減らす|仕事ごとの私有入力と実行中の印。C.local_code は全て省略。実際のローカルパス・複写は未確認|
|47 失敗・再発行の表示|planner d5978797992、5f86c8c0cfa|有|S.signal_waiting_count=22、signal_reissued=0|S.signal_waiting=[]、再発行0、総数欄なし|同 []、0、総数欄なし|12/15 候補と発行を分ける|signal_waiting は要求作成済み・未割当で再発行可能な先頭10キー。A の count はその全数。再発行は受け箱に出した件数|
|48 上限到達・理由|planner d5978797992、5f86c8c0cfa|有|S.exhausted_count=0、exhausted_reasons={}|同0、{}|同0、{}|12/15 打切り理由を残す|exhausted と理由は先頭10キー。preparation_failures は現 RUN の種類・phase・signal 有無別上位20組|
|49 遅延と無応答|planner・worker 55cd9b689a7、6c8d9e071f2|有|S.overdue={}、stalled=[]|同 {}、[]|同 {}、[]|12/14 長時間処理と無応答を区別|前者は期限超過の表示。後者は通番が600秒進まないノード。行41とは別|
|50 計画係の状態|planner 55cd9b689a7、d5978797992|有|S.idle_cpu=0.8、issue_count=0|同0、0|同0、0|12/14〜15 予約残と未解決の問題を表示|idle_cpu はノード別の予約残。wait_seconds は未割当で見た最長待ち、再起動で消える。issues は対応処理の成功時に解消|
|51 受理・割当・再発行|planner 55cd9b689a7、6392f058cc5|有|S.assigned=718、reissued=333|同1094、0|同544、0|12/14〜15 進捗を区別|assigned は実行中に限らない。reissued は発行通数と異なるキー数の差。q3_last_hour は受理した本体の ended 基準で時計差あり|
|52 比較用 shadow|rpe_h4_q_extrapolation.py・planner 98bf86e4698|比較用|無 R.price_rule なし|無 同なし|無 同なし|12/14 本番判断から分離|J の本番較正とは別。D19|
|53 再生・未使用の戻り値|selector・wave・loop 55cd9b689a7、e8a885ea8f5、0e6435fffae、5acb4ee331b|一部|A、R.screen_files 有、groups を計算|B、同 null、groups なし|B、同 null、groups なし|12/14〜15 比較・試験用の経路を残す|D19。replay、wave 内の aliases・frontier、self.eligible、self.groups の該当出力は本番判断に使わない。適応探索自体の aliases は使用|

## 3. 意図して外したもの

設計の §2・§10・§18 と監査 C の判断に、12/15 の変更を反映した。現行の科学キー、所有・ロック、確定時のハッシュ、公開後の不変性は残す。

|外したもの|理由・残る処理|扱い・根拠|
|---|---|---|
|旧プロセス消滅までの待ち、更新時の一律停止|長い待ちで後続が止まる。走行中の包みを引き継ぐ|復活不要、設計 §2・18|
|重複 HOLD、conflicts、旧重複の値比較|先着を使う。現 RUN の競合時は差異だけ記録|復活不要、設計 §18。D8 は別|
|引継ぎ・再開の全件再照合、初回使用時の要求照合、抜取り照合|確定時に確認済み。旧台帳を平らに取り込む|復活不要、設計 §2・18|
|attempt・session・release・見届け・旧履歴の再構築、旧ディレクトリ名のキー|結果と科学キーから復元。運用状態を持ち越さない|復活不要、設計 §18|
|別々の決定・来歴ファイル、計画係の定期スナップショット|events.jsonl と RESULT.json に集約。当時の再起動が目安内|復活不要、設計 §10・18。現在の索引は §4|
|旧 UNKNOWN の包括的な再実行、転送専用の再試行管理、RPC 待ち|旧試行の再実行権は引き継がない。公開済みは回収、準備 signal は行38|旧一式は不要、監査 C|
|旧 fleet 中央配分、分子間の CPU 共有、優先度による実行中の横取り|分子別に独立した RUN と計画係 1 つ。H8 は同じ RUN 内で実行係 2 台に割り当てる|復活不要、設計 §10・監査 C|
|多段の資源分類、近似回路探索、空き貯め (d)、短い仕事の複雑な差込み|空き貯めは模擬で悪化。種類別・回路規模と空きへの割当を残す|旧方式は不要、設計 §10・18、監査 C|
|全プロセスの常時資源走査、一律の強制時間切れ、計画係の二重期限管理|実行係で空きと期限を扱う。行41は狭い停滞条件のみ|復活不要、監査 C・設計 §18|
|常駐計算、prefix キャッシュ、仕事間の入力キャッシュ|起動・読込に比べ管理の負担が大きい。コードと実行の印はローカル|復活不要、設計 §10・18|
|別 R のモデル予測の流用|検証幅が未確定。同じ R で較正。行07の許可された下限規則は別|復活不要、設計 §10、〔同R〕|
|首位の P4 を先に測る、大きな有理数を引継ぎ時に分離する|既存の検討で効果がないか必要性が低い。行36はメモリ内再利用|この 2 案は維持、設計 §10・18|
|自然な一周の完了待ち、全提案差の説明・CPU 90%・Q3 速度を切替の事前条件にすること|較正待ちが長い。過去の波の再生と配置後の確認を分離|復活不要、設計 §2・18|


U による較正の延期は 12/14 に H4 の U がなく候補 116 件中 0 件で見送った。12/15 は 3,182 構成に拡大し M=11・12 に U が成立。当時の M 別比較は方式・公式別版で廃止。共有経路は行 16 の条件に従う。

## 4. 未対応と未決定

監査 D は **12/15 昼の旧版**に対する番号。下表は同日の〔判断〕14時台と15:23・15:28、〔メモリ〕〔停滞〕〔再発行〕を重ねた状態。
「見送り」は当時の判断で、危険がないという保証ではない。

|番号|現状|今回残した理由・範囲|
|---|---|---|
|D1〜4|3分子に d5978797992。種類別標本・木の peak・大きさ比例、要求の再訪、例外の局所化、DP 整数1を反映|引継ぎ全結果の再読はしない。D4 の旧版も起動時に整数化済みで、1.1 が 2 になる点を修正|
|D5|引継ぎ中の旧実行と同キーの再割当番号がずれ、失敗を取りこぼす可能性|d5978797992 切替で重複・撤回の観測なし。未対応|
|D6|実行中の印が消えると回収や予約解放を待ち続け得る|既報で 017 の running と印が各56件で一致。未対応|
|D7|受理済み結果の読取異常を局所化できない入口が残る|該当する障害の報告なし。D3 のセル再訪とは別。未対応|
|D8|競合時の比較が PRICE の採用値・閉包の各 round 等を網羅しない|既報に実例なし。S.differences=[] の検出範囲は限定。未対応|
|D9|H4 は 5f86c8c0cfa で修正。H6・H8 は未配備|既報の写しで PR_DF の M=11・12 に各1件。H6・H8 は判定無効|
|D10|完了直後などに CPU 待ちや判定枠を過大に数え得る|当時の28枠は妥当。判定の順番待ちと判断し見送り|
|D11|大型価格の秒数の個別式と、種類別秒数で決める窓が一致しない。上限到達分も窓に入り得る|主に同順位内の順と窓に影響。実行係は priority 順のため見送り|
|D12|全 O で end なし。ディスク余白の指定なし、同居時の待ち理由が見えにくい|既存の PBS 確認では3予約とも walltime 上限なし。ディスク待ちの実数は未確認|
|D13|周の途中の版変更で旧側が最後に発行し得る。初読の heartbeat と掃除済みの印にもずれ得る箇所あり|今回参照した切替記録に仕事の損失なし。未対応|
|D14|最後の価格到着から κ 再選択・信号要求まで既報の模擬確認済み|追加修正なし。本番で同じ経路が発動したかは未確認|
|D15|表示の意味と集計期間に注意。失敗・再発行欄は追加済み|行47〜51の範囲で解釈。全期間の実使用を示す計測は含めない|
|D16|H6・H8 に判定方針・直接区間なし|既存設定を維持。首位の最終確認方法は未決定|
|D17|先読みの供給に載らない要求も含み得る。昇格順位に制約|既報で通常待ちがあり、先読み増加は不要と判断。900秒は許容範囲|
|D18|通常周の残処理と短い Q3 の起動費。最大64件の束は通信だけ|既報の稼働状況から実行の束ね・常駐化は見送り|
|空きメモリと減る速さを見る投入（旧 PBS_LIVE_HEADROOM）|未移植。移すかは未決定|旧方式はメモリが足りなくなったら止めて出し直せる短い仕事向け。最小構成は予約の残りと MemAvailable の小さい方で起動する（行 34）|
|D19|行52・53の比較用・未使用処理が残る|本番の判断に影響しない部分の整理は保留。試験の参照もある|

**未決定**　H6・H8 の首位を最後にどのように直接確認するか。〔周回〕と〔P4〕では保存方針 `policy=null`、
直接区間なし。今回は R.screen_files=null、判定工程なし、T.points=0 を確認した。
方針の原本は保存した計画状態にあり、今回の4ファイルには含まれない。独立 P4 の供給や最終確定を推定しない。

**運用上の注意**　〔判断〕12/15 15:28 の記録では H6 の `cpucluster006.jsonl` は約13 GB、毎時約0.5 GB 増加。
計画係の再起動時に全体を読むため、切替後の初回処理が長くなる。今回は索引・受け箱の読取りや再計測をしていない。
H4 では判定枠が空いても較正との優先順によって判定が待つ。H6・H8 は H4 用の後続変更だけを理由に切り替えない決定を維持している。

## 5. 分子ごとの本番の版

基点 `P=/home/AbeHiromu/projects/rpe-pbs-20261118`。表の RUN は P からの相対パス。
H4・H6・H8 は各 RUN の親の `control/standalone.json` で run、code、version、planner、state を確認した。
code は同じ親の `rev-<commit>/transport`。ノードは OPS.nodes と一致し、state は全て running。
**ジョブ番号と切替時刻は配置記録**による。H8 は 2 台目の追加時に両予約を qstat で、実行版を各 heartbeat で確認した。

|分子|ノード・job（記録）|RUN|C.code の commit|C.version|同じ R の表|最後の切替 JST・根拠|
|---|---|---|---|---|---|---|
|H4|cpucluster017・270474|`minimal-H4-1797251678/run`|合格先行版（本表と同じ commit）|1797337793|H4-same-R-20261215-2|12/15 夜〔合格先行〕|
|H6|cpucluster006・270453|`minimal-H6-1797252807/run`|d5978797992|1797307996|指定なし|12/15 13:18:45〔メモリ〕|
|H8|cpucluster019・270465（計画係兼任）、cpucluster041・270545（実行係のみ）|`.rpe-central/deployment/h8-minimal-inherit-20261215/run`|d5978797992|1797307996|指定なし|12/15 13:18:56〔メモリ〕、16:34 に 041 追加、版は維持〔2台目〕|
|H2（記録のみ）|旧 cpucluster008・269789、12/13 解放|`runs/molecules/H2/88f428564d6533a02e4d/independent-search/parts/dbd92efdcef500473d95`|旧 controller 5ea59af5e8、Q3 cbc471c913、provider c5d99dcb4f|未確認|未確認|12/11 17:11 SHADOW の記録〔H2〕。以後の配置・現況は未確認|

H4 は 12/15 13:15:39 に d5978797992、14:42:39 に 5a06643de5f、15:12:27 に 5f86c8c0cfa（版 1797315133）、18:29:53 に充填版 292c548fa06（版 1797326812）、19:49:18 に κ 較正版 3f0771bf5bf（版 1797331662）、20:11:22 に通常順復帰版 e6acdf46309（版 1797332889）、20:46:51 に方式・公式別版 f9d2a8a0f5e（版 1797335127）、その後合格先行版へ切替。時刻と SHA は〔合格先行〕参照。
表は 10:47:53 の切替から維持。J.artifact は `rev-5a502e127ba/transport/scripts/rpe_minimal_h4_samer_layers.json`、
J.adapter.preparation_adapter_root は `rev-c4b4a8cef70/transport`。
J.sha256 と S.samer_price.sha256 はともに `0adb5284d2ab273876fbda547f7d554b30e220b6debf0b1c94ad59ae74673611`。
実行版の更新と表・科学入口の更新は独立している。

### 記録の参照先

以下はメイン checkout の `.agent/docs/` にある手元の記録。Git 管理外。
初回の確認対象は上記12ファイルと既存の実装・記録。4ファイルを順に読んだため、観測時刻に差がある。

|略記|文書|
|---|---|
|設計・監査|`design-minimal-rpe-runner-20261214.md` §2・§10・§18、`codex-minimal-unimplemented-audit-result-20261215.md` A〜D|
|判断・整理記録|`review(12).md`（12/13〜15）、`codex-local-worktree-branch-cleanup-result-20261215.md` と同名 TSV|
|接続|`codex-minimal-runner-loop-result-20261214.md`、`codex-h6-minimal-connect-result-20261214.md`、`codex-minimal-h8-cutover-result-20261215.md`|
|モデル・同R|`codex-h4-model-exclusion-result-20261215.md`、`codex-h4-samer-recal-shadow-result-20261214.md`、`codex-minimal-h4-samer-price-result-20261215.md`|
|順序|`codex-minimal-h4-calibration-order-review-result-20261215.md`、`codex-minimal-h4-calibration-order-result-20261215.md`|
|P4・周回|`codex-minimal-p4-after-narrowing-result-20261215.md`、`codex-minimal-planner-cycle-result-20261215.md`|
|合格先行|`codex-minimal-h4-passed-first-u-gaps-result-20261215.md`|
|方式・公式|`codex-minimal-h4-group-unit-small-m-result-20261215.md`|
|通常順|`codex-minimal-h4-probe-stop-reorder-result-20261215.md`|
|κ 較正|`codex-minimal-h4-kappa-calibration-need-result-20261215.md`|
|充填|`codex-minimal-h4-memory-fill-result-20261215.md`|
|メモリ・停滞・再発行|`codex-minimal-memory-retry-restart-result-20261215.md`、`codex-minimal-hung-compile-kappa-signal-result-20261215.md`、`codex-minimal-retry-cpu-d9-result-20261215.md`|
|2台目|`codex-minimal-h8-second-node-result-20261215.md`|
|H2|`codex-inst-h2-decision-replay-20261211.md`、`codex-h2-shadow-determination-result-20261211.md`、`codex-h2-complete-run-result-20261211.md`、`review(12).md` 12/13 20:51 の予約解放記録|
|運用|[最小実行系の運用手順](rpe_minimal_runner.md)|
