# H-chain 最小実行系の検証と引き継ぎ（段階2）

[最適化の実装一覧と分子ごとの本番設定](rpe_minimal_inventory.md) に、配備版ごとの機能と設定の違いをまとめている。

独立ブランチの試験用。稼働中の release には配置しない。計算の入口は各 RUN の
固定版を使う。実行係の版番号はその固定版を変更する手段ではない。

## 一覧の更新

最小構成のコードや本番設定を変更するときは、同じ commit で一覧の該当行と
「5. 分子ごとの本番の版」を更新する。未配備の変更は稼働中の版と区別し、
配置結果の報告に一覧を更新したかどうかを一行で記す。

## 入力と起動

RUN 直下に一度だけ作る `RUN.json` の形を示す。例のパスは実行対象を指さない。
`views` は固定 commit から読み取り専用の実体への対応、`inputs` は
`<先頭2桁>/<SHA-256>` の入力置き場。準備用の profile は当該固定版の
`rpe_preparation_worker.execute` に渡す。samples は種類、経過秒、CPU 秒、
ピークバイトの配列で、未計測欄は null。tasks は試験で明示する初期要求。

```json
{
  "molecule": "H4",
  "fixed_plan_sha256": "<固定PLANのSHA-256>",
  "kappa_rule": null,
  "max_assignments": 3,
  "inherited": ["/source/part"],
  "science_root": "/fixed/q3",
  "python": "/runtime/python",
  "views": {"<commit>": "/fixed/risk"},
  "inputs": "/shared/inputs",
  "inherited_inputs": "/previous/inputs",
  "hchain_proof_storage": "GZIP_JSON_V1",
  "price_root": "/fixed/provider",
  "price_source": {"commit": "<provider commit>", "files": {}},
  "screen_files": {"TERMINAL": {}, "STRICT_CLOSURE": {}, "PRICE": {}},
  "kappa_price_screen": {"layers": [], "model_layers": []},
  "preparation_python": "/runtime/python",
  "preparation_root": "/fixed/preparation",
  "preparation_entry": "/release/scripts/rpe_minimal_preparation.py",
  "preparation_profile": {},
  "samples": [["PR_DF", 30, 31, 500000000]],
  "tasks": []
}
```

上は形式例。実行時は固定版のファイル一覧と profile を入れ、H4 の層は下記の手順で生成する。
`inherited_inputs` は旧側の受理済み要求が参照する入力の置き場。実行用 RUN には必ず指定する。
新しい入力は `results/inputs/<SHA-256>` に置く。各包みは必要な入力だけを作業ディレクトリへ
写す。仕事をまたいだローカル入力の再利用はしない。試験に限り `limits` に preparation と
q3 の発行上限を指定できる。再起動しても受け箱の履歴を合算する。

変更可能な `OPS.json` の例。ノードの cpu、memory、end は割当済み資源と
予約の終了時刻（Unix 秒）を使う。下の end は説明用の値で実際の予約には使わない。
時間は秒、容量はバイト。見積秒 × factor ＋ grace を超えた仕事は heartbeat と status.json の overdue に表示し、実行を続ける。
時間とメモリには標本の95百分位 × margin を使い、実効 CPU は同じ種類の CPU 秒の合計を経過秒の合計で割り、
0.1単位で切り上げる（最低1）。実行時のスレッド数は整数に切り上げる。
資源不足による拒否は max_assignments に含めない。系列や価格、判定の入力に問題があれば
issue_count と issues（先頭10件）を見て、次の結果到着時の再処理を確認する。
resources は種類別の上書き。実効 CPU が分かった種類ではその値を resources の cpu より優先する。先積みは900〜1800秒。第10版の試験と初回切替では
`prefetch` を明示的に有効にする。先読みは通常の要求を優先した後の空きだけに流し、
選択器の通常の順で採用する。status.json の prefetch で issued、used、withdrawn を見る。

```json
{
  "nodes": {"a": {"cpu": 4, "memory": 8589934592, "end": 0}},
  "default": {"cpu": 1, "memory": 1073741824, "seconds": 60},
  "resources": {"PREPARATION:compile": {"memory": 2147483648}},
  "factor": 3, "grace": 60, "margin": 1.25, "ahead_seconds": 1200,
  "prefetch": true, "effective_cores": true,
  "disk_reserve": 2147483648, "disk_per_task": 1073741824
}
```

RUN 外の `control/<予約>.json` は同じディレクトリで一時ファイルを作り、
`os.replace` で更新する。planner は全ノードで同じ1つの論理ノード名を指定する。

```json
{"run":"/new/run","planner":"a","state":"paused","code":"/release/10","version":10}
```

- 予約の持ち主は `scripts/rpe_minimal_owner.pbs`。PYTHON、KEEPER（固定した
  `rpe_minimal_keeper.py` の絶対パス）、CONTROL、NODE を渡す。RPE_LITE_LOCAL
  はジョブ専用ローカルディスクを指定する。省略時は tempfile のディレクトリを使う。
  control の code 配下に src と scripts を用意し、版番号を使い回さない。
- 同一 RUN の更新は code と version を同時に切り替える。旧版は走行中の包みも使う。
  旧版のディレクトリは消さない。新しい RUN に切り替える前に旧 RUN を停止する。
- running で新規着手、paused で新規着手を止めて既存の包みを完走、stopped で
  実行中のグループを強制終了し、計画係・実行係を停止する。いずれも持ち主は残る。
  再開は running に戻す。ノードを返す判断があるまで予約の解放や qdel は行わない。
- 状況は RUN の status.json、ノード別 heartbeat.json に出る。前者で首位、波、残件、
  先読み、空き、枯渇、後着差異を、後者で通し番号・実行中・待機・失敗・版を確認する。
  stopped 中には計画係の表示は更新されない。

### 同じ RUN に実行係を追加する

追加するホストの容量を OPS.json の nodes に追記し、同じディレクトリで原子的に差し替える。
計画係は毎周読み直す。control の planner、code、version はそのままにする。
予約には既存の env.sh と control がある OWNER_BASE を渡し、select で追加ホストを指定して
`standalone-worker-v1.pbs` を使う。既存の keeper は planner と異なるホストでは実行係だけを起動する。
新しい受け箱と索引はノード別に作られる。予約やノードを再使用する場合は旧 heartbeat の初読に注意する。
下記の単独予約用の再投入は nodes が 1 台のときだけ使える。

### 最小構成の単独予約の再投入

予約の終了を確認し、承認された同じ RUN を再開するときは、各配置先の
`standalone-v2.pbs` を使う。例は `qsub -v OWNER_BASE="$base" "$base/standalone-v2.pbs"`。
`base` は control と env.sh のある絶対パス。ノード指定がある場合は承認された
ホストを select に含める。旧 standalone.pbs と running.json は使わない。

起動時には env.sh の Python を使い、control/standalone.json の run が指す
OPS.json の唯一の nodes エントリーを実ホスト名に付け替える。control の変更は
planner と state のみ。版、code、同じ R の表と固定アダプターはそのまま使う。
同じ code の owner と keeper が起動し、索引と受け箱を再生する。heartbeat の版、
status の割当と索引への新しい受理を確認する。稼働中の版更新には再投入を使わない。

準備のメモリはプロセス木のピーク（未記録なら peak_bytes）を使う。
価格は種類別と大きさ比例の見積もりの大きい方。固定費が支配する小回路を除き、
1 万単位以上で単位当たりの95百分位を学ぶ。H4 の初期値は 009 と 017 の実測。
種類ごとに直近 4096 標本を残す。Q3 の DP は常に 1。
H4 の同じ R の compile は、形別の実測があれば種類別の下限を保って形別に予約する。
実行中の予約は維持し、待機中に限り同じ番号で更新する。大きい場合の 1 CPU 実行と
旧式への復帰は [一覧の行 28〜31](rpe_minimal_inventory.md) を参照。
samer_price.memory_held は全ノードの上限を超えた保留経路数。新しい実測を受けて毎周見直す。
PREPARATION_FAILED で signal がある場合だけ確定を見送り、max_assignments の回数からも除く。
前回の予約とプロセス木のピークの大きい方の 1.25 倍以上で再発行する。
どのノードの予約にも収まらなければ exhausted とする。status の preparation_failures は現 RUN の索引と実行失敗を
種類・phase・signal 有無で集計する。signal_reissued は実際に受け箱へ出した件数。
signal_waiting_count は出し直し待ちの全件数、signal_waiting はその先頭 10 件。
exhausted_count と exhausted_reasons で上限に達した件数と最後の理由を確認する。

running 中の実行係は約 30 秒ごとに準備の本体と子孫を調べる。同じ木が 10 分以上
全標本で S、合計 1 CPU 秒以下なら、本体と子孫に限って SIGKILL を送る。
包みが記録する signal 9 は通常の再発行対象。Q3 は対象外。D 状態、木の交代、
読み取り失敗、実行係の再起動で観測をやり直す。heartbeat と status の
stall_killed は停止件数、stall_killed_keys は直近 10 件のキー。

追加の κ に必要な信号は元の priority の先頭に 0 を付けて較正より先に送る。
計画係は TERMINAL が参照した受理済み Q3 の上端だけをキーごとに厳密数で再利用する。

## 台帳と選択器の境界

`scripts/import_rpe_minimal.py export LEDGER PART [--since EPOCH]` の標準出力は
科学キーごとの行、標準エラーは件数。台帳を持つ計算ノードでだけ使う。
`scripts/import_rpe_minimal.py fill EXPORT --workers N` は本番予約外で実行し、
Q3 の不足した要約だけを補う。1回の export 内では採用済み、次いで直近の完了を優先する。
全量で実際に取り込めた科学キーの一覧を手元に残す。全量取得の1時間前からの増分は、
すでにあるキーを捨てた後で fill する。停止前に新 RUN 用の索引を1本にまとめ、停止後は
事前分も含むキー一覧で差分を絞り、fill できた新しい行だけ同じ索引に追加する。
inherited/ に置く .jsonl はその1本だけ。停止中に全量を読み直さない。

試験用の RUN の確定結果も、新しい RUN の索引へ平らに取り込む。前回の loopb・loopd と
今回の試験の index から、確定した結果の行を親 RUN に依存しない1本の索引にまとめる。
引継ぎ済みの行を再度足さず、科学キーが本番と重なる場合は本番の受理済み行を残す。
原本と参照先の入力は保持する。試験の plan/events.jsonl、価格登録、実行中の仕事、受け箱は
持ち込まない。価格登録は新しい計画係が固定入力と受理済み結果から作る。検証前の予測が
残っていない場合、検証後の値から予測をさかのぼって固定しない。

plan/events.jsonl の先頭に plan（固定 PLAN の共通部分）、cases、scope、problem、
round、adaptive、prices、models、validation、policy、decisions、direct、terminal_minima
を含む写しを置く。seed_ids は固定 PLAN の順序、waves は既存の波を保つ。価格登録のない
系列のモデルも引き継ぐ。旧側の未受理要求や実行状態は引き継がない。

計画係は受理済みの出力と科学キーから既存の準備・価格の波・判定・κ の選択器を呼ぶ。
新しい信号がそろったら prepared_signals と既存の Q3 要求生成を使う。判定には元の Q3
入力を含む PHASE2_PACKET.json と他の入力のハッシュを使う。価格、判定、追加の波、
Q3 のひな型と依存は events.jsonl に追記する。先送りの投影は保存しない。
status.json の kappa_price_screen に全体と層別の範囲数、点数、配分数、価格規則で
閉じた系列数、首位の不足 P4 数が出る。既定の空の層では判定を渡さない。

### H6 の接続用 RUN

ROUND に provider_directory がない場合は、RUN.json の `provider_directory` に
`scripts/h6_fixed_run` を設定する。価格用 provider は `price_root` の下で読み込む。
外部入力を読む Q3 は local_worker の `adapter_root` を `science_root` に指定する。
phase1-screen がない写しは policy を null にし、判定要求を作らない。
`kappa_rule` は現行規則では null、5% への初回変更時は
`{"version":1,"relative_percent":5}`。規則を変えるときは別の RUN を用意する。

H6 で終端下限を受理済み系列に絞った場合は、`seed_floor_snapshot` に同じ PLAN の
絞り込み前の写し（1行の JSON）の絶対パスを指定する。初回だけその終端下限を参照し、
信号がそろい、格子に届く可能性があり、まだ Q3 を受理していない初期系列も選択器へ渡す。
旧側の未受理要求は入力にしない。判定方針がなく `inputs` と `inherited_inputs` が同じなら、
実行係が共有領域から入力を読むので、計画係はその入力を複製しない。
この場合は引き継いだ共有入力領域を RUN の利用中は保持する。

## 段階3の手順案（本番未実施）

1. 過去の一周を再生し、本番外で同じ PBS ジョブからの後継起動を確認済み。本番の切替は対象の RUN・予約を指定した利用者の承認後に行う。
2. 新しい版は別のディレクトリに固定し、RUN.json の参照は絶対パスにする。
   H4 は provider 4d5a78332cc、準備アダプタ 408c7f36885 を使う。compile と audit の
   preparation_profile 内の対象 stage ごとに source_commit、preparation_sources、root、
   preparation_adapter_root、preparation_adapter_manifest を固定先に合わせる。
   H6・H8 に適用する場合は外側の provider 71a13a3471d、science 34cc05534dd を使い、
   新規 hchain_assets の payload-bound/provider/src/trotterlib/rte_compiled_cost.py にも
   aa02adf76ee を入れる。各分子の最初の compile と audit で各1回だけ実際の読込先を確認する。
   Q3 固定版、旧ディレクトリ、引き継いだ結果・SOURCE とその科学キーは変えない。
3. H4 初回は固定 PLAN の全 PR_DF 層で直接 P4 の転用を有効にする。RUN.json を書く前に
   次を実行し、生成した一覧をそのまま格納する。モデル転用は空を保つ。

   ```python
   from trottertracks.rpe_minimal_screen import configured_layers
   run["kappa_price_screen"] = dict(layers=configured_layers(fixed_plan), model_layers=[])
   ```

   無効にする場合は両リストを空にした新しい RUN を用意し、旧 RUN の停止後に
   control の run を新しい絶対パスに切り替える。運転中の RUN.json や OPS.json では変更しない。
4. 本番操作前に deploy-claim-H4 を作業中にする。旧 RUN の通常停止・保存・所有の照合後、
   旧台帳の増分と最新の写しを新しい RUN に取り込む。予約は保持し、旧セッションの自動再開を防ぐ。
5. 下記の既存 keeper の後継セッションとして、新しい持ち主を paused で起動する。
   同じジョブとノード、固定版、heartbeat を確認して running にする。
   確定・索引・採用まで確認して宣言を終了にする。
6. 切り戻す前に利用者に報告する。宣言の下で新しい RUN を paused で完走させるか、急ぐときは stopped にする。
   制御を旧側に戻し、元の配置と RUN ID で通常の Resume を行う。新しい RUN の結果は残し、
   旧側と混ぜない。再開と回収を確認し宣言を終了にする。予約を解放しない。

### 予約270238での後継の起動方法（本番外で実証）

CPUcluster017 の worker.pbs は唯一の親として `keeper.pyz --serve` を exec する。
予約 reserve-h4-ledger-20261213 の世代は `263860a8c1974dcaa99d8c6f0ebdc734`。
固定版の `rpe_pbs_pilot.serve` は、現セッションの worker と子孫の終了を待ってから
`process_inbox` と `claim` に戻り、次の SPEC の python と transport_root で
`scripts/run_rpe_pbs_worker.py --profile PROFILE.json` を子として起動する。
現在の worker に任意の別コマンドを起動させる入口はない。pause だけでは次の子に進まない。

同一世代の通常のセッション交代を使う。新しい固定 transport と同じ親ディレクトリに
control/<slot>.json を置く。新規 launcher は scripts/rpe_minimal_launcher.sh の
@INTERPRETER@ を固定 Python の絶対パスで置換し、実行権限を付けた後で SHA-256 を固定する。
旧 keeper の import 試験と起動の両方を受け、--minimal-session を付ける。入口は
PROFILE の allocation_dir と SPEC の予約 slot から control を選び、host_id を node とする。

承認後に旧セッションだけを通常停止し、SESSION_END の WORKER_EXIT と終了値0を経て、
同じ世代の assignments に --prepare-stopped-resume と --publish で登録する。
切り戻しは control の stopped で子を終了し、同じ --stop と通常 Resume で旧版を指定する。
paused では持ち主が残る。セッションとして動く持ち主は stopped で子の終了を待って
旧 keeper に戻る。単独起動した持ち主は stopped でも待機する。旧版と新しい持ち主を
重ねず、受付記録と予約は旧 keeper に任せる。

試験270419では `pbs_attach -j` で指定ジョブに対し模擬子を起動・停止できた。
ただし SSH の cgroup は attach 後も変わらず PBS_JOBID の自動設定もなかった。
通常の SSH、pbs_attach、pbs_tmrsh を常駐する持ち主の起動経路にはしない。

## H4 の固定 R 外挿の比較（既定は無効）

`RUN.json` の `price_rule` を省略すると比較しない。比較には次の4項目を指定する。
`artifact` は検証担当のファイルの絶対パス、`sha256` はファイル自体の SHA-256。
以下は形式例。保存した写しで比較し、本番の計画係には設定しない。

```json
{"price_rule":{"name":"h4_q_extrapolation_v1","artifact":"/path/to/validated.json",
               "validation_version":"example","sha256":"<file sha256>"}}
```

```json
{"validation_version":"example","fixed_plan_sha256":"<PLAN sha256>",
 "model":{"form":"affine_ols","q":[1,2,4],"paths":[8,8,24]},"layers":[]}
```

層の欄は `id`、`status`、`formula`、`LD`（整数のリスト）、`steps`（厳密な有理数のリスト）
または `step_range`、`R`、`q`、`delta`。範囲はすべて両端を含む2要素。
離散的な q だけを許す場合は `q_values` も指定する。H4 PR-DF K=2 で、幅のある
VALIDATED 層に一意に入った q>4 の未測定セルに限る。
`rpe_h4_q_extrapolation.quote` は同じ公式・分割・実刻み・R の較正で不足した経路か、
X・Y 各軸の P3 区間を返す。対象外は通常の直接測定に戻す。

`status.json.price_rule_shadow` は受理結果が変わったときに作り直す。
`avoided_compile` と `estimated_cpu_hours` は現在の提案から全経路を省ける仕事の数と
計画係の見積もりの合計。割当済みも含む比較値で、追加較正の費用は差し引かない。
`additional_calibration_paths` は提案と重ならない不足経路数。
`complete_current` と `complete_shadow` は選択器が扱った全軸のそろう構成の数。
`PR_DF` は M 別の首位と順位変動数、`method_order` は手法順。順位は保存済みの
合格配分の単価の点推定による。比較用の仕事と価格はキューや履歴に入れない。
首位の直接 P4 と閉包の確認は維持する。実刻みと層は厳密な有理数で照合し、
較正時刻を binary64 に変換した後だけ `T / q == float(step)` を確認する。
構成内の例外はその構成を両規則の集計から外し、`skipped_cases` と
`skipped_reasons` に件数と例外の種類を表示する。層ファイル自体の読込失敗は比較だけを無効にする。
