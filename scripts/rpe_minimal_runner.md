# H-chain 最小実行系の検証と引き継ぎ（段階2）

独立ブランチの試験用。稼働中の release には配置しない。計算の入口は各 RUN の
固定版を使う。実行係の版番号はその固定版を変更する手段ではない。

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
時間は秒、容量はバイト。仕事の期限は見積秒 × factor ＋ grace。
resources は種類別の上書き。先積みは900〜1800秒。

```json
{
  "nodes": {"a": {"cpu": 4, "memory": 8589934592, "end": 0}},
  "default": {"cpu": 1, "memory": 1073741824, "seconds": 60},
  "resources": {"PREPARATION:compile": {"memory": 2147483648}},
  "factor": 3, "grace": 60, "margin": 1.25, "ahead_seconds": 1200,
  "prefetch": false, "effective_cores": true,
  "disk_reserve": 2147483648, "disk_per_task": 1073741824
}
```

RUN 外の `control/<予約>.json` は同じディレクトリで一時ファイルを作り、
`os.replace` で更新する。planner は全ノードで同じ1つの論理ノード名を指定する。

```json
{"run":"/new/run","planner":"a","state":"paused","code":"/release/9","version":9}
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

## 台帳と選択器の境界

`scripts/import_rpe_minimal.py export LEDGER PART [--since EPOCH]` の標準出力は
科学キーごとの行、標準エラーは件数。台帳を持つ計算ノードでだけ使う。
`scripts/import_rpe_minimal.py fill EXPORT --workers N` は本番予約外で実行し、
Q3 の不足した要約だけを補う。欠けた行は索引に含めない。完了した出力を新しい
RUN の inherited/ 配下に .jsonl として置く。増分と事前分の同一キーは採用済みを優先し、
同条件なら完了時刻の新しい方を選んでから1本にする。差分同士の統合には export 前の
採用フラグと完了時刻が必要で、単純なファイルの連結は使えない。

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

## 段階3の手順案（本番未実施）

1. 本番外で信号から次の要求までの通し試験を終え、同じ PBS ジョブから後継を起動する
   入口を用意する。本番の切替は対象の RUN・予約を指定した利用者の承認後に行う。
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
5. 本番外では固定 run_rpe_pbs_worker.py --profile を通常の pause で PAUSED にし、
   同じ PBS 親が別の子として rpe_minimal_keeper.py を起動できた。実予約にこの起動口が
   あることは未確認。配備時は新しい持ち主を paused で起動し、同じジョブとノード、固定版、
   heartbeat を確認して running にする。確定・索引・採用まで確認して宣言を終了にする。
6. 切り戻す場合は宣言の下で新しい RUN を paused で完走させるか、急ぐときは stopped にする。
   制御を旧側に戻し、元の配置と RUN ID で通常の Resume を行う。新しい RUN の結果は残し、
   旧側と混ぜない。再開と回収を確認し宣言を終了にする。予約を解放しない。
