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
  "preparation_python": "/runtime/python",
  "preparation_root": "/fixed/preparation",
  "preparation_entry": "/release/scripts/rpe_minimal_preparation.py",
  "preparation_profile": {},
  "samples": [["PR_DF", 30, 31, 500000000]],
  "tasks": []
}
```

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
  "prefetch": false, "reserve_large": false, "effective_cores": true,
  "cache_inputs": true, "cache_fraction": 0.2,
  "disk_reserve": 2147483648, "disk_per_task": 1073741824
}
```

RUN 外の `control/<予約>.json` は同じディレクトリで一時ファイルを作り、
`os.replace` で更新する。planner は全ノードで同じ1つの論理ノード名を指定する。

```json
{"run":"/new/run","planner":"a","state":"paused","code":"/release/7","version":7}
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

plan/events.jsonl の先頭に problem、round、adaptive、prices、models、validation、
decisions、direct、terminal_minima を含む時点の写しを置く。実行可能な系列には
routes（構成 ID から固定 Q3 要求のひな型）、priorities、dependencies（前提の科学キー列）
を渡す。後着価格・ひな型などの変更は計画係の record から構成単位で追記する。
準備の入力は rpe_minimal_wave.prepare に選択済みのバッチと書込先 ArtifactCache を渡す。
各バッチは優先順位、旧 round と同形の batch、前提キーの組。

cases、scope があるとき IncrementalSearch.wave は現在の価格・判定・κ 候補を返す。
候補の一括投入は行わない。未登録価格の校正対象の絞り込み、次の κ 波の固定入力生成、
判定の元入力からの packet 生成と自動接続は本番移行前に残る。固定版と同じ
範囲・優先順位で取り込めるまで、本番の後継としては起動しない。

## H4 切替案（未実施）

1. 利用者が対象 RUN、固定科学条件、同じ予約を使う切替と切り戻しを承認する。
   Codex が事前取り込み、上記の接続と提案差の解消、現 keeper の引受方法を本番外で確かめる。
2. 本番操作時だけ deploy-claim-H4 を作業中にする。旧 RUN の通常停止・保存・引き継ぎを行い、
   予約の持ち主を残す。旧セッションの自動再開を重ねない。旧台帳の最終保存先から増分と
   現行価格、判定、κ の写しを新しい親ディレクトリに取り込む。
3. 旧 keeper が起動するのは固定 transport_root の run_rpe_pbs_worker.py。
   新しい持ち主を同じ予約内の後継セッションとして呼ぶ入口は現状未接続。
   そこで必要な変更は別途承認後に固定した後継用入口として用意し、同じ予約の中で
   親が存続することを実証してから使う。旧 keeper の終了や代替予約取得を手順に含めない。
4. 後継セッションで持ち主を paused で起動し、同じ PBS ジョブ、予定のノード、固定版、
   既存入力と初回 heartbeat を確認。running に変更して割当・包み・確定・索引・採用まで
   確認する。宣言を終了にする。
5. 切り戻しは新 RUN を paused で完走させるか、急ぐときは stopped とする。
   新 RUN の結果をそのまま残し、旧 RUN の結果と混ぜない。最小版の持ち主を同一予約内で
   旧 keeper に制御を戻せる形で終了させ、通常の旧版 Resume を元の配置と RUN ID で行う。
   この制御の受け渡しも段階2では未検証。再開と結果回収を確認して宣言を終了にする。
