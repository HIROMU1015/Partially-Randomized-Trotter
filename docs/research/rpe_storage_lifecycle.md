# 独立PBS探索のRUN保存データの管理

2026-12-09 作成。終了したRUNの保存データを、何を残し何を整理するかの区分、RUNの終了状態、整理の時点、保存形式の4点から見直す。
実装は3段階に分ける。1段目（終了状態の管理と、RUN終了時の整理）は共通版に入っている。2段目（新しいRUNの書き込み形式）は一部を共通版に入れた（下の「2段目」）。3段目は承認済みの順序で後から行う。

関連：[探索データの保存期間と整理](rpe_distributed_operations.md#探索データの保存期間と整理)（既存の整理手段と、その安全条件）。

## 背景

- 2026-12-08〜09の時点で、H4は約90 GiB（増加は約0.77 GB/時）、H6・H8も終了RUNの証跡で数十GiBを使っていた。容量の大半は、終了RUNに残った次のものだった。
  - 採用済みQ3証跡（gzipのまま）
  - 試行ごとの小さな記録ファイル（割当・依頼・状態など。1ファイルごとに最低4 KiBを使う）
  - 旧PF候補の作業領域
  - 制御側の受領記録（dry-checkの受領記録、公開確認の記録）、ROUND_RESULTの中間版とその複製
- 割当内の定期整理（保守スレッド）が扱うのは、配送cache・制御側のGit pack・履歴cache・受領済みコピーなどに限られる。上の大部分は、`sweep_rpe_pbs_ended_storage.py` などを人が終了RUNごとに実行して整理していた。
- 終了の判定は「全セッションが正常終了し、全partが引継ぎSTOPを持つ」ことだけだった。PBSに打ち切られたセッション（`SESSION_END` が無い、またはエラー終了）を含むRUNは、いつまでも整理の対象にならなかった。

## 終了RUNで残すもの・整理するもの

| 区分 | 対象 | 扱い |
| --- | --- | --- |
| 残す（可逆圧縮） | 確定した評価の証跡すべて（不採用を含む）、OUTCOME・REQUEST・LAUNCH・終了receipt、QUEUE台帳、最終のROUND_RESULT、入力、Gitの結果オブジェクト、STOP・SESSION_END・受領記録 | 元のバイト列とSHA-256を復元できる形で保存する |
| 残す（まとめて圧縮） | 診断情報（dry-checkの受領記録にあるホストごとの照合時間、公開確認の記録、worker側の試行記録など） | 可逆パック（zstd tar＋マニフェスト）にまとめる |
| 整理する | 中間のROUND_RESULTと `reports/` の複製、置き換えられた試行（SUPERSEDED）の証跡、RUNごとのSOURCE作業ツリー、古い履歴cache（prior-q3） | 2段目以降。元から再生成できるか、確定した記録が別にあるものだけ |
| 整理しない | 未確定の試行（RUNNING・UNKNOWN・回収待ち）、他のRUNや稼働セッションが参照するもの、物理予約・所有の記録 | 中断RUNでもそのまま残す |

承認時の方針（2026-12-09）では、dry-checkの受領記録（`distributed/q3-readiness/`）と公開確認の記録（`distributed/publication_checks/`）は「削除」だった。
受領記録にはホストごとの照合時間（`observations.<host>.readiness_seconds`）が入っているので、1段目では削除せず、上の「まとめて圧縮」に入れた。ファイルあたりの最小割当が無くなるので、容量の効果は削除とほぼ同じになる。

## セッションとRUNの終了状態

### セッションが閉じたと判定する証拠

`trottertracks/rpe_run_lifecycle.py` の `session_closure()` が判定する。証拠は、容量計測が終了RUNの小計に使っているものと同じである。

| 種別 | 証拠 |
| --- | --- |
| `WORKER_EXIT` | `SESSION_END` が `WORKER_EXIT`・終了コード0で、開始より後 |
| `DETACHED_BEFORE_START` | `SESSION_START` が無く、`SESSION_END` が開始前の切り離し |
| `SCHEDULER_END` | PBSの終了記録 `ALLOCATION_END.json` が、そのセッションのjob ID・物理トークン・ジョブ名と一致し、状態がF/X |
| `MANAGED_WORKER_ERROR` | 管理下の常駐プロセスが子プロセスをすべて回収した後に書いた `WORKER_ERROR` |

どれにも当たらないセッションは「まだ動いている可能性がある」とみなす。セッションと一致しないPBSの終了記録があるときも、閉じたとはみなさない。

異常終了したセッションに `SESSION_END` を後から書くことはしない。多くの制御経路が `SESSION_END` の有無を終了として扱い、物理予約や引継ぎの判断に影響しうるためである。代わりに、RUN単位の記録を別に置く。

### RUNの状態

| 状態 | 条件 |
| --- | --- |
| `OPEN` | 閉じていないセッションが1つでもある |
| `ENDED` | 全セッションが `WORKER_EXIT` か `DETACHED_BEFORE_START` で閉じ、全partが引継ぎSTOP（`PBS_BLOCK_HANDOFF`）を持つ |
| `INTERRUPTED` | 全セッションが閉じたが、上の条件を満たさない（PBSの打ち切りや異常終了、引継ぎの無いpart） |

- 閉じたRUNには `RUN_END.json`（`RPE_RUN_END_V1`）を書く。各セッションの終了の種別と証拠ファイルの識別（名前・mtime・サイズ）、partとそのSTOP、最後の終了時刻、保留時間を記録する。
- 同じRUNに新しいセッションやpartが加わると、証拠が変わるので記録は無効になる（RUNは `OPEN` に戻る）。再び閉じたときに書き直す。
- `INTERRUPTED` のRUNは、最後のセッションの終了から保留時間（既定24時間）が過ぎるまで整理しない。
  - 調べるために止めておく場合は、RUN直下に `RUN_HOLD.json` を置く（`maintain_rpe_run_lifecycle.py hold`）。外すと（`release`）対象に戻る。
  - 原因を確認済みで保留を待たない場合は、理由を付けて保留を解除できる（`waive-hold`）。理由と時刻は `RUN_END.json` に残る。
- 中断RUNでも、整理するのは確定した項目だけである。未確定の試行、台帳、STOP、受領記録、物理予約、試行の所有は変えない。

既存の終了判定もこの記録を使う。

- `require_ended()`（終了part用の整理ツールすべてが使う）：正常終了に加えて、現在の `RUN_END.json` を持ち保留が過ぎた（または解除された）`INTERRUPTED` RUNのpartを通す。`RUN_HOLD.json` があれば通さない。
- `_ended_namespace_generation()`（保守スレッドの終了RUNの整理）：同じ条件で中断RUNを対象にする。容量計測の小計に使う判定（`measurement=True`）は変えていない。

## 整理の時点

| 時点 | 内容 | 段階 |
| --- | --- | --- |
| 証跡を書くとき | 最初からzstdで書く（digestは保存したバイト列に対して取る。下記） | 2段目（実装済み） |
| 試行が確定したとき | 試行の作業コピーを整理する（既存）。記録を少数のファイルにまとめる | 既存。まとめる部分は見送り |
| ラウンドの終わり | 中間のROUND_RESULTを要約形式にする（既存の既定）。partの最終版は最初から圧縮形式で書く | 既存＋2段目（実装済み） |
| RUNの終わり | 終了の確定→圧縮・パック・置き換えられた試行の証跡の削除→封印 | 1段目・2段目（封印は3段目） |
| 定期（取りこぼし対策） | 割当内の保守スレッドが、閉じたRUNを1つずつ処理する | 1段目 |

最適化本体（制御側・workerの処理経路）には整理の処理を入れない。最適化を遅くしないため、RUN終了時の整理は保守スレッドに任せる（2026-12-09のユーザー指示）。

## 1段目の実装（共通版）

### 構成

- `src/trottertracks/rpe_run_lifecycle.py`：セッション・RUNの終了状態、`RUN_END.json`・`RUN_HOLD.json`、保留の判定、受領記録のパック単位の選択。
- `scripts/maintain_rpe_run_lifecycle.py`：終了の記録と、閉じたRUNの整理。保守スレッドから呼ぶ `lifecycle_pass()` と、手動用のコマンドを持つ。
- `scripts/run_rpe_pbs_storage_worker.py`：保守スレッドが、通常の整理の後に `run_lifecycle_maintenance()` を呼ぶ。
  - 自分の時間枠（600秒）を持ち、時間切れや停止で処理の途中でも止まる。
  - 残りがある場合は次の保守の回（約5分後）に続け、何もない場合は30分空ける。
  - ストレージ方針に `run_lifecycle: false` を書くと無効になる。
  - 結果を割当ディレクトリの `STORAGE_RUN_LIFECYCLE.json` に書く。エラーもここに記録し、通常の整理は続ける。

### 1回の処理

1. 分子ごとに1つだけ動く（`STORAGE_RUN_LIFECYCLE.lock`、取れなければ `BUSY`）。
2. 閉じたRUNに `RUN_END.json` を書く（保守ロックの下）。呼び出し元の稼働RUNは対象外。
   - 終了RUNへの書き込みは、稼働側の容量計測にそのRUNの小計を測り直させる。一度に多くのRUNを書くと計測が長くなり打ち切られうるので、1回に書くのは、これから整理するRUNと、中断RUN 2つまで（中断RUNは記録が無いと整理の対象にならないため）とする。
   - 手動の `record` は閉じたRUNすべてに書くので、容量計測に受付が左右される分子では使わない。
3. 整理できるRUN（`ENDED`、または保留が過ぎた `INTERRUPTED`）のうち、現在の証拠について整理が終わっていないものを、終了の古い順に選ぶ。
   - 稼働セッションの SPEC・PROFILE・PLAN・ROUND がそのRUNを名指ししている場合（前のRUNとして履歴を読むなど）は、パックなどの手順を行わない（`LIVE_READER`）。
     - 名指ししている全セッションの制御側コードがzstdのアーカイブ形式を読める場合だけ、`q3-zstd` は行う（`sweep_rpe_pbs_ended_storage.py` と同じ条件）。結果は `PARTIAL` になり、残りの手順は名指しが無くなってから行う。
     - この確認は180秒ごとに繰り返す。
4. partごとに次の手順を順に行う。どれも既存の終了part用ツールをそのまま使う。

| 手順 | 内容 | 既存ツール |
| --- | --- | --- |
| `q3-zstd` | 採用済みQ3証跡をzstdへ（転送用gzipと旧アーカイブの両方） | `compact_rpe_pbs_q3_results.run` |
| `superseded-proofs` | 置き換えられた試行の証跡を削除（2段目で追加。下記） | `rpe_run_lifecycle.superseded_proofs` |
| `attempt-records-pack` | 確定した試行のworker側記録をパック | `file_pack_sweep` |
| `pf-workspace-pack` | 旧PF候補の作業領域をパック | `file_pack_sweep` |
| `reports` | partの `ROUND_RESULT.json` をgzipへ（元のバイト列を照合）。中身の違う古い圧縮があれば、先に別名で残す（下記） | `compact_rpe_pbs_reports.run` |
| `readiness-pack` | 採用済み（ACCEPTED）jobのdry-check受領記録をパック | `rpe_pbs_file_pack` |
| `publication-checks-pack` | 採用済みjobの公開確認の記録をパック | `rpe_pbs_file_pack` |

- 公開（元ファイルの置換・削除）は、従来どおり保守ロック・共有サンプラーロック・partの `OWNER.lock` の下で、`require_ended()` を確かめ直してから行う。稼働側の容量の走査とは重ならない。
- 進み具合は RUN直下の `RUN_LIFECYCLE.json`（`RPE_RUN_LIFECYCLE_V1`）に残す。Q3は `after_job_id` の位置から再開する。時間切れ・ロック待ち・RUNの再開（証拠の変化）で止まった手順は、次の回に続きから行う。
- ロック以外の理由で失敗した手順は、エラーを記録して終わったものとして扱う（同じ証拠のまま繰り返さない）。RUNが再開して閉じ直した場合は、最初からやり直す。済んだ項目は各ツールが飛ばす。
- 台帳にジャーナルが残っているpartでは、`attempt-records-pack` を行わない（その選択はジャーナルを読まないため）。

### 確認と復元

- 状態の確認（読むだけ）：`maintain_rpe_run_lifecycle.py status --molecule <分子ディレクトリ>`
- 保留：`hold --run <RUN> --reason <理由>`、`release --run <RUN>`
- 計算ノードで：`record`（終了の記録だけ）、`waive-hold --run <RUN> --reason <理由> --storage-lock <ロック>`、`pass --molecule <分子> --storage-lock <ロック> [--seconds 600]`
- 復元：
  - Q3証跡：`compact_rpe_pbs_q3_results.py --restore`
  - パック（試行記録・PF作業領域・受領記録・公開確認）：`sweep_rpe_pbs_ended_storage.py --operation file-pack-restore [--base distributed/q3-readiness]`
  - ROUND_RESULT：`compact_rpe_pbs_reports.py --restore`
  - 別名で残した古い圧縮（`ROUND_RESULT.previous-<中身のSHA-256の先頭16桁>.json.gz`）：記録（`ROUND_REPORTS_PREVIOUS.jsonl`）を確かめ、手で元の名前に戻す。通常のJSONがあるうちは、読み手は通常のJSONを読む。

### 古い圧縮ROUND_RESULTを別名で残す（2026-12-09）

- partを圧縮した後にpartがレポートを書き直すと、古い `ROUND_RESULT.json.gz` と新しい `ROUND_RESULT.json` が並ぶ。読み手は通常のJSONがあればそれを開くので、新しいJSONが現在の結果で、古い圧縮は書き直す前の版である。通常のJSONが無くなると、古い版が現在の結果として読まれてしまう。
- レポートの圧縮（`compact_report`、RUN終了時の `reports` 手順）は、中身の違う古い圧縮を見つけると、読み手が開かない名前 `ROUND_RESULT.previous-<中身のSHA-256の先頭16桁>.json.gz` に移してから、現在のJSONを通常どおり圧縮する。古い圧縮は消さない。
- 移す前に、同じディレクトリの `ROUND_REPORTS_PREVIOUS.jsonl` に、元の名前・新しい名前・圧縮のバイト列と中身のSHA-256・サイズ・更新時刻・現在のJSONのSHA-256を書いて同期する。名前の変更はハードリンクと削除で行い、途中で止まっても次の回に続きから行う。同じ名前に別のファイルがあれば止まる。
- 別名に移すだけの操作 `compact_rpe_pbs_reports.py --retire-previous` もある。通常のJSONを変えないので、終了の判定（`require_ended`）は求めない（保守ロックとpartの `OWNER.lock` は取る）。稼働セッションが前のRUNとして参照しているpartにも使える。

### 稼働版への反映

1段目は共通版に統合しただけで、稼働中のセッションの版は切り替えていない。保守スレッドで動くのは、この版以降で起動したセッションからである。
切替の前に、稼働中の各版が圧縮・パック済みの形式を読めることを確認する（読めない版のセッションが名指ししているRUNは、上の確認で飛ばされる）。

## 2段目：新しいRUNの書き込み形式

新しく始めるRUNだけに適用する。既存RUNは従来の形式のまま読み書きし、読み出し側は両方の形式を読む。
新しい形式は、RUN作成時の設定（`rpe_hchain_scope.resolve()` と `apply_new_scoped_pbs_policy()`）で有効にし、RUNの設定に残す。再開したRUNの設定は変えない。

### 実装したもの（2026-12-09、共通版）

| 対象 | 従来 | 新しいRUN | 設定 |
| --- | --- | --- | --- |
| partの最終ROUND_RESULT | 通常のJSON。RUN終了後に `reports` 手順がgzipにする | 最終版を最初から `ROUND_RESULT.json.gz`（RUN終了後の圧縮と同じ形式・同じ中身）で書き、中間版のJSONを消す | `hchain.compressed_round_reports` |
| H-chainのQ3証跡 | `HCHAIN_RESULT.json.gz`（gzip レベル3） | `HCHAIN_RESULT.json.zst`（zstd レベル3、`ZSTD_JSON_V1`）。採用済み証跡の実測で、gzipの約半分 | `distributed.hchain_zstd_proof` |
| 公開確認の記録 | jobごとのディレクトリと試行ごとのファイル | partごとの追記型の索引 `distributed/publication_checks.jsonl` | `distributed.publication_check_index` |
| dry-checkの受領記録 | jobごとのディレクトリに `READINESS.json`・`CONTROLLER_SCOPE.json` | partごとのSQLite `distributed/q3-readiness.sqlite3` に、同じJSONを圧縮して1行ずつ | `distributed.readiness_record_store` |
| 置き換えられた試行の証跡 | 残る | RUN終了時の整理で削除（既存RUNにも適用） | ― |

- ROUND_RESULT
  - 中間版は従来どおり通常のJSONで書く。ウェーブごとの書き直しを圧縮すると探索が遅くなるため。中間版を縮小版にする設定（`compact_intermediate_reports`）は、新しいH-chain RUNで既に既定だった。
  - 圧縮版の中身は、通常の書き手（`write(compact=True)`）が書くバイト列と同じである。読み手（再開、PBS側の要約・索引、`restore_report`）は既存の圧縮版対応をそのまま使う。
  - ローカルへ引き継いだ子RUN（RomuTail）は、ローカルの読み手が通常のJSONを前提にするので、この設定を外す。
  - `rpe_pbs_recover_unstarted_report.py` は通常のJSONを要るので、圧縮版だけのpartでは先に `compact_rpe_pbs_reports.py --restore` で戻す。
- Q3証跡（zstd）
  - 完了digestは、保存したzstdのバイト列に対して取る。承認時の案（圧縮前のJSONに対して取る）から変えた。digestは受付（HTTPの束、ローカルの一覧）、転送の検証、履歴の再利用など多くの箇所で同じ定義（転送ファイルのバイト列）で再計算しており、一部のファイルだけ展開してから計算すると、経路によって値が変わり、すべての検証側にzstdの展開が要るためである。zstdで書いた証跡は後で再圧縮しないので、旧形式で必要だったgzipバイト列の再現（`ZSTD_LEGACY_GZIP`）は起きない。
  - 固定の旧adapter（`q3_adapter`）や保存用adapter（`q3_storage_adapter`、H6・H8の橋渡し）を使うpartでは設定を外し、従来のgzipで書く。zstd形式で始めたpartを、zstdを書けないadapterで再開することは、part入力の不一致として拒否される（待ち行列の依頼がzstd形式を指定しているため）。
  - zstdの道具が無いホストは、dry-checkで失敗する（評価を始めない）。回収時の「結果あり」の判定と、workerの後送り（deferred）の対象にも新しい名前を加えた。
  - 終了時の `q3-zstd` 手順は、zstdの証跡を扱わない（既に最終形式）。
- 公開確認の記録・受領記録
  - 読み方は従来と同じ（公開確認は再起動時の確認の省略に使う助言的な記録、受領記録は同じjobを再確認するときに前回の観測を引き継ぐ）。判定は従来どおり台帳（`eligibility`）にある。
  - 公開確認の索引は、追記の途中で止まった行を読み飛ばし、次の追記の前に行を閉じる。
  - 終了時の `readiness-pack`・`publication-checks-pack` 手順は、新しい形式では対象が無い。
- 置き換えられた試行（`superseded-proofs` 手順）
  - 対象：workerの試行が `SUPERSEDED`（完了後に制御側が再投入した）で、同じjobの別の試行が採用済み（ACCEPTED）であり、その試行の転送ディレクトリも作業領域（`workspace`。終了RUNの SOURCE 共有が読むことがある）も無いもの。証跡（`RESULT`・`HCHAIN_RESULT`・`FINITE_SUPPORT` とその `.gz`・`.zst`）のうち、リンクが1つだけのものを削除する。
  - 削除の前に、part の `distributed/SUPERSEDED_PROOFS_REMOVED.jsonl` に、試行、パス、サイズ、SHA-256、再投入の記録（`retired_attempt`）を書いて同期する。
  - 試行記録のパックより前に行う（試行の状態を読むため）。

### 見送ったもの・判断待ち

- 1試行のファイルを3つ程度にまとめること（証跡・OUTCOME・試行記録）と、`jobs/`・`transfers/`・`worker/` の3つの名前を1つにすること
  - H4の稼働part（52,147試行）では、1試行あたり約20個の小さなファイル（各4 KiB以上）が並び、合計で約4 GBになる。3つの名前は同じファイル（ハードリンク）なので、名前を減らしても容量はほとんど減らない。
  - ファイルの数を減らすには、worker・adapterの出力と、転送の束・完了digest・回収の判定・履歴の再利用など、名前で読む多くの箇所を同時に変える必要がある。誤ると採用の判定に関わるので、今回は実装していない。
- `reports/<part>/` の複製をやめること
  - 制御側の集約が、ゲートウェイ経由でこの名前の要約（`compact_block_report`）を読む。制御側とPBS側の版の組合せごとに動作を確かめる必要があるため、今回は実装していない。
- RUNごとのSOURCE作業ツリーを持たないこと：効果が小さく、固定SOURCEの確認に関わるので見送った。
- 終了partに古い `ROUND_RESULT.json.gz` と新しい `ROUND_RESULT.json` が並ぶ件（H6 e992、H8 590bの2part）
  - `reports` 手順が「Packed PBS report differs」で止まる原因だった。
  - H8 590bでは、新しい最終版（通常のJSONで226 MB・625 MB）が古い最終版の中身（圧縮で681 MB・541 MB、展開すると数GB）より小さく、新しい版が古い版の内容を含むとは限らない。
  - ユーザーの判断（12/9）により、古い圧縮は消さずに別名で残す（上の「古い圧縮ROUND_RESULTを別名で残す」）。中身を比べて古い圧縮を消すかは、必要になったときに判断する。

## 3段目：封印と計測（予定）

- 整理が終わったRUNを封印する。全ファイルの一覧とSHA-256、容量の小計を `RUN_SEAL` に残し、以後は書き込まない。
- 容量計測は封印済みRUNの小計を再利用し、走査しない。封印が壊れた（ファイルが変わった）ときだけ測り直す。
- 封印の前後で、実際に減った容量を計測で確かめる。

## 保留・後回しにしたもの

- 安全弁（容量が上限に近づいたときの自動停止の見直し）は、全体の空き容量が十分にあるので保留（ユーザー指示、2026-12-09）。
- QUEUE台帳と PROGRESS の圧縮は、読み出し側の対応が要るので2段目でも見送った。

## 安全条件

- 科学条件、固定SOURCE、既存結果、試行の所有、物理予約、STOPを変えない。
- 整理は終了と回収を確認できたものだけを扱う。圧縮・パックは、計算ノードの一時領域で照合してから公開し、元のファイルを消すのは公開が確定した後である。
- 異常終了したセッションの記録（`SESSION_END` など）は書き換えない。
- ログインノードでは整理を実行しない。保守スレッドと `record`・`waive-hold`・`pass` は割当済みの計算ノードで動く。
