# 独立PBS探索のRUN保存データの管理

2026-12-09 作成。終了したRUNの保存データを、何を残し何を整理するかの区分、RUNの終了状態、整理の時点、保存形式の4点から見直す。
実装は3段階に分ける。1段目（終了状態の管理と、RUN終了時の整理）は共通版に入っている。2段目（新しいRUNの書き込み形式）は一部を共通版に入れた（下の「2段目」）。3段目（封印と計測）も共通版に入れた（下の「3段目」）。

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
| RUNの終わり | 終了の確定→圧縮・パック・置き換えられた試行の証跡の削除→封印 | 1段目・2段目・3段目 |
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
     - さらに全セッションのコードが16進のアーカイブ形式（HEXZ、下記）を読める場合だけ、`q3-zstd` は16進で書き、`q3-hex` も行う。読めないセッションがあれば、`q3-zstd` は従来の10進のzstdで書く。
     - この確認は180秒ごとに繰り返す。
4. partごとに次の手順を順に行う。どれも既存の終了part用ツールをそのまま使う。

| 手順 | 内容 | 既存ツール |
| --- | --- | --- |
| `q3-zstd` | 採用済みQ3証跡をzstdへ（転送用gzipと旧アーカイブの両方） | `compact_rpe_pbs_q3_results.run` |
| `q3-hex` | 退役済みのzstdアーカイブを16進のHEXZ形式へ書き直す（2026-12-10追加。下記） | `compact_rpe_pbs_q3_results.run`（`hex`） |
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

### Q3証跡の16進形式（HEXZ、2026-12-10）

ユーザー承認（2026-12-10）：人が直接読まなくてよい既存データを、大きく減らせる形式に変える。分担は、新しいRUNの書き出しをチャット12、既存データの変換をClaude Code（チャットA）とする。

- 背景：H-chainの証跡（`HCHAIN_RESULT`）は中身の98%が10進の巨大な整数（厳密な分数の分子・分母）である。分母の多くは2のべき乗なので、16進にすると末尾が0の連続になり、圧縮が大きく効く。
  - H6の稼働RUN（ff16）の証跡40件で計測：今のgzip 21.7 MB → 10進のままzstd-19で9.4 MB → 16進＋zstd-19で5.4 MB（今の25%）。
- 形式（`trottertracks/rpe_q3_retention.py`）
  - `RPE_Q3_PROOF_HEXZ_V1`・`RPE_Q3_PROOF_HEXZ_LEGACY_GZIP_V1`・`RPE_Q3_PROOF_HEXZ_FILES_V1`。それぞれ `ZSTD`・`ZSTD_LEGACY_GZIP`・`ZSTD_FILES` と同じ並べ方で、zstdの前に、先頭が0でない20桁以上の10進の数字の並びを、制御文字 `\x01`・`\x02` で囲んだ16進に置き換える（`hex_digits`）。読むときは逆に戻す（`decimal_digits`）。JSONの文字列は生の制御文字を含まないので、戻した結果は元のバイト列と完全に一致する。含むものは置き換えない。
  - zstdのレベルは19。ファイル名は `.hex.zst`。
  - 変換は、元のバイト列を完全に再現できること（記録したSHA-256と、採用時の完了digest）を、計算ノードの作業領域で確かめてから公開する。古いzstdの塊は、新しい記録を書いた後にだけ消す。途中で止まった場合は次の回に続きを行う。
  - 大きな整数の10進・16進の変換は、Python 3.11の桁数制限と2乗の時間を避けるため、半分ずつ分けて行う（10進への変換はCPython 3.12と同じ方法。`rpe_method_optimizer._outcome_text` と同じ）。
- 変換の本体は `trottertracks/rpe_hexz.py`（プロジェクト内の他のモジュールを読み込まないので、単独でpyzに入れられる）。新しいRUNの書き出し（チャット12）にも使う。
  - `encode(data)`：HEXZの塊（zstdの1フレーム）を返す。元に戻ることを確かめてから返す。区切りの制御文字を含むデータは `ValueError`。
  - `decode(frame)`：元のバイト列を返す。
  - `write_file(path, data, mode=None)`：`path` を新しく作って書く（既存のファイルは置き換えない）。`read_file(path)`：元のバイト列を返す。
  - 拡張子は `.hexz`。読み取り能力の確認用の文字列は `SCHEMA = 'RPE_HEXZ_V1'`。
  - 転送ファイルとして書いた場合、完了digestは保存したバイト列（`.hexz` の中身）に対して取る（`.zst` と同じ。前述）。
- 読む側：`retained_proofs` と `RetainedProof.open` が新しい形式を読む。転送の検証キャッシュは、前の検証器のものを引き続き使う（`COMPATIBLE_TRANSFER_VALIDATORS`）。履歴の封印（`HISTORY_SEAL_VERSION`）も、元のバイト列を変えないので版を上げない。
- 寿命管理
  - 新しく整理するRUNでは、`q3-zstd` が直接16進で書く。
  - 既に封印したRUNは、`q3-hex` のために開き直し、終わったら封印し直す（変わらないファイルのダイジェストは再利用する）。読み手のセッションが16進を読めないうちは、封印したままにして日々の照合を続ける。
- 稼働中のRUNが読むRUNの変換は、全セッションに新しい読み取り側が配備されてから自動で始まる（`reads_schemas` の確認による）。
- 対象外（今回）：新しい形式のRUNの転送証跡（`HCHAIN_RESULT.json.zst`）は、転送digestがzstdのバイト列に掛かるため変換しない。新しいRUNでは書き出し側（チャット12）が16進で書く。

### 稼働中のRUNの確定済み証跡（HEXZ、2026-12-10）

ユーザー承認（2026-12-10）：稼働中のRUNを止めずに、確定済みジョブの証跡をHEXZにする。まず別プロセスで少数を試し、問題がなければストレージworkerに組み込む（次の版更新に同梱）。

- 背景：版更新は同じRUNのまま続くので、稼働中のRUNは終わらない。新しいRUNの書き出し（`hchain_hexz_proof`）はRUNの開始時に決まるため、今のRUNの証跡はgzipのまま増え続ける。
- 実装：`scripts/compact_rpe_pbs_q3_results.py` の `--live`（`run(..., live=True)`。`--zstd --hex` が必要）。
  - 対象のパート：コントローラがこのホストで動いている（`local_live_owner`）。キューはWALのSQLiteなので、ほかのホストからは開かない。
  - 対象の行：`ACCEPTED`、採用済み（`adopted_epoch`あり）、準備ジョブ以外（`live_rows`）。コントローラの再起動時に転送を公開し直すのは未採用の行だけなので、採用済みに限れば公開処理と競合しない。採用はジョブの `OUTCOME.json` を読み終えている。
  - 確定の条件（`settled_live_attempt`）：workerが同じジョブ・試行で `TRANSFERRED` を記録してから30分以上たっている、`workspace` がない、ジョブの `OUTCOME.json`・`PROCESS_RETURN.json` が公開済み。証跡の3つのリンク（転送・ジョブ・worker）が同じ実体であることは、終了RUNと同じく変換の側で確かめる（遅延証拠で届いた証跡はリンク数が合わず、変換しない）。
  - `OWNER.lock` はコントローラが持ったまま。公開の直前に、メンテナンスロックの下でキューの行を読み直し、行が変わっていればその試行は変えない（`LIVE_OWNER_CHANGED`）。
  - 読む側：コントローラは受理後に証跡を読まない（`OUTCOME.json` だけ）。証跡を読む履歴・inventoryは `retained_proofs` を通り、元のgzipのバイト列を再現する（ef65937758以降）。
  - 結果に `not_local`（別ホストのパート）、`unsettled`（未確定で見送った行）、`next_job_id`（次の回の開始位置。最後の行まで見たらNone）を返す。
- ストレージworker：`run_live_proof_maintenance`（`scripts/run_rpe_pbs_storage_worker.py`）。保存方針に `live_q3_hexz: true` がある場合だけ動く（既定では動かない）。1パートにつき1回4000行（`LIVE_PROOF_ROWS`）、続きの位置をプロセス内に持つ。結果は `STORAGE_LIVE_PROOFS.json`。
- 試験（H8 667e のパート e9c8、ノード006、2026-12-10）：キュー先頭の40行を変換した。失敗0、22秒、削減17.3 MB・新たな保持4.7 MB（1件あたり約73%減）。変換した40件は読み取り照合ですべて一致し、コントローラは変換後も投入・採用を続けた。
- 代償：HEXZの照合は1件あたり平均0.18秒で、gzipの0.011秒の約16倍かかる。照合キャッシュは変換で使えなくなるので、変換したジョブは次に全件を照合するときに一度ずつ遅くなる（H8の約9万件なら全体で約4時間）。全件の照合は、RUNを終えるとき・新しいRUNが前のRUNの履歴を取り込むとき・同じRUNの版更新での使用回数の数え直し（961e7f52bfで省く）に行う。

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
  - 3つの名前は同じファイル（ハードリンク）なので、名前を減らしても容量はほとんど減らない。効くのはファイルの数である。
  - ファイルの数を減らすには、名前で読む多くの箇所を同時に変える必要がある。誤ると採用の判定に関わるので、実装していない。設計案は下の「残りの設計案」。
- `reports/<part>/` の複製をやめること：設計案は下の「残りの設計案」。
- RUNごとのSOURCE作業ツリーを持たないこと：効果が小さく、固定SOURCEの確認に関わるので見送った。
- 終了partに古い `ROUND_RESULT.json.gz` と新しい `ROUND_RESULT.json` が並ぶ件（H6 e992、H8 590bの2part）
  - `reports` 手順が「Packed PBS report differs」で止まる原因だった。
  - H8 590bでは、新しい最終版（通常のJSONで226 MB・625 MB）が古い最終版の中身（圧縮で681 MB・541 MB、展開すると数GB）より小さく、新しい版が古い版の内容を含むとは限らない。
  - ユーザーの判断（12/9）により、古い圧縮は消さずに別名で残す（上の「古い圧縮ROUND_RESULTを別名で残す」）。中身を比べて古い圧縮を消すかは、必要になったときに判断する。

### 残りの設計案（2026-12-09）

承認された方針のうち、次の3つの設計案である。案A1と案Cは12/9に承認され、実装した（下の「案A1・案Cの実装」）。案A2と案Bは未承認で、案A1・案Cの結果を見て判断する。

- 1試行のファイルを3つ程度にまとめる（試行確定時に記録をまとめる）
- 置き場所を1か所にする
- `reports/<part>/` の複製をやめる

#### 実測（12/9、読むだけ。各partから80jobを無作為に抜き取り）

| part | 転送済みjob | 1jobのファイル数 | 証跡以外の小さいファイル（1jobあたり） | うち転送側と共有 / worker側だけ / jobs側だけ | 証跡（Q3 1jobあたり） | partの小さいファイルの見込み |
| --- | --- | --- | --- | --- | --- | --- |
| H4 `01ce` / `dbd9` | 53,115 | 約33 | 約189 KB | 約86 / 約97 / 約6 KB | 約500 KB（gzip） | 約10 GB |
| H6 `ff16` / `dbd9` | 68,893 | 約31 | 約141 KB | 約87 / 約50 / 約4 KB | 約460 KB（gzip） | 約9.7 GB |
| H8 `667e` / `e9c8` | 15,447 | 約36 | 約224 KB | 約131 / 約80 / 約13 KB | 約300 KB（gzip） | 約3.5 GB |

- 容量はファイルごとの実割当（`st_blocks`）で、同じファイル（同じinode）は1回だけ数えた。小さいファイルは中身が数百バイトでも、1つあたり平均約6 KBの割当になる。
- 1試行の小さいファイルを1つのtar＋zstd（レベル3）にまとめると、実割当の約1〜1.5割になった（40jobの抜き取り。H4：約195 KB→約22 KB、H8：約181 KB→約27 KB）。

#### 今の構成

- 3つの名前のうち、転送の束（H-chainのQ3で約19ファイル）は同じファイル（ハードリンク）である。容量は1つ分しか使わない。
  - workerの作業場所から `distributed/transfers/<job>/<attempt>/` へのリンクは、受付の前の受け渡し（`install_local_result`）で作る。
  - そこから `jobs/<method>/<job>/` へのリンクは、受付の後の公開（`publish_staged_files`）で作る。
  - ほかに、PBS側の書き出し（`independent-search/jobs/<method>/<job>/` の REQUEST・OUTCOME・PROCESS_RETURN）もリンクである。中央はゲートウェイ経由でこの3つを取りに来る。
- worker側だけのファイルが約10個ある。`ASSIGNMENT.json`、`WORKER_PROFILE.json`、`ORIGINAL_REQUEST.json`、`WORKER_STATE.json`、`SUPERVISOR_*`、`WORKER_LAUNCH.json`、`SCIENTIFIC_STARTING.json`、`PBS_ATTEMPT_OWNER.json`、ロックとログである。準備jobでは、worker側のファイルは転送側と別のファイル（コピー）になる。
- 既にある整理は次の2つで、今回の案はこれらを広げる。
  - 稼働中の保存側の保守（`reclaim_transferred_attempt`）：転送の後に `_dry_check` と準備の複製を消し、1つしかリンクの無い複製を `jobs/` へのリンクに置き換える。
  - RUN終了時の `attempt-records-pack`：worker側だけの記録を256試行ずつパックする。

#### 名前で読む箇所（変更が要る範囲）

- 受付後の試行のファイルを名前で読む箇所：
  - 制御側の取込み：OUTCOME・REQUEST
  - 再開時のCPU・メモリの学習：`Q3_EXECUTION_RESOURCES.json`・`PROCESS_RETURN.json`・`OWNED_RESOURCES.json`
  - 時間の集計：`JOB_STAGES.jsonl`・`TRANSPORT_TIMING.jsonl`・`LAUNCH.json`
  - 回収と再試行の判定：jobのディレクトリ、転送ディレクトリ、`attempt-history`
  - PBS側の書き出しと、ゲートウェイ経由の中央への取込み
  - 前のRUNの履歴の再利用（`rpe_hchain_pbs_history.py`）：転送ディレクトリから完了digestを再計算して照合する
  - 準備成果の再利用
  - 保守ツール：証跡のzstd化は、3つの名前（`st_nlink == 3`）を前提にしている
- 完了digestを再計算する箇所：
  - worker
  - 受付（HTTPの束とローカルの一覧）
  - 保存側の受領確認
  - PBS側の書き出しの確認：起動用に同梱した複製のコードを使う
  - 証跡の保存形式の変換
  - 履歴の再利用
  - 停止したRUNの回収
- workerの再起動：全試行の `ASSIGNMENT.json` を探し、`WORKER_STATE.json` を読む。終端の目印には `WORKER_PROFILE.json` などの9つの名前の属性を使う（一致しなければ、従来どおり記録を読み直す）。
- worker・受付・台帳・制御側のコード（W・C・ST・OC）は、バイト列で版が固定されている（`source_manifest`）。変えるには新しい版を配布する必要がある。PBSの起動用には、workerと受付の複製（`_collection_q3_worker`・`_pipeline_q3_coordinator`）も同梱している。

#### 案A：受付後の試行のworker側記録を、稼働中にまとめる（稼働中のRUNにも効く）

- 対象：次の条件をすべて満たす試行。
  - 台帳で採用済み（ACCEPTED）
  - workerの状態が転送済み（TRANSFERRED）
  - 作業領域が無い
  - 受付から一定時間（例：30分）たった
- まとめ方：既存のファイルパックの形式（zstd tar＋各ファイルのSHA-256のマニフェスト）で、256試行ずつまとめる。元に戻すには、既存の `file-pack-restore` を使う。
- 行う場所：保存側の保守スレッド。最適化本体の処理経路には入れない。RUN終了時の `attempt-records-pack` は、残ったファイルを従来どおりまとめる（パック済みの試行を飛ばす仕組みは既にある）。
- 2段階に分ける。

| | A1：保守の変更だけ | A2：workerの変更も行う |
| --- | --- | --- |
| まとめるもの | 受付後に稼働中のコードが読まないworker側だけのファイル：`ORIGINAL_REQUEST.json`、`SUPERVISOR_LAUNCH.json`、`SUPERVISOR_STARTED.json`、`SCIENTIFIC_STARTING.json`、`WORKER_LAUNCH.json`、`PBS_ATTEMPT_OWNER.json` | A1に加えて、workerの再起動が読む `WORKER_PROFILE.json`・`ASSIGNMENT.json` など |
| 残すもの | workerの再起動が読むファイル（`ASSIGNMENT.json`、`WORKER_STATE.json`、`WORKER_PROFILE.json`、`PREPARATION_OBSERVATION_ACK.json`）と、転送側と共有のファイル | `WORKER_STATE.json` と、終端の試行の小さな要約 |
| 変える箇所 | `rpe_pbs_file_pack.worker_record_attempts`（稼働中用の選び方）、保守スレッド（`run_rpe_pbs_storage_worker.py`） | A1に加えて、workerの再起動（終端の試行を要約から読む）。workerは版が固定されているので、新しい版の配布が要る |
| 効果の見込み（パックの分を引いた値） | H4 `dbd9` で約1.4 GB、H6 `ff16` で約1.5 GB、H8 `e9c8` で約0.35 GB | A1に加えて、H4で約1.7 GB、H6で約1.1 GB、H8で約0.3 GB |
| 危険度 | 低い | 中 |

- 1jobあたりの内訳（実割当、80jobの平均）：
  - H4：`WORKER_PROFILE.json` 約20 KB、`ASSIGNMENT.json` 約17 KB、`ORIGINAL_REQUEST.json` 約10 KB、ほかの4 KBのファイルが6つ
  - H6・H8も同じ構成で、`WORKER_PROFILE.json` と `ASSIGNMENT.json` がやや小さい
- 稼働中の読み手の確認：
  - workerの再起動は、全試行の `ASSIGNMENT.json` と `WORKER_STATE.json` を読む。自動の割当方式では、転送済みの試行についても `WORKER_PROFILE.json` を読む（`_terminal_summary`）。
  - 終端の目印には9つの名前の属性を使う。そのうちworker側だけのものが4つある（上の「残すもの」）。
  - A1でまとめる6つのファイルは、調べた範囲では、受付後に稼働中のコードが開かない。実装の前に、稼働中の版でworkerの再起動と制御側の再開の試験を行って確かめる。
- 稼働中のRUNに効かせるには、保存側の保守の版を切り替える必要がある（切替はユーザー／Codexの判断）。

#### 案B：受付後は1試行を3つにまとめる（新しいRUNだけ）

- 受付と公開が済んだ後の形：
  - `jobs/<method>/<job>/` に、REQUEST.json・OUTCOME.json・証跡を通常のファイルで残す。
  - ほかのファイルは、転送側と共有の診断ファイルもworker側の記録も、1つの試行記録（例：`ATTEMPT_RECORD.<attempt>.tar.zst`、各ファイルのSHA-256付き）にまとめる。
  - `distributed/transfers/<job>/<attempt>/` と `worker/<job>/<attempt>/` の名前を消す。
  - 転送中の受け渡しの手順は変えない。
- 台帳から参照：台帳の `detail` に試行記録の名前とSHA-256を書く。台帳の列は増やさない。
- 読み方：
  - 試行のファイルを名前で読む箇所（上の一覧）をすべて、通常のファイルと試行記録の両方を読む1つの関数に置き換える。
  - 完了digestは、試行記録の各ファイルのバイト列から同じ値を再計算できる。
  - 3つの名前を前提にした保守ツールも、新しい形に対応させる。
- 版の組合せ：
  - W・C・ST・OCと、起動用の複製を新しい版にする。
  - 新しい設定（例：`distributed.attempt_record_v1`）をRUN作成時に入れ、依頼にも刻む（`hchain_proof_storage` と同じ）。そのため、古い版で再開しようとすると依頼の不一致として拒否される。
  - 新しい形のRUNを前のRUNとして読むセッションも、新しい版である必要がある。古い版のセッションが新しい形のRUNを名指ししたら止める確認を入れる。
- 効果の見込み（案A1・A2に加えて）：H4で約3 GB、H6で約4 GB、H8で約1.6 GB。
- 危険度：高い。採用の判定・回収・履歴の再利用に関わり、変える箇所が多い。

#### 案C：`reports/<part>/` の複製

- 今の扱い：
  - これは単なる複製ではない。PBS側の書き出し（`_block_reports`）が、partのROUND_RESULTから集約用の縮小版（`compact_block_report`。`resume_records` を除く）を作って書く。
  - 制御側は、ゲートウェイ（ログインノード）経由でこれを取りに来る。改訂番号が変わると取り直す。
  - 稼働partでは、H6 `ff16` で1.67 GB、H4 `01ce` で680 MBある。
- 制御側がpartのROUND_RESULTを直接読む形（複製をやめる）は勧めない。理由は次のとおり。
  - partの全体版は大きく、中間版はウェーブごとに書き直されるので、転送が増える。
  - 縮小を制御側かゲートウェイ（ログインノード）で行う必要がある。
  - PBS側のパスが中央の `resume_records` に入らないようにする変更も要る。
- 代わりの案：縮小版を圧縮して書く。
  - H4 `01ce` の縮小版の先頭256 MBで測ると、gzip（レベル3）で元の約22%（約9秒）、zstd（レベル3）で約21%（約1秒）になった。H6 `ff16` なら、1.67 GBが約0.36 GBになる見込みである。
  - 書くたびに圧縮するので、探索を遅くしないようzstdを使う。`block_report_format` を3に上げる。
  - ゲートウェイは圧縮したバイト列をそのまま渡し、制御側が展開する。ログインノードでは圧縮・展開をしない。
  - 変える箇所：
    - PBS側の書き出しと、`COVERAGE.json` の大きさ
    - ゲートウェイの `offline_report` の許可名
    - 制御側の取得と、`rpe_pbs_file_assignment.py` の複写
  - 版の組合せ：形式3は、新しい制御側とゲートウェイでしか読めない。そのため、ゲートウェイの版を確かめて、古い組合せでは形式2のまま書く。
- 後で行う案：RUN終了後、制御側が最終版を取り込んだことをPBS側で確かめられるようにしてから、複製を消す。

#### 勧める順序

1. 案A1：保守の変更だけで済み、稼働中のRUNにも効く。
2. 案C：PBS側・ゲートウェイ・制御側の小さな変更で済む。
3. 案A2と案B：workerや受付の版を変える必要がある。案Bは新しいRUNだけに効き、変更が大きい。案A1・案Cの結果を見てから判断する。

「置き場所を1か所にする」は、案Bで受付後に実現する。転送中の受け渡しの名前は、受付の照合に使うので残す。

### 案A1・案Cの実装（2026-12-09、共通版）

ユーザーの承認（12/9「A1とCで進めて」）による。どちらも共通版に入れただけで、稼働中のセッションの版は切り替えていない。

#### 案A1：稼働中のpartの起動記録のパック

- 対象（`rpe_pbs_file_pack.live_record_attempts`）：稼働中のRUNのpartで、次をすべて満たす試行。
  - partのキュー（`distributed/QUEUE.sqlite3`、読み取り専用で開く）で、jobが ACCEPTED で、その採用された試行そのもの
  - workerの状態が TRANSFERRED で、`WORKER_STATE.json` の更新から30分以上たっている
  - 作業領域（`workspace`）が無く、`ASSIGNMENT.json` のjob・試行が一致する
- まとめるファイル（`LIVE_RECORD_NAMES`）：`ORIGINAL_REQUEST.json`、`SUPERVISOR_LAUNCH.json`、`SUPERVISOR_STARTED.json`、`SCIENTIFIC_STARTING.json`、`WORKER_LAUNCH.json`、`PBS_ATTEMPT_OWNER.json` のうち、リンクが1つだけの通常のファイル。
  - `ORIGINAL_REQUEST.json` は、依頼が `REFERENCE_ORIGINAL_REQUEST_V1` の形式で中身が依頼と一致するときだけまとめる（結果の束が省いたもので、完了digestに入っていない）。それ以外は残す。
  - ほかの5つは、結果の束から除く名前（`_TRANSFER_OMIT`）なので、完了digestに入らない。
- 読み手の確認（共通版のコード全体と、稼働中の版 `4339868f4d`・`5569ac1a08`・`7813bef5ba`）：これらの名前を開くのは、起動中・中断・UNKNOWNの試行を扱う箇所（回収、再試行の判定、中断の証明、起動前の拒否の証明、停止したRUNの回収）と、起動時の処理だけである。採用済みで転送済みの試行では開かない。ゲートウェイの回収（harvest）が読む作業場所は各RUNの `workers/pbs-*` で、partの `worker/` ではない（12/9に計算ノードで確認）。workerの再起動が読む `ASSIGNMENT.json`・`WORKER_STATE.json`・`WORKER_PROFILE.json` などは残す。
- パック（`pack_live_attempt_records`）：既存のファイルパックの形式（zstd tar＋各ファイルのSHA-256のマニフェスト、`<part>/storage-packs/`）で、256試行ずつまとめる。ラベルは `worker-attempts-live:<最初のjob>/<試行>`。
  - 計算ノードの `/tmp` で書いて検査し、公開の直前に各ファイルが変わっていないことを確かめてから元を消す。変わっていれば何も消さない。
  - 1回の保守で、partのキューは1回だけ読み、試行を順に確かめながら256試行たまるごとにパックする（H4 `01ce` のキューは読むだけで約20秒かかる）。停止の要求は試行ごとに確かめ、たまりかけの組はそのまま残す。
  - キューを開くのは、そのpartの制御側がこのノードで動いているときだけである（`local_live_owner`。partの `distributed/ENDPOINT.json` のpidが、このノードでそのpartを引数に持つプロセスであること）。キューはWALのSQLiteで、別のノードから共有ファイルシステム越しに開いてはいけない。同じRUNの別のノードのpart（H8では006と041がそれぞれのpartを動かす）は、`STORAGE_LIVE_RECORDS.json` に `not_local` と記録して、そのノードの保守に任せる。
  - 256試行に満たない残りは待つ。RUN終了時の `attempt-records-pack` が、残りの記録（`ASSIGNMENT.json` など）と一緒にまとめる。
  - プロセスの最初の回に、途中で止まった公開を完了させる。RUN終了時の `attempt-records-pack` も、途中で止まった稼働中のパックを完了させる。
- 行う場所：保存側の保守スレッド（`run_rpe_pbs_storage_worker.py` の `run_live_record_maintenance`）。RUN終了時の整理の後に、自分のRUNのpartに対して行う。
  - 分子の保守ロック（`STORAGE_COPY_RECLAIM.lock`）を待たずに取る。使用中なら次の保守の回に行う。
  - 1回の持ち時間は通常の保守と同じ600秒。使い切れば次の保守の回に続け、終われば30分あける（`LIVE_RECORDS_IDLE_SECONDS`）。
  - 結果は保守の記録と同じ場所の `STORAGE_LIVE_RECORDS.json`。
  - 止めるには、容量の設定（`storage_limit`）に `live_attempt_records: false` を入れる。
- 確認と復元：
  - 1試行の記録を見る：`sweep_rpe_pbs_ended_storage.py --operation attempt-records-show --attempt <試行> --to <空のディレクトリ>`（稼働中のパックとRUN終了時のパックの両方から取り出す）
  - 戻す：`--operation file-pack-restore [--attempt <試行>]`（試行を指定すると、その試行を含むパックをすべて戻す）

#### 案C：`reports/<part>/` の縮小版をzstdで書く

- PBS側（`OfflineSearch._block_reports`）：割当の設定に `pbs.compressed_block_reports: true` があり、zstdがあるとき、縮小版を `ROUND_RESULT.json.zst`（レベル3、検査付き）で書き、通常の `ROUND_RESULT.json` の複製を消す。`block_report_format` は3（中身は形式2と同じ縮小版）。
  - 展開すると、形式2の `ROUND_RESULT.json` と同じバイト列になる。書いた後に `zstd -t` で確かめてから置き換える。
  - 設定が無い割当は、従来どおり通常のJSONで書き、`.zst` を消す。再起動時（`refresh_saved_block_reports`）は、既にあるpartの縮小版も、その割当で書く形に揃える。
- ゲートウェイ：`offline_report` で `ROUND_RESULT.json.zst` を、展開せずにそのまま渡す。`managed_capabilities` に `compressed_block_reports: true` を加えた。
- 制御側：
  - 受け取った `.zst` を `offline-history/reports/<part>/ROUND_RESULT.json` に展開し、`.zst` は消す。中央の読み手（`publish_partition_view` など）は変えていない。
  - 新しい割当の設定に `compressed_block_reports` を付けるのは、独立探索の計画があり、ゲートウェイが対応を示し、制御側の手元にzstdがあるときだけ（`_compressed_block_report_option`）。制御側の設定 `compressed_block_reports: false` で止められる。
  - ファイル割当の回収（`rpe_pbs_file_assignment.py collect_reports`、scp）も、`.zst` を受け取ったら展開する。
- 版の組合せ：
  - 新しい制御側と新しいゲートウェイの組合せでだけ、割当に設定が付く。古い制御側やゲートウェイの組合せでは、PBS側は従来どおり通常のJSONで書く。
  - 古いPBS側は設定を知らないので、従来どおり通常のJSONで書く。
  - 同じRUNで古い版と新しい版の割当が混ざると、再起動のたびに形式が切り替わることがある。そのたびに改訂番号が上がり、制御側が取り直す。どちらの形でも、制御側に届く中身は同じである。

#### 検証（合成データ）

- 案A1：採用済み・転送済みの試行の6つだけがまとまり、まだ転送していない試行、採用されていない試行、別の試行が採用された試行、転送直後の試行、作業領域のある試行、ほかの名前とリンクしているファイル、結果の束が含みうる依頼は残ること。256試行に満たない分は待つこと。RUN終了時のパックが残りの記録をまとめ、取り出しと戻しで全ファイルのバイト列・権限・更新時刻が元に戻ること。途中で止まった公開を次のプロセスが完了させること。パックの途中でファイルが変わったら何も消さないこと。保守スレッドの予定・ロック使用中・持ち時間切れ・エラー・停止の設定。
- 案C：圧縮した縮小版が、展開すると形式2と同じバイト列になること。通常の形との切替で、片方だけが残り、改訂番号が上がること。再起動時に揃えること。ゲートウェイが `.zst` を渡し、知らない名前を拒むこと。制御側が展開して `ROUND_RESULT.json` だけを残すこと。割当に設定が付く条件。ファイル割当の回収での展開。

#### 計算ノードでの確認（読むだけ、2026-12-09）

- 稼働中のpart（H4 `01ce`・H6 `ff16`・H8 `667e`）で、案A1の選び方（コミット `1e552742c6` の `live_record_attempts`）を、H8の割当ジョブの中で実行した（12/9 9時ごろ、`nice 15`）。書き込み・移動・パックはしていない。各partで先頭1000試行まで調べた。

| 分子 | ACCEPTED | 対象の試行の6ファイル（1試行あたり） | キューの読み取り（1回） | 1000試行を調べる時間（キューの読み取り2回を含む） |
|---|---|---|---|---|
| H4 | 53,573 | 28,672 B | 19.96秒 | 111.8秒 |
| H6 | 69,541 | 24,576 B | 11.76秒 | 97.2秒 |
| H8 | 17,364 | 24,576 B | 1.71秒 | 5.9秒 |

- 調べた試行はどれも6つのファイルがそろい、`ORIGINAL_REQUEST.json` は正準形だった（残すものは0）。上の大きさは割り当てブロック単位の値である。
- この確認でキューの読み直しが重いと分かったので、パックはキューを1回の保守で1回だけ読む形にした。
- 注意（12/9 16時に判明）：この確認は006から、別のノード（H4は005、H6は019）で動くpartのキューを読んでいた。WALのSQLiteを別のノードから読んではいけない。読み取り中と前後の時間帯に、H4・H6で `database is locked` による保留が記録されているが、前後にも同じ程度に出ており、この読み取りとの関係は判別できない。壊れたDBや制御側の停止は無い。以後、案A1はこのノードのpartだけを読む（上記）。

#### 稼働版への反映（未実施）

- 案A1を稼働中のRUNに効かせるには、保存側の保守（起動用のlauncherと、転送用のコード）の版を切り替える必要がある。
- 案Cには、PBS側・ゲートウェイ・制御側の3つとも新しい版が要る。
- 切替はユーザー／Codexの判断による。切り替えた後、`STORAGE_LIVE_RECORDS.json` と、`reports/<part>/` の大きさで効果を確かめる。

## 3段目：封印と計測

2026-12-09 実装（共通版）。承認された方針のとおり、整理が終わったRUNを封印し、容量計測は封印済みRUNを測り直さない。稼働中のセッションの版は切り替えていない。保存側の保守がこの版以降で動くようになってから働く。

### 封印の中身

`<RUN>/RUN_SEAL/` に置く（`trottertracks/rpe_run_seal.py`）。

| ファイル | 中身 |
| --- | --- |
| `MANIFEST.jsonl.gz` | RUNの全項目の一覧。1行に1項目で、名前順・深さ優先の順に並ぶ。ファイルは大きさ・更新時刻・inode・SHA-256、シンボリックリンクはリンク先を持つ |
| `SEAL.json`（`RPE_RUN_SEAL_V1`） | 終了の証拠、変更印（`STORAGE_HISTORY_MUTATION.lock`）の識別、整理の前と後の容量（実割当）、減った量、件数、一覧のSHA-256、手順のエラーの数、封印の時刻 |
| `VERIFIED.json` | 最後に一覧を照合した時刻 |
| `PARTIAL.jsonl` | 一覧を書いている途中のもの（時間切れの後に続きから書く） |
| `BROKEN.json` | 照合で見つかった変化。次の回に封印し直す |

- 一覧に入れないもの：`RUN_SEAL/` 自身、寿命管理の進み具合 `RUN_LIFECYCLE.json`、変更印。どれも封印の後にも書かれうるため。
- 容量は、容量計測が終了RUNの小計に使うのと同じ数え方（`_parallel_used_bytes`）で測る。
  - 整理の前：寿命管理がそのRUNに最初に手を付けるとき（`RUN_LIFECYCLE.json` の `bytes_before`）。
  - 整理の後：封印するとき。`SEAL.json` は測った後に書くので、計測側はその分の割当を足す。

### 封印の手順（寿命管理の最後の段階）

すべての手順が終わったRUN（`RUN_LIFECYCLE.json` の `complete`）に、`maintain_rpe_run_lifecycle.py` の pass が続けて行う。

1. 一覧を書く。ファイルは読んでSHA-256を求める。前の一覧があれば、大きさ・更新時刻・inodeの同じファイルはそのダイジェストを使う。ハードリンクで同じファイルを指す別の名前（同じ装置・inode・大きさ・更新時刻・変更時刻）は、最初の名前で求めたダイジェストを使い、読み直さない（実運用の H4 では、名前の数が実体の約3〜7倍あった）。大きさ 0 のファイルは読まずに空のダイジェストを付ける。読めないファイル（権限が無いもの）は、ダイジェスト無しで `e: "EACCES"` を付けて載せ、件数を `SEAL.json` の `unreadable_files` に残す。メタデータの照合はこの項目も対象にする。1,000項目ごとに同期して進み具合を残すので、時間切れの後も続きから書ける。
2. 一覧をgzipにして置く。
3. 照合と計測を同じ回で行う。
   - RUNを一覧と照らし合わせる（メタデータだけ）。違えば一覧を書き直す（`SEAL_LIST_CHANGED`）。
   - 進み具合を最後に書いた後、変更印を記録して容量を測る。測る間に変更印や終了の証拠が変われば、やり直す。
4. `SEAL.json` を変更印を通さずに書く。以後、寿命管理はこのRUNに変更印を通した書き込みをしない。

- RUNを読む稼働セッションがあっても封印はできる（RUNのファイルは変えず、`RUN_SEAL/` だけに書く）。
- 封印は、終了の証拠（`RUN_END.json` を含む）と変更印が封印したときのままである間だけ有効である。運用者の `hold` など変更印を通す書き込みや、RUNの再開で無効になり、次の回に封印し直す。

### 容量計測での利用

- `rpe_worker_storage.sealed_run_bytes`：終了RUNの小計を読むとき（`_read_ended_storage_subtotals`）、次をすべて満たす封印があれば、封印の容量（＋封印の記録の割当）を使い、そのRUNを測らない。
  - 計測側の終了の証拠と変更印が、封印に記録したものと同じ
  - 一覧の照合が7日以内（`RUN_SEAL_TRUST_SECONDS`。ノードの時計のずれは1時間まで許す）
- 封印済みのRUNは、20分ごとの測り直し（`HISTORICAL_STORAGE_RECHECK`）の対象にならない。空き容量の減少の補正（`historical_free_loss_bytes`）にも入れない。
- 保存側の保守の終了RUNの巡回（`STORAGE_ENDED_CLEANUP.json`）は、同じ終了の証拠で前の巡回が何も減らせず（`made_progress` が false）、その後に封印されて封印が有効なRUNを飛ばす。巡回は何も変えなくても変更印を書くため、飛ばさないと封印が無効になり、測り直しと封印し直しが繰り返される（実運用の H4 で、封印した2つのRUNがこの巡回で無効になった）。飛ばした数は結果の `ended_namespaces_sealed_idle` に残す。まだ巡回していないRUNや、前の巡回で減らせたRUNは従来どおり巡回する。
- 上限に近いときの全体の計測（ハードリンクの重複を除く）は、従来どおり全部を測る。

### 照合（毎日）

- 寿命管理の pass は、整理するRUNが無いとき（ほかのRUNが読み手待ちのときを含む）、照合が最も古い封印済みRUNを1つ、1日に1回照合する。読むのはメタデータだけで、ハッシュは求めない。
  - 一致：`VERIFIED.json` に時刻を書く（変更印は通さない）。
  - 不一致：`BROKEN.json` を変更印を通して書く。計測側はそのRUNを再び測り、寿命管理は封印し直す（変わらないファイルのダイジェストは再利用する）。壊れた記録は `RUN_LIFECYCLE.json` の `seal.breaks` に残す。
- 変更印を通さない書き込み（手作業、SQLiteの一時ファイルなど）は、照合までの最大1日、計測に入らない。上限に近いときの全体の計測には入る。

### 確認

- `maintain_rpe_run_lifecycle.py status --molecule <分子>`：RUNごとに `sealed`、`bytes_before`、`bytes`、`verified_epoch`（封印前は `seal_phase`）。
- `pass --molecule <分子> --run <RUN> --storage-lock <ロック>`：1つのRUNだけを整理・封印する（終了後の手順書で使う）。
- 一覧の読み方：`gzip -dc RUN_SEAL/MANIFEST.jsonl.gz`。

## 保留・後回しにしたもの

- 安全弁（容量が上限に近づいたときの自動停止の見直し）は、全体の空き容量が十分にあるので保留（ユーザー指示、2026-12-09）。
- QUEUE台帳と PROGRESS の圧縮は、読み出し側の対応が要るので2段目でも見送った。

## 安全条件

- 科学条件、固定SOURCE、既存結果、試行の所有、物理予約、STOPを変えない。
- 整理は終了と回収を確認できたものだけを扱う。圧縮・パックは、計算ノードの一時領域で照合してから公開し、元のファイルを消すのは公開が確定した後である。
- 異常終了したセッションの記録（`SESSION_END` など）は書き換えない。
- ログインノードでは整理を実行しない。保守スレッドと `record`・`waive-hold`・`pass` は割当済みの計算ノードで動く。
