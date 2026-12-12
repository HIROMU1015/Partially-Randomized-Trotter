# Repository guidance for Codex

## RomuTailのH4 RPE探索

- 利用者は探索の範囲や開始・停止・再開をCodexへ指示する。通常入口のStart・Resumeを実行する担当はCodexとする。利用者にコマンドやスクリプトの直接実行を依頼しない。回収・照合・容量整理の常設処理は新規計算の投入や再試行を行わない。
- 詳細は[H4 RPE分散探索の運用ルール](docs/research/rpe_distributed_operations.md)を参照する。

## H-chain最適化の分子間の改善共有（利用者指示、2026-12-07 JST）

- H4・H6・H8などのRPE最適化で中央制御・最適化器・ワーカーの修正を行う際は、実装前に他の分子が実際に使用中の中央制御・ワーカー・運用設定と、関連する最新版・作業ブランチを確認する。Gitの最新版と稼働中の固定版を区別し、他チャットで進行中の改善も取りこぼさないようにする。
- 他分子で解決済みの同種の問題や、タスク配分・資源管理・回収・計算の高速化で再利用できる改善を確認し、互換性のある共通実装を使う。
- H-chain最適化の実装・修正は、他分子でも利用できる形にして、検証後に公開共通ブランチ `codex/rpe-common-hchain-fleet-20261126` へ必ず統合する。各RUNの固定科学SOURCE・入力・数値精度・探索条件・既存実行契約を維持する。稼働版への反映と計算ノードの解放は利用者の指示に従い、他チャットの未確定作業を保全する。
- 通常の作業報告に、確認した他分子の稼働版または確認できなかった理由、再利用・統合した改善、意図的に保留した差分を簡潔に記載する。専用の管理台帳や追加承認手続は作らない。

## Repository entry point

Before interpreting files by name, read `PROJECT_MAP.md`. It classifies the
library, runners, tests, evidence artifacts, research documents, presentation
material, and historical files.

Use these source-of-truth priorities:

1. current synthesis and normative research documents under `docs/research/`;
2. `VALIDATION_STATUS.md` and `artifacts/validation_manifest.json` for evidence status;
3. validation-specific documents and machine-readable artifacts for numerical claims;
4. dated research notes for decision history;
5. presentation plans, old protocols, notebooks, and implementation prompts only as context.

Do not treat `BentoSlide構成案*.md`, `Partial Randomized Study Protocol.md`,
`codex-inst.md`, `README_partial_randomized_pf.md`, or
`abe_trotter_project.ipynb` as the current project specification.

## Research-material tasks

When asked to explain this project or create slides, reports, summaries, or other
research-sharing material, start by reading
`docs/research/研究概要・現状.md` completely. It is the shortest current synthesis of
the background, objective, adopted assumptions, local validation results, and open
work.

Then read the documents linked from its evidence map that are relevant to the
requested material. In particular:

1. Use `docs/research/研究目的・研究課題.md` and the other main research documents
   for the normative research design.
2. Use `VALIDATION_STATUS.md` and `artifacts/validation_manifest.json` to determine
   reproducibility and evidence status.
3. Use the validation-specific documents and their machine-readable artifacts for
   numerical claims.
4. Treat `docs/research/研究ノート/` as chronological decision history, not as the
   current specification. A later entry may supersede an earlier tentative choice.

## Claim discipline

- Distinguish established theory, locally validated results, implementation-only
  capability, pending validation, and final scientific conclusions.
- Always state the Hamiltonian/model, geometry, basis, DF rank or rank policy,
  split `L_D`, delta window, and validation scope when quoting numerical results.
- Do not present dirty-worktree artifacts or local test results as immutable CI or
  externally reproduced evidence.
- Do not use the stale DF screening or prose-only UWC values as current scientific
  results.
- Do not claim that the final total-cost evaluation has been performed. The current
  priority is validating the approximations that will later feed that evaluation.
- Do not call `C_use` a rigorous upper bound. It is an empirical envelope over the
  explicitly executed delta window.
- Do not infer an H12 coefficient from H4 or H6. H12 remains undecided until the
  documented GPU runs are completed for the shortlisted `L_D` values.
- Keep QPE/RPE statistical error separate from deterministic PF coefficient `C`.

## Documentation updates

When a research decision or validation result changes:

1. update `docs/research/研究概要・現状.md`;
2. update the relevant normative or validation-specific document;
3. append the decision and reason to the dated research note rather than silently
   rewriting its earlier history; and
4. update the machine-readable manifest when the evidence inventory or status
   changes.

When adding a new validation path, keep the library module, runner, test,
validation document, and artifact directory discoverable through the indexes in
`PROJECT_MAP.md`, `scripts/README.md`, `src/trotterlib/README.md`, and
`docs/README.md`. Do not move evidence or rename public paths merely for tidiness
without updating all references and provenance records.


## PBS新規予約の標準（2026-11-27 JST）

- 今後の新規探索では、分子・方式に依存せず、PBS物理予約は管理型keeperから起動する。通常gatewayはrun別・論理host別のkeeper、明示的な共有pilot用途は従来の管理型共有gatewayを使う。旧worker直起動を新しい探索に選ばない。
- 共通releaseのgatewayは固定版として配置し、予約投入前の `managed_capabilities` 照合を通常入口で行う。worker更新は元sessionを通常Stop/drainし、結果回収・所有の照合後に通常Resumeで同じ物理予約へ新版sessionを接続する。物理予約の解放とは分離する。
- 既存の稼働中の探索・固定SOURCE・PBS予約・worker・受付設定をこの更新で変更しない。新規科学計算を許可するものではない。
- 詳細は [分散探索の共通運用ルール](docs/research/rpe_distributed_operations.md) を参照する。

## PBS単独探索とログインノードの利用制限（利用者指示、2026-11-30 JST）

- 今後のPBSでの最適化はPBS内で完結する独立探索を標準とする。原則1計算ノードにつき1分子・1 RUNとし、最適化器、worker、信号生成、compile・audit、Q3、候補選択、checkpoint、結果保存、容量計測・整理は割当済み計算ノード内で実行する。RomuTailの常時稼働する中央制御やworker配分を使用しない。
- PBSログインノードでは原則として利用者の処理を一切動かさない。必要時の短時間のPBSジョブ管理、最小限の制御ファイル操作、ファイル転送だけを許容する。Python gateway、最適化器、保守、Git展開・容量走査、常駐・バックグラウンド処理は計算ノード外で実行しない。
- 物理予約とRUN切替は分離し、所有と固定科学条件を保全する。通常の独立探索中はRomuTailから定期ポーリング・自動再接続・常設保守・逐次回収を行わない。利用者が接続復旧監視を指示した場合には失敗後5分以上待つ。
- この方針は2026-11-27の新規PBS予約標準に優先する。既存固定版の原本・STOP・未確定所有は変更しない。詳細は上記運用ルールと `scripts/rpe_pbs_file_assignment.py` を参照する。新規科学実行の許可は別に必要である。

## 本番の探索での確認と処理の釣り合い（利用者指示、2026-12-11 JST）

H-chain の PBS 探索（controller、worker、準備、Q3、引き継ぎ、報告）を変更するときに適用する。2026-12-11 に、確認や処理が過剰なせいで本番が止まる・遅れる事例が続いた（H4 の drain が完全な報告の組み立てで 4 時間以上、H6 の再開ごとの全件照合で 20〜40 分、controller のファイル変更で待機中の準備要求 6,269 件が HOLD になりかけた、など）。メインルートの `AGENTS.md` の「Proportionate protection and auditing」を、本番の経路について具体化したもの。

- **止める範囲は原因に合わせる。** NFS の一時的な読み取りエラー、SQLite の busy、台帳の行の正当な変化などは、その件の再試行・スキップ・無効化で扱う。RUN 全体や全 part を止めるのは、科学的な結果や同一性の本当の不一致に限る。
- **補助の機能は、失敗しても探索を止めない。** 索引、キャッシュ、SHADOW、測定・報告用の処理、診断の記録は、異常を記録してその機能だけを切り、探索は続ける。
- **互換性の判定は、意味のある版で行う。**
  - 待機中の要求、キャッシュ、索引、方針の互換性を、次のもので判定しない：
    - 用途の混ざったファイル全体のハッシュ
    - `inspect.getsource` のハッシュ
    - その経路で使わないファイル
  - 意味が変わったときだけ上げる明示的な版の定数、固定した科学の SOURCE・PLAN、実際に使うものだけを固定する。
  - 例：評価器の固定は、それを使う APPLY のときだけにする。
- **controller だけの更新で、待機中の仕事を不適格にしない。** 配備の前に、既存の待機要求を後継の profile で照合し、新たに HOLD になるものが 0 件であることを確かめる。
- **確かめ済みの不変のデータを、繰り返し確かめない。** 受理済みで不変の結果やファイルについては、照合済みであることを台帳のハッシュや stat とともに永続的に記録する。再開ごと・波ごと・軸ごとに同じファイルを読み直したりハッシュし直したりしない。同じ確認を複数の層で重ねない。
- **重い処理を、選択・発行・停止・引き継ぎ・起動の経路で同期的に行わない。**
  - 完全な報告や全件の監査は、経路の外か後で行う。予定は永続的な記録に残す。
  - 引き継ぎでは、後継が引き取れる処理を旧側で待たない。旧側で待つのは、すでに始まった転送を中途半端にしないための短い猶予だけにする。
- **大きなデータは、件数に比例する形で扱う。**
  - 巨大な整数を 10 進に変換しない（`hex_report_integers` など）。
  - 巨大な JSON を 1 つの文字列として組み立てない。
  - 頻繁に書く状態ファイルには、件数などの要約だけを入れる。
  - SQLite の照会は必要な列と索引に絞り、ポーリングのたびに表全体を読まない。
- **本番の経路に確認や処理を加えるときは、実際の規模で費用を見積もる。** 実際の RUN の件数（採用済みの結果は分子あたり 10 万件規模）で、再開 1 回・波 1 回あたりの時間とメモリを見積もり、報告に書く。小さな人工の入力の合格だけで、本番での負担がないとはみなさない。
- **安全のための確認は弱めない。** 所有とロック、受理時の結果のハッシュ、科学的な同一性（固定 PLAN、固定 Q3）、不変の公開は残す。過剰かどうかは、「本当の不一致でないものを止めていないか」「やらなくてよい処理を繰り返していないか」で判断する。

## 本番の分子の作業の宣言と、Claude Code の自動監視（利用者指示、2026-12-12 JST）

- Claude Code の別のチャットが、H4・H6・H8 の本番を定期的に監視している。止まっていれば、自動で修正・再配置・再開する。規則は `.agent/docs/claude-auto-monitor-rules-20261212.md`。
- **本番の分子で次の作業をする間は、宣言のファイルを書く。**
  - 対象の作業：切り替え、配置、停止、切り戻し、本番のプロセスへの操作。
  - ファイル：`/home/abe/Project/Partially Randomized Trotter/.agent/docs/deploy-claim-H4.md`（H6・H8 も同じ形）。
  - 書く内容：状態（`作業中`）、担当（チャット名）、作業の内容、開始時刻、終了の見込み。
- **作業が終わったら、状態を `終了` に書き換え、終了時刻を書く。** 長い観測に入って本番を操作しない間も、`終了` にしてよい。
- **宣言が `作業中` の分子には、自動監視は手を出さない。** 自動監視が作業するときも、同じファイルに `作業中（Claude Code 自動監視）` と書く。その間、ほかの担当は、その分子の本番を操作しない。
- 宣言が古いまま残らないようにする。終了の見込みを大きく過ぎた `作業中` は、自動監視が通知し、利用者が判断する。
