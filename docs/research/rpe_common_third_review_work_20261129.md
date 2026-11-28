# 第3回独立レビュー対応（2026-11-29）

対象公開SHA: `158eb1647b23ebdeacfee5e7cb62da7ba25f01e3`。隔離作業ブランチ `codex/rpe-common-rereview-fixes-20261128` をこの基点へfast-forward。稼働中H4・PBS・実保存物は未変更。新規科学計算なし。レビューを踏まえ、科学条件・結果・予算・所有・STOPを保持し、不要な反復処理・機能を減らす。以下は初回修正範囲であり、58件全体の完了ではない。

| 指摘 | 今回の実装 | 残る事項 |
|---|---|---|
| T01 | 親の終端を子区分のcoverageから判定し、入力枯渇なら科学完了ではない記録 | 実PBS未検収 |
| T03 | 最終候補組立HOLD、必要な準備予算不足、受理済み準備失敗のhandoff、単一固定hostで正の起動前拒否証拠がある準備UNKNOWNを入力枯渇に数える。UNKNOWN台帳・予約予算は変更しない | 待機区分の需要判定と現実的なhandoff全経路の追加検証 |
| T09 | 旧graphのholdをowner単位に戻す | 既存holdの旧鍵混在は未検証 |
| T10 | provider startup内例外を既存StartupMismatch・hold経路に接続。数値開始後の失敗を科学予算から戻さない | 実固定provider未実行 |
| T20 | prefix-scoped startupの宣言prefixだけを厳密比較 | 実provider未実行 |
| T11 | PBS未検収のoffline_export_deltaを新規runで自動有効化しない | hot journal、旧新gateway混在、既存の明示ON経路の修正 |
| T05 | stage-object-storeが指定Git rootと異なる外側repoを扱わない | T63の差分object取込みへの簡素化 |
| T30 | heartbeatだけの全量書込みを30秒以内抑制、実状態は従来どおり即時保存 | 重複profile参照化・全体比較削減・PBS実機 |
| T31 | 古い計測結果を元にpollごと再整理する処理を削除 | 失敗workspace全件走査の削減 |
| T32 | SLOT_STATEの時刻だけの変化で書き直さない | ほかの診断書込み削減 |
| T33 | relayが中央の観測ACKをworkerへ転送 | 未ACK観測の送信量・専用の再現fixture |
| T44 | bulk timeout後のchunk縮小を成功時に戻す | PBS実機未検収 |
| T50 | 同じinodeを既に共有する診断は退避しない | T62の効果のない機構撤去・旧layout読取り互換 |

## 人工回帰

- H-chain、PBS、保存物対象:183 passed、3 subtests。
- 以下の9ファイルの回帰:289 passed、11 subtests。最初はloopback socketがsandboxに拒否されたため、同じ人工fixtureだけを許可された環境で再実行して成功。
  `tests/test_rpe_hchain_normal_entry.py tests/test_rpe_hchain_preparation_route.py tests/test_rpe_pbs_offline.py tests/test_rpe_saved_data_migration.py tests/test_rpe_pbs.py tests/test_rpe_pbs_storage_continuity.py tests/test_rpe_q3_worker.py tests/test_rpe_q3_relay.py tests/test_rpe_common_retention.py`
- 単一hostの起動前拒否証拠の追加後:121 passed (`tests/test_rpe_hchain_normal_entry.py tests/test_rpe_q3_store.py tests/test_rpe_hchain_preparation_route.py tests/test_rpe_pbs_offline.py`)。各回は重複するため合算しない。
- `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:tests ../../.venv311/bin/python -m pytest -q` と専用の `--basetemp` を使用。

次はPBSの履歴・所有復帰（T04）、状態profile重複（T30）、worker資源判定とH4最適化器を優先する。S01/S14などの実効性の乏しい機構の撤去・差分object移行は、旧形式の必要な読取りを保って行う。PBS実機は引き続き待ち。今回の作業は未commit・未push。

## 継続修正（PBS・worker・H4・保存データ簡素化）

今回の許可範囲は実装・隔離人工検証。実PBS、稼働版、実データは未変更。既存の固定科学入力・予算・結果受理・UNKNOWN所有は維持する。

| ID | 今回の対応と検証範囲 |
|---|---|
| T04 | 明示release済みの曖昧submissionを、SUBMIT.lock・freshな名前照会による不在・開始なしで終了扱いにする。履歴消失は既存predecessorの証拠（live queue不在・固定allocation receipt・NODE.lock空き）を再利用して旧generationをfenceする。所有未確定の科学jobを受理・再投入しない。人工schedulerでlive/set/lock/absence各条件を検証。遅着した旧jobはreleaseでclaim不可。PBS実機・遅着予約の即時qdelは未検収。 |
| T12 | STOPで既存contactを保持し、正のSESSION_ENDがあるmanaged sessionには存在しないSTATE/contactを要求しない。旧sessionを含む人工fenceを確認。実PBS待ち。 |
| T30 | 新規STATEに限り固定準備profileを単一のJSON内テーブルに参照化。既存raw/state journalの読取りを保持、heartbeatのみ30秒、実状態は即時。人工78 allocation・6種profileで27,309,045→2,108,322 bytes（92.28%減）。これは合成データの結果で実機の書込み量ではない。全体比較の差分化は残る。 |
| T38 | physical reservationとsessionの両方が終端の場合のみ接続内でrowを再利用。明示snapshotは再照合。人工履歴の再読なしをテスト。 |
| T43 | fence失敗によるHOLDでもharvestのbackoffを適用。 |
| T06 | 正常終了コードと有効なOUTCOMEのある標本だけでclass計測済みにする。失敗/EXITEDは既知予約の下限側だけ。旧誤学習scopeから新しい成功標本scopeへ再構築。native・PBS pipelineで同じ判定。 |
| T35 | 同一count-DP方式・形状、より大きいshot条件の成功実測から、別SOURCEの資源量だけを暫定推定。既存確定予約を引いた空きで1件だけ併走試行し成功まで追加しない。同等性不明のbackendは従来隔離。科学結果の再利用条件は変更しない。 |
| T13/T14 | native補助feedback/終端索引のENOSPCを許容し、受領laneを継続。索引欠損・破損・source更新で既存WORKER.lock下の正本ASSIGNMENTから再構築、host/path不一致は拒否。新規ASSIGNMENT公開前の索引書込みは厳格のまま。PBS pipelineの残存ENOSPC経路は追加対応が必要。 |
| T07/T46 | shortlistの価格処理をprivate recordで行い、変更されていない現所有recordへの反映をlock下の既存差分 `save_record` に限定。人工競合で上書きしないことを確認。ほかの全量保存経路は残る。 |
| T39 | 同じvalidatorのcontinuationでroot別のcache DBを増設しない。異なるrootの正確な入力・route検証は保持するためcontext不一致時は再検証する。既存cacheの削除・rootを超えた直接hit最適化は未実施。 |
| T41 | テレメトリの通知だけではadvisoryを最大4回/秒より頻繁に再計算しない。結果到着は最優先で確認。人工通知洪水で確認。 |
| T42 | 明示exact replayは、他方式の本物の継続sliceがある間に限り非同期で続行。固定予算/STEP_LIMIT/最終cycleでは従来の回収待ちを保持。専用の混在通しfixtureは今後追加。 |
| T50/T62 | 実効の乏しい診断archive生成・transfer退避writer（2つのCLI）を撤去し、同一内容の別inodeだけを既存hardlink方式で共有。旧両パスを維持し、新しい復元markerを作らない。旧archive読取りと復元互換を保ち、旧layoutの復元はjob側からのhardlinkを優先。S09のVACUUM撤去は残る。 |
| T64 | 旧providerのclean tracked sourceを削除して復元する明示writerとlegacy opt-inを撤去し、同一SOURCE/blob/modeの停止run内readonly hardlink共有に置換。既存標準provider compactと旧layout読取りは維持。人工Git restoreで別workspace更新が元inodeの内容に影響しないことを確認。実run容量は未計測。 |
| T63/T05 | object-only viewをexplicit object directoryとして扱い、保有する全objectのうちtarget自身にないものだけを別bareへstageする。targetのalternatesは比較から除外し、結合後の可用性を人工fixtureで検証。旧source・targetは未変更。実storeへの取込み・alternate切替、全体migrationツールのさらなる削減は残る。 |
| T51/T53/T54 | raw圧縮copyのhardlink非対応時は既存copy_verifiedにfallback。linked worktreeの.git/commondir/core.worktreeを外部依存に分類。MIDX verify失敗時は補助indexを除去しpack増加後に更新。実T7・大規模repoは未検収。 |
| T37/T68/T69 | cold保守の保護集合をpassで再利用、交換前は再確認。通常保守の旧ログ退避を撤去し明示操作に限定。不要なrevision変数を削除。既存timer・実ログには未適用。残るキャッシュ・fsync・設定は今後対応。 |

### 検証結果

- 初回PBS所有・handoff対象92件、状態対象93件（3 subtests）、resource対象95件（4 subtests）。loopback制限の失敗は許可済み人工fixtureで再実行。旧test fixture `test_distributed_family_preparation_reenters_the_planner` の欠けていた `problem.search` を補い、既存本体の意味を変えずに通した。
- 統合回帰（下記22ファイル）最終：**532 passed, 1 skipped, 27 subtests passed (68.40s)**、失敗0、基点 `158eb1647b`。
- 作業中の最新公開更新 `80a89e0f82d5db85b729df4086d7d2706d3fdf20`（非PBS relay host選択）をautostash付きfast-forwardで統合、競合なし。追加のH-chain/owner回帰 **129 passed**（`tests/test_rpe_hchain_normal_entry.py tests/test_rpe_hchain_preparation_route.py tests/test_rpe_hchain_q3_route.py tests/test_rpe_pbs_offline.py tests/test_rpe_q3_store.py`）。
- `git diff --check` 成功。既存H4 controller/worker PID 665284/669005継続を読み取り確認。実データの回収量、PBS実機の効率は未計測。修正は隔離ブランチに未commit/未push。
- 回帰ファイル：`tests/test_rpe_pbs_pilot.py tests/test_rpe_pbs_managed_gateway.py tests/test_rpe_pbs_offline.py tests/test_rpe_pbs.py tests/test_rpe_q3_resources.py tests/test_rpe_q3_worker.py tests/test_rpe_pbs_storage_continuity.py tests/test_pr_candidate_completion.py tests/test_rpe_optimizer_concurrent.py tests/test_rpe_plan_history_cache.py tests/test_rpe_failure_continuity.py tests/test_pr_multiwidth_launch_contracts.py tests/test_rpe_hchain_normal_entry.py tests/test_rpe_hchain_preparation_route.py tests/test_rpe_q3_store.py tests/test_rpe_common_retention.py tests/test_rpe_saved_data_migration.py tests/test_rpe_q3_relay.py tests/test_rpe_hchain_q3_route.py tests/test_rpe_preparation_transport.py tests/test_rpe_plan_readiness.py tests/test_romutail_disk_maintenance.py`。前節と同じpytest入口と専用basetempで検証。

次の未完領域：T40 bundle世代/入力commit、T46全量保存残り、T49重複I/O、T60/T61/T65〜T69の残存不要機構、その他第3回レビューの未対応・部分対応。PBS実機は接続回復後。実データ移行・稼働版採択は今回の許可範囲外。

## 継続修正（bundle・重複I/O・旧経路の撤去、互換性）

公開共通版のリモートHEADを再照会：`80a89e0f82d5db85b729df4086d7d2706d3fdf20`。隔離作業ブランチ `codex/rpe-common-rereview-fixes-20261128` の基点と一致。稼働版は別で、中央の登録currentは `romutail-pbs-independent-f37e1ebd0963`（controller SOURCE `f37e1ebd09634773ec69f2c2c237be80cd9239d1`）。H4は既存の価格回収overlayと `rpe-common-pbs-storage-a6ba498f82` のworkerでPID 665284/669005が継続し、読み取り確認のみ。H6/H8の別実行はこの時点の該当プロセス一覧では確認できなかった。PBS接続は利用者の指示どおり実検収対象外。実データ、稼働run、固定SOURCE、科学条件、予算、所有、STOP、既存timerは変更していない。

| ID | 追加実装・検証と制約 |
|---|---|
| T40 | 新規stable-input baseだけに、固定producer commitの共通第一親履歴を16 commit単位の増分bundleに分割。昔からの固定locatorは最大producerの選択を妨げない。すべて元commit IDと固定locatorのSHAを保持し、必要な増分は順に既存bundle readerで取込み。旧 `SHARED_INPUT_BASES.json` にsegmented指定がなければ従来生成方式、既存requestは不変更。人工35 publish（各16 KiBの乱数fixture、固定静的locatorも含む）で request固有packは境界前250,062 B→17,720 B、次の境界で250,382 B→18,125 B（約93%減）。新規process・CAS欠損時の再生成SHA同一、既存worker readerで全段階の原本照合と固定checkoutを確認。初回workerへの共通base転送総量や大きなmerge・分岐履歴では同じ削減率とは限らない。 |
| T46/T19 | recordのみ変更するrefresh・descriptor・既存owner照合・物理同一候補・horizon rebindを既存 `save_record` に変更。quoteはlock外のprivate record、更新時の所有・revisionを照合。journalは1 MiBとcheckpointサイズの大きい方を超えたら既存全体checkpointに集約。構造変更（family/repairメタデータ）には全量保存を残す。新規H4 scheduleのみfamily metadata外部化を既定にし、明示V2 schemaで旧readerの誤読を避け、現行reader/publicationは正確な旧V1表現へhydrate。旧V1形式で作成済みのcheckpointとmemory learnerはResume時に自動V2化しない。READY static値のcanonical化memoは見送り（別cacheを増やさず、正確な参照を維持）。 |
| T49 | 新規segmented bundleではGit revision boundaryに基づくv2 headerを直接生成し、捨てる最初のpackを作らない（旧baseと非SHA1は従来方式）。CASのworkspace captureはprivate stagingへ1回の転送中にhashし、元workspace更新から受理済みCASを分離。local結果は既に検証済みのread-only inodeの同一性を照合して再hashを省く。別FSではcopyとhashを1回で行う。人工fixtureで固定SHA、元ファイル変更、同一inode、差替え拒否を確認。 |
| T60/T61/T62 | 新規queueへの任意split eligibility writerと古い任意VACUUM交換入口を撤去。既存split表が存在する旧queueは従来どおり完全decisionを復元。診断の退避writer、legacy provider削除・復元writerに続き、実効の乏しい任意機構を削減。旧固定形式のreaderと既存rawを維持。名称だけの新profile・一律切替用の追加管理層は設けず、既存の新規run既定箇所で管理する。 |
| T65 | legacy mailboxの終端メタデータ索引は重複が閾値を超えた場合に既存WORKER.lock下でcompactし、破損は正本から再構築。advisory追記のfsyncを撤去。ACK複数件でもactive indexは1回更新。nativeのprocess内集計と旧mailboxの索引は寿命・互換性が異なるので一律新索引への強制移行はしない。 |
| T36/T66/T68 | H-chain葉の固定SOURCE・PLAN・packet・cell/index・compiler・core・packages・元completion SHAは保持し、科学commandが同じ場合だけ旧 `numpy` probeと新 `numpy, scipy.linalg` probeのmetadata差を許容。退避済み診断を元jobs側の同名原本から補って正確なcompletion SHAを再現。旧runを変更しない。受理元batchごとに葉の来歴をまとめて1回fsyncし、可視化前に全葉の来歴を保存。既存progressに拒否理由の要約1行。旧kernel未固定や実データの再利用率は対象外。H4を含む旧partition batch再利用は葉と異なる入口・所有条件なので削除による再計算を避けて保持。PBS子のprior dirs引継ぎとhandoff batch互換は残る。 |
| T11/T17/T23/T67 | 新規run delta export既定OFFを維持。既存明示delta SQLiteのhot journal残存時だけ `mode=rw` でrollback可能にし、固定deltaではgateway cursor欠落をHOLDしてcoverageを採用しない。人工kill (`os._exit`) の未commit DBを両readerから復旧し、元100行を全件保持。明示旧gateway capabilityがない場合にも既存fenceをprobeし、未実装応答なら正の証拠なしとして従来UNKNOWN。CANCELLEDはexport対象に数えないが、ACCEPTED receipt digest不一致は科学的な欠損なのでHOLDを保つ。旧明示receipt/state journal/v1 lease/SQLiteはPBSの固定版相互運用のため保持し、新規利用を増やさない。PBS実機検収後に不要な旧writerを判断する。 |
| T68/T69 | MemoryLearnerの再構築可能な観測だけのappendはfsync省略、所有予約変更を含むappendは従来耐久化。RESULT_REUSEはqueue eventを正本とし、PROGRESSへの二重書込みを撤去、旧progressの読取りとhost別集計は維持。bundle cache indexは使い捨てなのでfsync省略。設定の意味と既定値を運用文書に記載。固定入力・receipt・所有は引き続き厳密に検証する。 |
| T02 | 停止runの明示 `--restore-saved-layout` に旧root log symlinkのSSD復元を統合。既存 `stopped_lock` と `copy_verified` を再利用。コピーSHA、元リンク、元ファイル同一性を確認してatomicに通常appendファイルへ置換。外部原本は保持。人工fixtureの `reuse_history` と前後SHA一致、appendが外部原本に波及しないこと、current run拒否を確認。実H4には未実施、次の停止後に利用者の実データ変更許可が必要。 |
| T08/T15/T18/T22 | foreign attemptの恒久抑止を30秒おきの正確な `/v1/attempt` 再照会に置換。ASSIGNEDの再実行は正規redispatchのみ。旧native overlayに新RuntimeProbeBatch引数がない場合は旧APIを使い、local結果SHAはstdlibから直接。local-only Git object共有は割当workerのprofileと対象probe subprocess環境だけへ設定し、controller全体のGit環境は変更しない。旧relayのbatch compatibilityで `metadata_fast` 非対応のWorkerには既存単件submitを使う。 |
| T13/T21/T32/T33/T34 | PBS pipelineのENOSPC/EDQUOT時も個別spool ownerを保持し、他attemptの結果回収に進む。補助feedback/SLOT_STATE/ログの不足時は安全な範囲で継続。OWNED_RESOURCESはpeak・CPU窓境界・状態等の変化時だけ保存。feedback同値・SLOT_STATE時刻のみは保存しない。現在所有外の終端観測はadvisory ACKのみ返し、完了として学習・受理しない。非成功終端観測を無期限再送しない。nativeのselected WORKER_PROFILEにhost全体のprefix cacheパスを保存し、合成10 GiB policy・2 cacheで7 GiB totalの半分という意図どおりのbudgetを確認。NumPyが既存probeでimport済みなら有効CPU featureを来歴として記録、環境変更やbitwise一致条件は追加しない。実PBSのfeatureは未確認。 |
| T45/T48 | relayの同じstate/detail送信を30秒更新間隔に抑え、受理済みresultのACK失敗は同じowner/requestにACKだけbackoff再試行。新しいmailbox起動ログの反復を抑制。PBS終端skipの属性名を修正。coverage JSONはstat同一時にprocessで再利用、handoff報告のshaも同じinode/size/mtime/ctimeでのみ再利用。読み手のないpartition_best送信とCENTRAL_SHORTLIST writerを撤去。 |
| T52 | new pack indexの検証で実際に自身のpackに入ったobject、かつ元inodeと全flat-storeのlink条件が維持されるものに限りloose duplicateを除去。repo全量 `prune-packed` は撤去。人工alternate fixtureで他storeのpackにだけある未選択loose objectを保持。稼働中の旧timer/drop-inは未変更。 |

未実施・部分対応：T03/T04等の実PBS運用検収、T02/T52の次回停止時の既存データ・保守配置変更、T30の全体比較のさらなる削減、T31/T37の失敗workspace・定期保守走査削減の実機効果、T36/T66のPBS子引継ぎ、T39の異なるroot間での直接cache hit、T40の大きな分岐履歴・cold転送の実機性能、T47の圧縮形式変更とruntime probe削減、T51/T53/T54/T63の実ストア／T7検収、T65/T67の旧固定経路を一律に廃止する判断、T68の残る重複hash/SQL。T47のgzip→XZは容量と科学計算中の圧縮CPUのトレードオフ、依存probeは固定条件の確認に関わるため新方式を安易に既定化しない。人工検証の成功は科学性能・実機の効率を意味しない。

### 最終統合回帰

- 追加の全経路回帰：初回27ファイルで635 passed, 1 skipped, 31 subtests passed。拡張31ファイルでは旧PROGRESS二重記録を期待する1 testが失敗したため、旧ログの読取りと集計は保持する一方、新しい正本 `QUEUE.sqlite3` のRESULT_REUSE eventが1件だけであることを検証するようfixtureを更新した。loopback sandbox制限の影響は許可済み人工fixtureで再実行して解消した。
- 最終31ファイルの回帰：**768 passed, 1 skipped, 38 subtests passed (95.58s)**、失敗0。中央／worker／relay、PBS人工scheduler、旧入口と新入口、台帳、準備transport、H-chain葉の固定来歴、保存データ移行、native/PBS pipeline、H4評価準備を対象とする。前節の22ファイルに `tests/test_rpe_preparation_completion_bridge.py tests/test_rpe_preparation_workload.py tests/test_rpe_q3_memory_learning.py tests/test_rpe_continuous_flow.py tests/test_rpe_hchain_leaf_reuse.py tests/test_rpe_distributed_controller.py tests/test_rpe_pbs_worker.py tests/test_pr_width_completion.py tests/test_rpe_preparation_round.py` を追加。pytestは隔離worktree、専用basetemp、人工receiptのみ。実科学計算・実PBS・実データ変更なし。
- `git diff --check` 成功。共有版への反映、commit、push、release採択、既存運用の切替は未実施。上記の実機・互換性保留を残した状態で全項目の実機検収完了とは扱わない。

### T40 分岐とマージを含む履歴のローカル検証

固定SOURCEの後に共通16 commit、左右48 commitずつ、マージ後のpublishを持つ人工Git履歴で比較した。各publishの入力は16 KiBの再現可能な乱数データ。最初のbaseから第一親の深さ16 commitごとに増分を切り、マージの親ごとの取得済み増分を前提として使う。新規baseに生成方式を記録し、既存baseは従来の生成方式とSHAを維持する。

| 観測したサイズ | 従来 | 修正後 |
|---|---:|---:|
| 両分岐の先端を参照するrequest固有bundle | 1,612,987 B | 53,577 B |
| マージ後を新規workerで取り込む総量 | 1,916,915 B | 1,937,863 B |
| マージ前を取り込んだworkerの追加転送 | 1,633,775 B | 53,384 B |
| 5 requestを順番に取り込む総転送 | 6,174,920 B | 3,044,013 B |

修正後は、マージ後の追加転送で96.7%、連続5 requestの総転送で50.7%減少した。マージ後を初めて取り込む条件では1.1%増えた。計測はbundle本体のバイト数で、通信方式のオーバーヘッドと実機性能は範囲外。既存workerのメタデータ取込み経路で固定SOURCEと全locatorのSHAを確認した。worker側で生bundleを除去したあとも取込み済みGitオブジェクトを再利用できる。別publish後やcontroller側CASの削除後にも、従来方式と新方式の両方で同じrequestのbundle SHAが一致した。

ローカル回帰は準備bridge、transport、workload、H-chain準備入口、PBSの人工offline経路、保存データ互換、候補完了の7ファイルで203件合格、12サブテスト合格。失敗0件。

### T31・T37・T47のローカル追加改善

- T31。測定中の低水位サンプルや測定待ちを新規測定として扱わず、回収結果が0件・0 byteまたは失敗の場合は次の整理開始まで60秒待つ。新しい実測で物理空き容量の圧迫が発生した場合は待機を解除する。失敗workspaceの選別は、既存の `workspace/.git` または `workspaces/*/.git` があるattemptに限定してから受領・失敗・所有を確認する。120件の人工spoolで候補2件だけを詳しく確認する。既存の削除条件・lock・実測admissionは維持する。
- T37。同じ保守passの停止run一覧をCAS重複整理とread-only reply整理で共有する。交換時の既存lock下の照合は維持。Gitの既存 `GIT_COMPACTION.json` の回収不要結果を、loose shardのdirectory identityと同一policyに限って期限内に再利用し、全loose objectのlstatを省略する。新しいobject・policy・圧迫状態の変化、期限経過、forceの場合は再走査する。旧timerは変更していない（新規installerは既に5分）。
- T47。既存 `RuntimeProbeBatch` を同一readiness batchと同一supervisor内での準備runtime import probeにも使用。interpreter identity、環境、package集合、imports、coreが一致する場合だけ使う。package・tool・SOURCE・固定入力の確認と実行processにおける新しいruntime確認は維持する。合成3challengeでimportは3回から1回、異なるbatchでは再照合。RomuTailの5回のNumPy/SciPy import metadata検査は別々0.558秒、同一batch 0.104秒で観測内容一致（科学計算なし、探索全体の倍率ではない）。今回は利用者が選択したruntime照合の改善を対象とし、proofの圧縮形式やreadiness CASの初回送信方式は従来仕様を維持する。

### T07・T46のローカル追加改善（価格準備・保存）

- 基点 `44a967d9f0`。候補単位の差分保存、private record、V2既定の既存修正を再利用した。shortlistの価格準備と通常のexploratory refreshが同じ `_active_price_refresh` を使用するようにし、同一候補での重複した価格処理・共有workspaceの競合を避ける。独立候補の並列性は維持。処理はlock外、現所有・元recordとの一致を確認した反映はlock内、例外時も所有を解除する。変更のないrecordは保存しない。
- `save_record` はdedup用に既に生成したJSONをそのままjournalのrecordへ使い、候補全体の再エンコードを廃止。event schema・バイト表現・fsync・checkpoint/replay条件は従来どおり。人工828,953 byte eventで新旧出力のバイト一致を確認し、各20回×5組の中央値でJSON生成時間8.830→4.361 ms（50.6%減）。ディスク書込みや実run全体の速度向上率ではない。
- 残る全量保存は初回・journal集約・構造変更（metadata repair）で必要なため維持。READY静的メタデータのcanonical JSON/SHA再計算は、変更検知のための追加コピー/cacheが必要になり得るので従来方針どおり残す。固定メタデータの差替え・科学的identityの検証は省略しない。
- 人工fixtureで価格処理中の実checkpoint・同一候補の別laneからの処理要求・正常commitと復元、別候補の並列準備、古いrecordへの上書き防止、非ASCII/エスケープを含む差分journal復元を検証。`test_pr_candidate_completion.py`, `test_pr_candidate_isolation.py`, `test_pr_width_completion.py`, `test_rpe_continuous_flow.py`, `test_pr_multiwidth_launch_contracts.py`, `test_rpe_optimizer_concurrent.py`, `test_rpe_failure_continuity.py` の141件、10 subtests合格。科学計算・PBS・外部サーバー接続なし（人工loopbackのみ）。登録稼働版 `romutail-pbs-independent-f37e1ebd0963`、固定SOURCE・実データを変更していない。

### T68・T30の追加効率化（台帳・固定入力・状態保存）

- 基点 `36c61d7b34`。T39は既存 `optimizer_history_directory` と exact context比較が通常の異なるcheckout root間でcache hitすることを既存testで確認し、重複修正しない。exploratory context、validatorの違い、固定入力差の再照合は維持。
- T68: `set_eligibility` は必要なstate/request/eligibility列だけを読み、canonical decisionの比較に既存の格納済み文字列を利用する。変更時も同一SQLite接続で `BEGIN IMMEDIATE` と再読取りを行い、読み取りと書込みの間に割当・取消されたjobは変更しない。requestの完全なdecode・digest照合、host fingerprint、予算、受理済み所有、旧split schema、eventの完全復元は維持。変更済み判断のevent payloadは既存のSHA索引を再利用し、同じ内容の再圧縮を省く。人工約330KB request/約250KB decisionを2種交互に40回更新×3組の中央値で7.309→4.858 ms/update（33.5%減、実機全体の速度ではない）。接続2→1、全row decode 2回→requestだけのdecode 1回。
- T68: 旧inline H-chain入力の値そのもの（不変の文字列）でSHAの計算をprocess内memo。申告SHAを鍵にせず、内容変更・申告SHA不一致を従来どおり拒否する。256 Ki文字以下×最大12件のLRUに限定し、大きい入力とCAS参照経路は従来どおり。人工200KBの同じ3文字列を300回照合したSHA計算単体は84.948→0.343 ms（同じ文字列objectの温cache、JSON読込みや実探索時間は含まない）。validator SOURCEの変更に伴い旧validatorのvalidated history cacheは再検証が必要になり得る。既存のnamespaceを削除・移行しない。
- T30: heartbeatが異なる場合、同じ差異を見つけるための全state比較を先に行わない。30秒間隔のtelemetry保存、その他の実状態の即時保存、従来のcompact profile/state journal・旧形式の読取りは維持する。全体dirty管理の追加は行わない。人工fixtureでheartbeat後の比較省略、profile変更の即時保存、30秒経過後のheartbeat保存を確認。
- 人工回帰（Q3 store、H-chain Q3 route、history、optimizer concurrent、continuous flow、preparation completion bridge/transport、H-chain leaf reuse/normal entry、failure continuity）257件・13 subtests合格。科学計算・PBS・外部サーバー接続なし。登録稼働版 `romutail-pbs-independent-f37e1ebd0963`、固定SOURCE・実データは未変更。別作業のホスト限定保守更新 `75a4a5d97d` との変更ファイル重複なし。
- 追加のPBS人工管理/managed gateway/pilot回帰113件・3 subtests合格。実scheduler・SSH・科学workerは使用していない。

### T65・T69の追加簡素化（mailbox回収・bundle cache）

- 基点 `e1cd532439`。T65: mailbox ACKは同じ `WORKER.lock` 内で指定されたjob/attemptのASSIGNMENTとSTATEのみを読む。旧spoolの全履歴globと `TERMINAL_METADATA.jsonl` 読込みを行わない。既存indexed spoolではindexの復旧・終端集計は維持し、他のactive assignmentは読まない。対象のhost/job/attempt照合、完了状態、重複ACK、既存原本・回収条件を維持。単件・batch submitでも既存終端indexを再利用し、変更されたidentityは既存の正本読取りに戻す。full statusとnative daemonの全履歴互換は保持。
- 人工旧spool 1,500件（assignmentに4 KiBの人工payload、すべてTRANSFERRED）で、5回のduplicate ACKの中央値は45.199→2.856 ms（93.7%減）。人工50件で全履歴glob、他assignment、終端indexにアクセスしないこと、初回ACKと重複ACK、owner不一致拒否を確認。実ネットワークの時間を含まない。旧spoolのmetadata-only status自体は互換性のため従来のidentity確認を残す。
- T69: bundle recipeのlockを使用中・待機中だけ保持し、出来上がったbundleのprocess内cache hit時はlockの取得・生成を不要とした。同一recipeを2threadが並行要求してもpack生成は1回、完了後のrecipe lockは0件。CAS欠損後の再生成・永続index・固定Git locator照合は既存の経路を維持する。`cold_class_drain_seconds` と `q3_resource_compatible_sources` は資源判定で実際に使われ既定も文書化済みなので撤去しない。複数runのCAS共有・旧固定形式の互換性を損なう一律のcache削除はしない。
- 人工回帰8ファイル（Q3 worker/relay、preparation completion bridge/transport/workload、H-chain Q3/preparation route、continuous flow）最終219件・17 subtests合格。初回は人工relay CLI stop試験の一時directory削除時にENOTEMPTYが1件発生（本体のassertionは成功）、単独再試験および全回帰再実行で解消。既存実装に変更を加える必要はないと判断した。科学計算・実PBS・外部サーバー接続なし。登録稼働版 `romutail-pbs-independent-f37e1ebd0963`、固定SOURCE・実データは未変更。
