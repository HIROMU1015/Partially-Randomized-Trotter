# H2のDFハミルトニアンを用いたRPE最適化

H6/H8の固定provider（`9aa6d186b4`）から候補生成、信号、X/Y回路、価格校正に必要な処理を移植した。通常のH-chain最適化器がショット数を選び、PR-DFのκを追加し、モデルMSE条件を満たす候補の総RZを比較する。

## 入力と範囲

[入力記録](../../artifacts/resource_applicability/track_a_h2_outer32_metadata_export/2026-10-23/reference_metadata.json) は原子間距離1.00 Å、STO-3G、DF閾値 10⁻⁸、生成順の3フラグメント、α・β各1電子のH2である。資材ディレクトリに置く原本は `tol_only_snapshot.npz`（SHA-256 `62c6481bd1f8b05ec3b399b3a5293873796737866409049d808e8fe432dcacaa`）。保存したハミルトニアン・状態・セクターを照合して読み込む。

[標準範囲](scope.json) は h=0.1、m=0〜12、要求幅 `δ/h = 1,…,20`。Full PFは全3項、B0Iは先頭0〜2項と省略項の恒等成分を使い、各々2次・4次・4次m5_bestを選べる。PR-DFは先頭0〜2項、2次、K=2、κの初期値1・2・4を使う。420件の初期候補（Full 60、B0I 180、PR 180）を共通の適応ショット・適応κ探索へ渡す。候補件数だけを表示するには、リポジトリ直下で実行する。

```sh
python -B scripts/h2_df/h2_scope_backend.py --scope scripts/h2_df/scope.json
```

## 共通入口への登録

H2・H4・H6・H8の既存RUNで使う価格検証条件は、[既存RUNの価格検証設定](../../docs/research/rpe_distributed_operations.md#既存runの価格検証設定)を参照する。

新規H2のショット配分は、H4・H6・H8と共通の基準 $11+4(M-m)$ を使う。旧H2で評価した配分は元の実ショット数と合否のまま探索実績に含める。[共通の運用ルール](../../docs/research/rpe_distributed_operations.md)

実計算の範囲を許可した後、固定provider環境で同じコマンドに `--assets DIR --write-plan PLAN.json` を加える。PLANには候補、共通ルールで求めた初期候補順位、各ラウンドの物理刻み、κからRTE回数を求める値、各prefixの準備ハッシュ、価格校正用入力が入る。計算ノード側の環境には既存H-chain科学依存（NumPy 1.26.4、Qiskit 1.3.0等）が必要になる。

```sh
python -B scripts/h2_df/h2_scope_backend.py --profile-for-plan PLAN.json \
  --assets DIR --round H2_ROUND.json --pbs-settings OFFLINE.json > FIXED_PROFILE.json

python -B scripts/prepare_hchain_exploratory_profile.py \
  --fixed-profile FIXED_PROFILE.json --output OUTPUT \
  --remote-plan /pbs/path/PLAN.json --remote-transport /pbs/path/runtime
```

共通準備入口は、固定PLANのバイト列を保ったまま、配備用の `ROUND.json`、`PROFILE.json`、実行コードのパックを出力する。
出力した `PROFILE.json` の `hchain_profiles.H2` を対象releaseのサービス設定に加える。H2_ROUNDは使用する各計算ノードのQ3・準備工程の配置と各方式の予算を持つconcurrent executorのテンプレート、OFFLINEはそのreleaseの `pbs_offline_search` オブジェクト（`mode=independent`）。準備workerの各工程に、このproviderの固定commit、入力ディレクトリ、共通の適応信号・価格用アダプターを設定する。登録後は通常入口で `scope.system=H2` と、使う台数分の `scope.pbs_reservations` を指定できる。Previewで対象範囲と配置を確認できる。新規PBS探索の割当と開始は[分散探索の運用ルール](../../docs/research/rpe_distributed_operations.md)に従う。

このプロファイルから作る新規RUNは、共通アダプターでQ3入力のCAS参照と可逆gzipの証跡を使う。信号方式の既定値は `auto` で、H2の固定入力では共通の密行列カーネルを選ぶ。新規PLANの `--write-plan` では、`--signal-backend state_vector` と `--spectral-tail` も指定できる。最適化ステップは上限を明示した場合に限り、その値で止まる。CPU・メモリはPBS上で実測と空き資源に応じて配分する。初期DP worker数、準備工程のCPU設定、PBS予約はテンプレートの設定を使う。

[人工入力によるテスト](../../tests/test_h2_scoped_provider.py) は共通入口、回路とセクター信号、単価登録、Q3入力、追加κの再開を検査する。
