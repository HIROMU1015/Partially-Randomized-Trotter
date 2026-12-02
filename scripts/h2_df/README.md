# H2のDFハミルトニアンを用いたRPE最適化

H6/H8の固定provider（`9aa6d186b4`）から候補生成、信号、X/Y回路、価格校正に必要な処理を移植した。通常のH-chain最適化器がショット数を選び、PR-DFのκを追加し、モデルMSE条件を満たす候補の総RZを比較する。

## 入力と範囲

[入力記録](../../artifacts/resource_applicability/track_a_h2_outer32_metadata_export/2026-10-23/reference_metadata.json) は原子間距離1.00 Å、STO-3G、DF閾値 10⁻⁸、生成順の3フラグメント、α・β各1電子のH2である。資材ディレクトリに置く原本は `tol_only_snapshot.npz`（SHA-256 `62c6481bd1f8b05ec3b399b3a5293873796737866409049d808e8fe432dcacaa`）。保存したハミルトニアン・状態・セクターを照合して読み込む。

[標準範囲](scope.json) は h=0.1、m=0〜12、要求幅 `δ/h = 1,…,20`。Full PFは全3項、B0Iは先頭0〜2項と省略項の恒等成分を使い、各々2次・4次・4次m5_bestを選べる。PR-DFは先頭0〜2項、2次、K=2、κの初期値1・2・4を使う。420件の初期候補（Full 60、B0I 180、PR 180）を共通の適応ショット・適応κ探索へ渡す。候補件数だけを表示するには、リポジトリ直下で実行する。

```sh
python -B scripts/h2_df/h2_scope_backend.py --scope scripts/h2_df/scope.json
```

複数の最終ラウンドを比較する新規PLANでは、`scaled_shots.M` に `[11, 12, 13]`
のように指定し、最上位の `M` にはその最大値を置く。省略すると最上位の `M` だけを使う。
共通ラウンドの信号と価格は同じPLAN内で共有し、Q3の配分・入力・結果は各 \(M\) に対応付ける。
準備済みのQ3は別の候補の準備中にも割り当てられる。同じ \(M\) では小さい \(k\) を優先し、
異なる \(M\) の先頭候補はX/Yカウント表の総サイズで比較する。
固定Q3の検証済み範囲は \(1\le M\le12\)。範囲外では、必要条件と登録価格から
現行最安を更新する余地が残る配分を、Q3の検証待ちとして記録する。

[M/k拡張用の範囲](scope-mk.json) は \(M=0,\ldots,20\) の各回路構成を通常の
H₂入口に渡す。各ラウンドの各軸のショット数は
\(N_m=\lceil[6+2(M-m)]2^{k/4}\rceil\) とする。
末尾ラウンドの信号に対応するMSEの必要条件から列挙を開始し、同じ整数配分を
1候補にまとめ、方式別の既存最安以上に達した時点でその列を止める。
この範囲ではグリッド設定の divisor を使い、min_k と max_k は探索端に使わない。
実行用ROUNDでは対象方式ごとに下記の採用済み最安点を指定する。
信号・価格が未確定の構成は入力待ちとして報告する。

方式ごとの最安を更新する探索では、ROUNDの `hchain.method_cost_incumbent_jobs`
に採用済みの `jobs/<method>/<job_id>` ディレクトリをリストで指定できる。配置設定では `hchain` に同じ項目を置く。
相対パスはcontrollerのリポジトリルートを基準とする。通常入口で既存の台帳、固定Q3の条件、
MSE上下界と登録価格を照合する。方式ごとの最安を上限とし、同じ価格条件で上限以上のQ3を省く。
探索中に得た同方式のより安い適合点は上限を更新する。旧結果と今回の探索範囲は結果報告にそれぞれ残る。
適応 \(\kappa\) 探索でこの設定を使うと、枝刈りした配分から得られる費用下限を候補生成に渡す。
同一系列で最安になる余地があるすべての点から、通常の上端拡張と隣接区間の候補を生成する。
このため、価格を調べる \(\kappa\) が増える場合がある。

## 共通入口への登録

実計算の範囲を許可した後、固定provider環境で同じコマンドに `--assets DIR --write-plan PLAN.json` を加える。PLANには候補、各ラウンドの物理刻み、κからRTE回数を求める値、各prefixの準備ハッシュ、価格校正用入力が入る。計算ノード側の環境には既存H-chain科学依存（NumPy 1.26.4、Qiskit 1.3.0等）が必要になる。

```sh
python -B scripts/h2_df/h2_scope_backend.py --profile-for-plan PLAN.json \
  --assets DIR --round H2_ROUND.json --pbs-settings OFFLINE.json
```

出力の `hchain_profiles.H2` を対象releaseのサービス設定に加える。H2_ROUNDは1計算ノードのQ3・準備工程の配置と各方式の予算を持つconcurrent executorのテンプレート、OFFLINEはそのreleaseの `pbs_offline_search` オブジェクト（`mode=independent`）。準備workerの各工程に、このproviderの固定commit、入力ディレクトリ、共通の適応信号・価格用アダプターを設定する。登録後は通常入口で `scope.system=H2` を選ぶ。Previewで対象範囲を確認できる。新規PBS探索の割当と開始は[分散探索の運用ルール](../../docs/research/rpe_distributed_operations.md)に従う。

[人工入力によるテスト](../../tests/test_h2_scoped_provider.py) は共通入口、回路とセクター信号、単価登録、Q3入力、追加κの再開を検査する。
