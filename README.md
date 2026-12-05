# CI バンドル: i1t-baked イメージを GitHub Actions → ghcr でビルド＆push する

Muse VM の出口回線（並列でも 12〜15 MB/s）を経由せずに、焼き込み済み
イメージ（ベース comfyui-api + モデル15ファイル、圧縮合計 約26.5GB）を
ghcr へ push し、SaladCloud のノードが直接 pull できるようにするための
一式。方針は 2026-12-05 ユーザー承認済み（レジストリ=ghcr、public、
標準ランナー、組立方式=(a2) 既存OCI組立の移植）。

## 構成

```
.github/workflows/build-and-push.yml   ワークフロー本体
ci/fetch_blobs_ci.sh                   ベースイメージの manifest+blob 取得（ghcr 匿名 pull）
ci/dl_models_ci.sh                     モデル15ファイルを Hugging Face から取得
ci/assemble_oci_ci.py                  OCI レイアウト組立（docker/podman 不要）
ci/validate_oci_ci.py                  構造検証＋全ファイル sha256 等価検証
ci/SPLIT_NOTES.md                      レイヤー分割の検討メモ（最大レイヤーが 9.868GB のままである理由）
```

## 使い方

1. GitHub で **public リポジトリ**を作成する（名前は任意）。
2. このバンドルの中身をリポジトリのルートにそのまま置く
   （`.github/` と `ci/` がルート直下に来る形）。
3. リポジトリの **Actions** タブから `build-and-push-i1t-baked` を
   手動実行（workflow_dispatch）。タグは既定で `latest`。
4. 初回 push 後、パッケージの公開設定を確認する:
   リポジトリ/組織 → Packages → `i1t-baked` → Package settings →
   Danger Zone → Change visibility → **Public**。
   （push 直後は private で作られるため、この一手だけ手動。）
5. Salad 側ではコンテナグループのイメージに
   `ghcr.io/<OWNER>/i1t-baked:latest` を指定する。public なので
   レジストリ認証情報は不要。

## ユーザー側で必要なもの

- GitHub アカウントと public リポジトリ（上記 1〜2）。
- **PAT（個人アクセストークン）は不要**。根拠:
  - ベースイメージ `saladtechnologies/comfyui-api` は public で、
    ghcr の匿名 pull トークンで取得できる（fetch_blobs_ci.sh）。
  - push はワークフローの `GITHUB_TOKEN`（`packages: write` 権限を
    ワークフローに付与済み）で行う。GITHUB_TOKEN で ghcr へ push する
    ことは GitHub 公式にサポートされた方法。
  - モデル取得元（Hugging Face の2リポジトリ）は public で認証不要。
- Salad 側の作業はグループ作成時のイメージ名指定のみ（public のため
  PAT 渡し不要）。

## 初回実行時の注意

- **ディスク抽選**: 標準ランナーの保証空き容量は 14GB だけだが、組立の
  ピークは約 57GB。public リポジトリのランナーは実測では約 90GB 空きが
  多く、ワークフロー冒頭の不要ツール削除でさらに約 30GB 回収する。
  それでも `No space left on device` で落ちたら、**ジョブを再実行**すれば
  別のランナーに当たって通ることが多い（成果物は冪等に作り直せる）。
  再実行手順: Actions → 該当 run → Re-run jobs。
- 所要時間の目安: モデル DL + 組立 + push で 1〜1.5 時間程度
  （ジョブ上限 6 時間に対して余裕あり）。
- ワークフローには Salad 上限ガード（圧縮合計 35GB 超で失敗）と
  最大レイヤーの警告（9.5GB 超で warning）が入っている。
  最大レイヤー 9.868GB についての経緯は `ci/SPLIT_NOTES.md` を参照。

## ローカルでの事前検証（実施済み 2026-12-05）

VM 上で CI スクリプトそのままを使い `final-oci-ci/` を組立・検証済み。
組立・検証だけをローカルで再現する場合:

```
cd ~/workspace/game-planning/image-build
python3 ci/assemble_oci_ci.py --workdir . --base-dir oci-base --out-dir final-oci-ci
python3 ci/validate_oci_ci.py --workdir . --layout final-oci-ci
```
