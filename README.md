# MikanGPT

Discordボット + GPT-2画像生成AI (改良版)

## 概要

MikanGPTは、Discord上で動作するAIボットです。日本語GPT-2モデルを使用したテキスト生成と、オートエンコーダーを使用した画像処理機能を提供します。

## 機能

- Discordボットとしての動作
- 日本語テキスト生成（rinna/japanese-gpt2-medium）
- 画像エンコード/デコード
- 会話履歴からの自動学習

## 必要条件

- Python 3.8+
- Discord Bot Token
- GPU（推奨）

## インストール

```bash
# リポジトリのクローン
git clone https://github.com/yourusername/Legacy_MikanGPT.git
cd Legacy_MikanGPT

# 依存関係のインストール
pip install -r requirements.txt

# 設定ファイルの準備
cp .env.example .env
# .envファイルを編集してDiscord Tokenを設定
```

## 設定

`config.yaml`ファイルで詳細設定を変更できます：

```yaml
discord:
  token: "YOUR_DISCORD_TOKEN_HERE"

model:
  text:
    name: "rinna/japanese-gpt2-medium"
    max_length: 1500
```

## 使用方法

### Discordボットの起動

```bash
python disco.py
```

### データ処理

```bash
# CSVデータから学習データを生成
python file.py data/data3.csv -o gpt2_train_data.txt -m normaimposter
```

### 画像モデルの訓練

```bash
python img.py --train
```

## プロジェクト構成

```
Legacy_MikanGPT/
├── disco.py          # Discordボット本体
├── img.py            # 画像オートエンコーダー
├── file.py           # データ処理
├── config.yaml       # 設定ファイル
├── requirements.txt  # 依存関係
├── tests/            # テストコード
│   ├── test_img.py
│   └── test_file.py
├── img/              # 画像保存ディレクトリ
├── cache/            # キャッシュディレクトリ
└── output/           # モデル出力ディレクトリ
```

## テストの実行

```bash
pip install pytest
pytest tests/ -v
```

## ライセンス

MIT License

