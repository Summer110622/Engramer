# Engramer — ver.0.04

[English](README.md) | 日本語

## ver.0.04：制約付きゲートの追加

`SemanticGate.fit_constrained(index, train_questions, train_labels)` で、
候補の登録例数を表す `log_prototypes` の重みをゼロ、文字列の重なりを表す
`lexical_dice` の重みを非負に制約できます。他の特徴が同じなら、登録例数だけで
スコアが動くことも、文字列の一致度が上がって減点されることもありません。
登録を追加すると順位や点差は変わり得ます。`lexical_dice` は登録例の中で最も重なる値を使うため、
似た別名を増やすと、この特徴を通じてスコアが上がることがあります。別名を足す前後で正答率と誤受理率を比べてください。
似た表現で別の属性を尋ねる場合もあるため、
学習・閾値調整・評価には別々の質問を使い、正答率・誤受理率・原文再現率を確認してください。
原文の受理は保証されず、既存の拒否規則も維持されます。

従来の `fit` と14特徴の保存形式は変更していません。保存済みゲートの読み込みや
閾値調整では重みは変わりません。制約を適用するには再学習が必要です。

## ver.0.03 の変更点

[実測レポート](Engramer_v0.03_results_ja.md) ・ [再現手順](benchmarks/VER003.md) ・ [判定ログ](benchmarks/results/v003) ・ [実行例](examples/semantic003.py)

### 独立テスト

日英40種類の質問で既定の閾値0.5を比較しました。対象外384件の誤受理は **320件から144件** に、正例256件で正しい記憶を選べた件数は208件から192件に減りました。新版には日英の登録例とオフィス用の語彙を使用しています。

![独立テスト。誤受理率は83.3%から37.5%に、検索正解率は81.3%から75.0%に低下。](benchmarks/figures/v003/confirmation.en.png)

[日英の言い換え・首都検索・3トークン生成のグラフ](Engramer_v0.03_results_ja.md) ・ [質問ごとの予測](benchmarks/results/v003/confirmation_queries.csv)

### 主な機能

- `SemanticProjection` が言い換えと正規文の対応を恒等写像への正則化付きリッジ回帰で学習します。
- `SemanticIndex` が各番号の候補から難しい負例を抽出します。`Scope` に対象・属性・所属の語彙と、競合する対象を設定できます。
- `SemanticGate` が14個の特徴から適用可否を学習します。初期閾値は0.5で、検証用の質問から別の閾値も計算できます。
- `answer_ids` に登録時の回答トークン列を指定すると、生成済みの接頭辞が一致する間だけ、学習済みの正の補正を適用します。指定を省くと従来の初手補正です。
- 旧API、既存の重み、SSD保存、オンライン更新、中間層挿入、LoRA書き出しは維持しています。検索インデックスや回答列は、SSDの件数更新に連動して自動更新されません。

```bash
python -m pip install -e '.[hf]'
python examples/semantic003.py "042号室のバッジの色は？"
python examples/semantic003.py "What color badge is used in office 042?"
```

初回は[架空の64件の登録データ](benchmarks/results/v003/office/registry.json)から記憶と検索インデックスをメモリ上に再構築します。SmolLM2と多言語MiniLMが必要です。手元の重みを使う場合は `--model PATH --encoder PATH` を指定してください。判定閾値は `--profile default` で0.5、`balanced` で正例の検索率と負例の拒否率の平均を検証データ上で最大化、`strict` で検証データ上の誤受理率を5%以下に制約します。未知の質問での上限は保証されません。

Pythonの配布バージョンは0.4に正規化されます。クリーンな環境に同梱ソースから導入してください。下記の論文と旧実験はver.0.02の記録です。

## ver.0.02 の追加機能

従来のAPIと safetensors は維持しています。新機能はすべて任意です。
表記は **ver.0.02**（Pythonのバージョン規則では 0.2 に正規化され、
旧 0.3.0 より小さいため、対象Gitリビジョンから明示的にインストールしてください）。

- **残差学習**: `EngramAdapter.fit_texts(docs, tok, model=model)`。
  凍結LLMで各サフィックス単体を予測し、基準分布へのL1残差を求めます。
  基準モデルと語彙を揃えて使用してください。長い文脈への一般化は保証しません。
- **信頼度ゲート**: `ConfidenceGate.fit(index, queries, owners, ridge=0.01)`。
  正しい候補IDまたは対象外を示す `None` を教師とし、正・誤の有効候補が必要です。
  `index.logits_processor(..., gate=gate)` で既存マッチ閾値を置換。
  ゲートは保存・再ロード可能で、同点・未知の数値ID・負例勝者は拒否します。
- **知識保護付きLoRA**: `memory.save_lora_pretrained(path, model,
  calibration_ids=edit_ids, protection_ids=control_ids, protection_weight=10.0)`。
  別々の編集・保護プロンプトを入力し、保護側のスコア変化を抑制します。
  保護は保証ではなく、再現率とのトレードオフがあります。

### SSD・オンライン学習

```python
from engramer import SSDMemory, OnlineMemory

memory.save_ssd_pretrained("/path/on/ssd/static-memory")
with SSDMemory.from_pretrained(
    "/path/on/ssd/static-memory", tokenizer=tok, cache_mib=8
) as disk:
    out = model.generate(**inputs, logits_processor=[disk.logits_processor()], max_new_tokens=1)

with OnlineMemory.create(
    "/path/on/ssd/live-memory", vocab_size=len(tok), tokenizer=tok
) as live:
    live.update_texts(["The badge for office 042 is green"], tok)
    live.update_texts(["The badge for office 043 is red"], tok)
    out = model.generate(**inputs, logits_processor=[live.logits_processor()], max_new_tokens=1)
```

SQLiteの索引を使用し、全記憶をRAMに展開せず必要な行だけ読み込みます。
OSのキャッシュは別です。オンライン学習は累積件数をSSDに保持し、変更された行だけ
従来の一様基準L1回帰で再推定し、トランザクション単位で確定します。
`OnlineMemory.from_pretrained(path)` で再開できます。書き込みは1接続、
読出しはワーカーごとに別接続とし、文書は小さなチャンクで渡してください。
残差LLMを用いたオンライン学習、忘却、SSDから直接LoRA出力は未対応です。

### 中間層への挿入（実験的）

```python
from engramer import intermediate_memory

with intermediate_memory(model, memory, model.model.layers[14], strength=0.1):
    out = model.generate(**inputs, use_cache=False, max_new_tokens=1)
```

SmolLM2の14番目（0始まり）のブロック出力に、出力ヘッドの対象行を使ったリッジ射影で
隠れ状態の補正を加えます。RAM・SSD双方の記憶に対応。
パディングなし・KVキャッシュなしの単一推論処理が必要です。
中間層での厳密なロジット補正やDeepSeek Engramと同じ構造ではありません。


### ver.0.02 の実測結果

SmolLM2-135M、CPU、3乱数シード、各64件の合成事実とWikiTextの2,048予測で比較。

| 方式 | 再現率 | Wiki予測変化率 | Wiki NLL |
| --- | ---: | ---: | ---: |
| 一様基準 | 100% | 2.3% | 4.266 |
| 残差 | 100% | 1.4% | 4.198 |
| 残差LoRA（保護なし） | 42.7% | 99.2% | 38.116 |
| 残差LoRA（保護あり） | 21.4% | 32.1% | 5.094 |

ベースNLLは4.182。学習平均時間は一様基準0.119秒、残差8.003秒（モデル読込除外）。
新規言い換えでゲートは正答率75%→100%に改善した一方、負例受理率50%→66.7%に悪化。
**敵対的選択性の改善には未到達**です。

116,735行のSQLite索引は3.66 MiB、開くのに0.007秒、平均検索14.27 µs。
RAM版は4.01 MiB、0.351秒、2.24 µs。2,000クエリで結果が一致しました。
物理SSDの性能検証ではなく、ローカルファイルシステムの測定です。
64件のオンライン学習を8回に分け、作成を含め0.074秒で一括学習と同じ結果を確認。
中間層挿入は最終層（29、強度10、seed 11）で87.5%再現・62.5%誤発火、
14層では全強度で再現率0%でした。
[実測CSV](benchmarks/results)・[論文](paper/engramer.tex) を参照。


## 言い換えを使う

`PromptIndex` は、入力の意味が近く、番号が一致する登録済みの質問を探します。元の質問をモデルに渡したまま、最初の生成トークンだけを補正します。既存の記憶に追加でき、学習のやり直しは不要です。

```bash
python -m pip install -e '.[hf]'
python examples/paraphrase.py
```

[実行例](examples/paraphrase.py) では、学習時に使った答えの直前までのテキストを `prompts` に、別の聞き方を `aliases` に登録します。補正対象外の質問は `negatives` に指定できます。複数の番号がある場合は出現順と先頭の 0 を含めて一致する必要があります。チャットでは `texts=[question]` のように質問本体だけを渡すと、履歴に含まれる番号を照合対象から外せます。

文埋め込みには別途約 470 MB の多言語 MiniLM モデルを読み込みます。変換済みの LoRA 単体にはこの検索機能は含まれません。判定が曖昧なときは補正しません。異なる登録文の末尾が同じ場合は、記憶本体で区別できるよう最大文脈長を調整してください。

独立に作成した英語の言い換え 6 種類を使うセット B では、2 通りの言い換えを登録すると、最初のトークンの正解率が 20.7% から 83.3% に上がりました。一方、対象外の質問で予測が変わる割合も 14.6% から 29.2% に上がりました。両方の指標で設定を確認してください。

トークン列を CPU で学習し、Hugging Face Transformers の `generate()` に次トークンの補正を追加します。直前の N トークンをキーにした記憶と、**L1 正則化付き多クラスロジスティック回帰**を使います。記憶の学習にベースモデルの重み、逆伝播、GPU は不要です。

[DeepSeek の Engram 論文](https://arxiv.org/abs/2601.07372) の N-gram 検索に着想を得た生成アダプターです。次の 2 通りで使えます。

| 目的 | 適用方法 | 推論時の挙動 |
| --- | --- | --- |
| N-gram の完全一致を保つ、既存の LoRA と併用する | [LogitsProcessor](https://huggingface.co/docs/transformers/en/internal/generation_utils#transformers.LogitsProcessor) | 一致した文脈だけを補正 |
| [標準 PEFT LoRA として使う](#peft--lora) | `save_lora_pretrained()` で変換し、`PeftModel.from_pretrained()` または `model.load_adapter()` で読み込む | 出力層の低ランク行列で近似。推論時は Engramer 不要 |

## 論文とベンチマーク

[英語の LaTeX 原稿](paper/README.md)（著者 Okamoto hiroki）と [実験コード・測定データ](benchmarks/README.md) を収録しています。SmolLM2-135M で、記憶の再現、言い換えへの応答、別の入力への影響、LoRA 変換に伴う変化を測定しました。

64 件の対応を 3 通り用意した実験では、完全一致の正解率は標準の記憶と単純な頻度表がともに 100% で、言い換えると両者とも 12.5% でした。元の入力を使って rank 8 の LoRA に変換した場合、再現率は 52.1% で、無関係な WikiText-2 のサンプルでも次トークンの予測が 99.4% の位置で変わりました。変換したアダプターを利用する際は、対象外の入力も評価してください。

## 試す

Python 3.10 以上で、リポジトリのルートから実行します。

```bash
python -m pip install -e '.[hf]'
python examples/generate.py
```

初回は Hugging Face Hub から [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) を取得します。架空の設定を 1 文学習し、アダプターを保存・再読込してから greedy decoding で比較します。

| 条件 | 同じプロンプトに続けて生成したテキストの例 |
| --- | --- |
| ベースモデル | The mascot of Blue Mountain is a **white-tailed** |
| Engramer 適用 | The mascot of Blue Mountain is a **penguin.** |

この例は学習した文脈の再現を確認するものです。未知の質問への正答率や一般的な生成品質は評価していません。

## 自分のデータで学習する

UTF-8 のテキストを 1 行 1 文書で用意します。空行は無視します。推論と同じトークナイザーを指定してください。

```bash
printf '%s\n' 'The mascot of Blue Mountain is a penguin.' > facts.txt
python examples/train.py facts.txt ./memory \
  --tokenizer HuggingFaceTB/SmolLM2-135M \
  --min-order 2 --max-order 5 --l1 0.05
```

保存先の `engramer.safetensors` に設定、語彙ハッシュ、文脈と非ゼロ係数が入ります。ベースモデルの重みは含みません。トークン列から学習文の一部を復元できるため、機密データで作ったアダプターは慎重に扱ってください。

## PEFT / LoRA

### 学習済みの記憶を標準 LoRA に変換する

上で作った `./memory` を使います。変換には推論時と同じベースモデルの重みが必要です。既存のアダプターを付ける前のモデルを指定します。

```bash
python -m pip install -e '.[peft]'
python examples/export_lora.py ./memory ./lora \
  --model HuggingFaceTB/SmolLM2-135M --rank 8 \
  --try-prompt 'The mascot of Blue Mountain is a'
```

出力は [PEFT 形式](https://huggingface.co/docs/peft/en/developer_guides/checkpoint) の `adapter_config.json` と `adapter_model.safetensors` です。後者は出力層の LoRA 行列 A と B だけを含みます。`--try-prompt` は保存した LoRA を PEFT で再読込して生成します。

上記の 1 文から得た 26 文脈を CPU で変換した例です。モデル読込と生成は変換時間に含みません。

| Transformers / PEFT | 変換時間 | 補正の相対誤差 | 生成された続き |
| --- | ---: | ---: | --- |
| 4.57.6 / 0.18.1 | 0.608 秒 | 0.73% | `penguin. Blue` |
| 5.27.1 / 0.22.0 | 0.816 秒 | 0.75% | `penguin. Blue` |

どちらも最初の語は元の記憶と一致し、ピリオドの次のトークンは異なりました。変換時間はベースモデル、文脈数、入力長、実行環境で変わります。

Python から変換する場合は以下を実行します。

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from engramer import EngramAdapter

model_id = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
base = AutoModelForCausalLM.from_pretrained(model_id, use_safetensors=True)
memory = EngramAdapter.from_pretrained("./memory", tokenizer=tokenizer)
report = memory.save_lora_pretrained("./lora", base, rank=8)
print(report.rank, report.contexts, report.relative_error)
```

推論環境では以下のコードだけで利用できます。

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
base = AutoModelForCausalLM.from_pretrained(model_id, use_safetensors=True)
model = PeftModel.from_pretrained(base, "./lora").eval()
inputs = tokenizer("The mascot of Blue Mountain is a", return_tensors="pt")
ids = model.generate(**inputs, do_sample=False, max_new_tokens=3)
print(tokenizer.decode(ids[0], skip_special_tokens=True))
```

Transformers の組み込み機能を使う場合は `PeftModel.from_pretrained` の行を `base.load_adapter("./lora")` と `model = base.eval()` に置き換えます。同じ記憶の `LogitsProcessor` も付けると補正が重複します。

### 変換の仕組みと精度

各プロンプトの最終位置で、出力層に入るベクトルを $X$、記憶が返す補正を $Y$ に並べます。ベースモデルの順伝播と低ランクのリッジ回帰で次の目的関数を最小化します。

$$
\min_{A,B}\ \|X A^\top B^\top - Y\|_F^2 + \lambda \|B A\|_F^2,\quad
\lambda=\text{ridge}\cdot\|X\|_F^2/n.
$$

$n$ は変換に使う文脈数です。特異値分解で解くため逆伝播は行いません。補正が必要な出力列だけで回帰し、保存時に語彙全体に展開します。LoRA は入力ごとに働くため、未一致の文脈にも影響が出ます。

- 既定では保存済みの文脈から最大 256 件を使用します。超過時はシード 0 で抽出し、警告します。`max_contexts` を増やすと対象が広がり、計算量も増えます。
- `calibration_ids` にパディングなしのプロンプト ID 列を渡すと、指定した各プロンプトの**最後の位置**を使います。CLI では `--prompts prompts.txt` に 1 行 1 プロンプトで指定します。補正を抑えたい未一致の入力も混ぜると、補正 0 の例として扱います。
- `rank` は既定 8 で、文脈数、隠れ次元、補正対象のトークン種類数が上限です。`strength` は補正倍率、`ridge` は正則化の強さで、既定値はそれぞれ 1 と 0.001 です。
- `relative_error` は変換に用いた文脈上の相対誤差 $\|X A^\top B^\top - Y\|_F / \|Y\|_F$ です。未知の入力での生成精度は別途検証してください。
- 対象は線形の出力層を持つデコーダー専用の causal LM です。入力埋め込みと出力層が重みを共有するモデルでは [PEFT の警告](https://huggingface.co/docs/peft/en/package_reference/lora#weight-tying) が出る場合があります。入力埋め込みへの影響を避けるため、LoRA をマージせずに使ってください。

### 手持ちの LoRA に N-gram の完全一致補正を追加する

すでに学習した別の LoRA には、元の記憶を生成時に組み合わせられます。LoRA の再学習や変換は不要です。次の例では上記の `inputs`、`tokenizer` と、まだアダプターを適用していない `base` を使います。

```python
from peft import PeftModel
from engramer import EngramAdapter

model = PeftModel.from_pretrained(base, "./existing-lora").eval()
memory = EngramAdapter.from_pretrained("./memory", tokenizer=tokenizer)
ids = model.generate(
    **inputs,
    max_new_tokens=16,
    renormalize_logits=True,
    logits_processor=[memory.logits_processor(strength=0.5)],
)
```

## Engramer の使い方

### Python で生成する

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from engramer import EngramAdapter

model_id = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
adapter = EngramAdapter.from_pretrained("./memory", tokenizer=tokenizer)
model = AutoModelForCausalLM.from_pretrained(model_id, use_safetensors=True).eval()

inputs = tokenizer("The mascot of Blue Mountain is a", return_tensors="pt")
ids = model.generate(
    **inputs,
    logits_processor=[adapter.logits_processor(strength=1.0)],
    renormalize_logits=True,
    do_sample=False,
    max_new_tokens=3,
    pad_token_id=tokenizer.eos_token_id,
)
print(tokenizer.decode(ids[0], skip_special_tokens=True))
```

`from_pretrained` はディレクトリ、単一ファイル、またはルートに `engramer.safetensors` を置いた HF Hub モデルリポジトリの ID を受け取ります。Hub では `revision=` や `local_files_only=True` を指定できます。`tokenizer=` を渡すと、テキストから学習した場合は語彙と ID の対応を検証します。正規化や分割規則は同じ設定を使ってください。

### Python で学習する

```python
texts = ["The mascot of Blue Mountain is a penguin."]
adapter = EngramAdapter.fit_texts(texts, tokenizer, l1=0.05)
adapter.save_pretrained("./memory")
print(adapter.num_contexts, adapter.nnz)
print(adapter.lookup(tokenizer.encode("Blue Mountain is a", add_special_tokens=False)))
```

トークン ID が手元にある場合は `python -m pip install -e .` だけで学習できます。`fit` では語彙サイズのみ記録するため、ID の対応は呼び出し側で揃えます。

```python
from engramer import EngramAdapter

adapter = EngramAdapter.fit([[1, 2, 3], [4, 2, 5]], vocab_size=10)
assert set(adapter.lookup([1, 2])) == {3}
assert adapter.lookup([8, 9]) == {}
```

### 次のバイトを予測する

標準インストールで使える NumPy 版の予測器です。バイト列の末尾をハッシュ化した特徴から二次パラメータ化ロジスティック回帰で予測し、同じ文書から学習した Engramer の記憶で補正します。

```python
from engramer import BytePredictor

model = BytePredictor.fit(["The color is blue.", "The color is blue."])
probabilities = model.predict_proba(b"The color is ")
print(model.generate(b"The color is ", 5))  # b'blue.'
```

`fit` には文書ごとに区切った文字列またはバイト列を渡します。文字列は UTF-8 に変換します。入力と生成結果はバイト単位なので、文字の途中で切れることがあります。分類や PyTorch での比較手順は[実験用ガイド](benchmarks/sparse_heads/README.md)を参照してください。

## 補正の調整

| 引数 | 既定値 | 効果 |
| --- | ---: | --- |
| `min_order` | 2 | 一致に必要な最小トークン数。一般的な言い回しに反応しすぎるときは上げる |
| `max_order` | 5 | 検索する最長の文脈。長い固有名詞を区別するには上げる |
| `min_count` | 1 | 文脈の最低出現回数。2 以上で単発の文脈を除く |
| `l1` | 0.05 | 文脈ごとの平均損失に対する L1 係数。範囲は 0 より大きく 1 未満。大きいほど弱い候補が消えやすい |
| `strength` | 1.0 | 推論時の補正倍率。0 で無効。影響が強すぎる場合は 0.2〜0.5 から試す |

文書をまたぐ遷移は学習しません。`fit_texts` は BOS/EOS を自動追加しません。`fit` にはパディングを除いた ID 列を渡してください。プロンプトと学習文で空白やチャットテンプレートが変わると、末尾の ID 列が一致しない場合があります。

推論時は非ゼロ係数のある**最長一致の文脈だけ**を使います。一致しない行では元のスコアを保持します。短い文脈でも単一の候補しかないと補正が大きくなります。例えば語彙 49,152、`l1=0.05` では約 +13.75 です。文脈ごとに相対頻度を使うため、同じ文を一律に複製しても係数は強まりません。

バッチ・ビームごとに直近の ID を読み取ります。GPU 推論時は毎ステップ短い ID 列を CPU に転送するため、同期コストが生じます。ビーム探索では `renormalize_logits=True` を推奨します。

## 回帰の解き方

文脈を one-hot 特徴として扱います。ある文脈で観測した次トークン集合を $S$、その相対頻度を $f_i$、語彙サイズを $V$ とします。未観測の係数は 0 に固定し、各文脈で次の凸関数を最小化します。

$$
L(w)=\log\left(V-|S|+\sum_{i\in S}e^{w_i}\right)
-\sum_{i\in S} f_i w_i+\lambda\sum_{i\in S}|w_i|.
$$

正規化定数の逆数を $a$ とすると、L1 の最適性条件から次式が得られます。

$$
p_i=\operatorname{clip}(a, f_i-\lambda, f_i+\lambda),\qquad
(V-|S|)a+\sum_{i\in S}p_i=1,\qquad w_i=\log(p_i/a).
$$

まず正の下限が有効と仮定して $a$ を一括計算し、条件が合わない文脈だけ二分探索で解きます。$p_i=a$ の係数は厳密に 0 になり、保存対象から外れます。メモリは観測した文脈と候補の組数に応じて増えます。文脈数と語彙サイズの積にあたる密行列は作りません。

学習するのは記憶側の分布です。推論時はベースモデルのスコア $z_i$ に対して $z'_i=z_i+\text{strength}\cdot w_i$ を適用します。ベースモデルとの合成後の確率を直接最適化する方式ではありません。

## ベンチマークとテスト

```bash
python examples/benchmark.py --documents 5000 --runs 5
python -m pip install -e '.[test]'
python -m pytest -q
```

Intel Xeon Platinum 8573C、Python 3.12、Transformers 4.57.6、SmolLM2-135M のトークナイザーでの測定例です。乱数シード 42 で生成した合成テキストを使いました。

| 指標 | 測定値 |
| --- | ---: |
| 文書数 / トークン数 | 5,000 / 122,186 |
| `fit_texts` の中央値（5 回） | 0.49 秒 |
| 保存時間（1 回） | 0.041 秒 |
| 観測した組数 → 非ゼロ係数 | 119,483 → 107,803（9.8% 削減） |
| 保存ファイル | 2,662,472 バイト |

学習時間には語彙ハッシュの計算、トークン化、集計、回帰、ゼロ係数の除去を含みます。パッケージの読み込み、トークナイザーの取得・初期化、データ生成、保存、推論は含みません。実行時間と削減率はデータの重複度、文脈長、環境に依存します。テストはローカルで小型 GPT-2 を構築するためモデルのダウンロードは不要です。

### 広いコーパス・モデル出力のオンライン更新（保守的な設定）

通常の `OnlineMemory.create()` と `update()` は従来互換です。広いコーパスや
生成文を扱う場合は、短い接尾辞の衝突と自己強化に注意してください。外部の
独立した検証器で確認できない生成文を記憶へ戻さないでください。

```python
with OnlineMemory.create_guarded("memory-safe", vocab_size=len(tokenizer),
                                 tokenizer=tokenizer) as memory:
    # candidate_documents は検証器へ渡す候補文書の token IDs。
    accepted, rejected = memory.update_verified(
        candidate_documents, verifier=validate_document
    )
    # validate_document は tuple[int, ...] を受け取り bool を返す利用者実装。
    processor = memory.guarded_logits_processor(tokenizer=tokenizer)
```

初期設定は `min_order=4, max_order=5, min_count=2, strength=0.3`。
`update_verified` は False の文書を取り込みませんが、検証器自体の正確性は保証しません。
`min_count` は異なる文書数ではなく出現回数です。弱い強度でも自己強化は起こり得ます。
既存の知識を失わないことや、未見文章の品質を保証する設定ではありません。
大量の独立文書には `update_batched(sequences, batch_documents=256)` が使えます。
各バッチは個別にコミットされるため、途中の失敗で前のバッチは取り消されません。
SQLite のファイルは書き込み可能なローカルディスクに置き、書き手を一つにしてください。
OnlineMemory は WAL を使用し、独立した読み手は更新中もコミット済みの行を参照できます。
共有接続は直列化されます。接続の busy timeout は30秒です。旧DBを移行するときは
全接続を閉じ、一貫したSQLiteバックアップを取得してからOnlineMemoryで開いてください。
WALへの変更が失敗した場合はエラーを返します。稼働中のDB・WAL・SHMを個別コピー
したり削除したりせず、SQLiteのbackup APIで一貫したコピーを作成してください。
読み取り専用媒体へ配布する際は、書き込み可能なバックアップをDELETEジャーナルに変換してください。
WALでもすべてのSQLITE_BUSYがなくなるわけではありません。SQLite 3.51.3以上または
修正済み配布版の使用を推奨し、書き手・チェックポイントを並行実行しないでください。
[SQLite WALの制約](https://sqlite.org/wal.html)・[バックアップAPI](https://sqlite.org/backup.html)。
静的SSDエクスポートは完成済みDBをハードリンク、または対応環境（Linux/Windows）の
上書き禁止アトミックrenameで公開します。どちらも使えない場合は不完全なファイルを公開せず
失敗するため、まずローカルに保存してください。既存DBや残存サイドカーは上書きしません。
置き換え用のスナップショットは別ディレクトリに保存してください。
Google Drive/FUSE の書き込み動作は未検証です。

MiniLMEncoder.fingerprint はインスタンスから参照します。既定の識別子は変わりませんが、
独自サブクラスで以前誤って親の識別子を保存した索引は、元の正しいエンコーダと文書を使い
再構築してください。識別子の書き換えで検証を回避しないでください。
ローカルパスの識別子は内容のハッシュではありません。既存のSemanticGateは数字ラベル
（No. 42など）の否定特徴の変更により判定が変わり得るため、該当する用途では再校正をご検討ください。

チャットテンプレートを使う場合は `PromptIndex` / `SemanticIndex` の
`logits_processor(..., texts=[question], require_explicit_texts=True)` を使い、
質問文だけを渡してください。通常の接尾辞型プロセッサはテンプレート末尾で記憶に一致しない場合があります。
語彙ハッシュをオブジェクトIDと語彙数だけでキャッシュしないでください。同じ語彙数でID対応が変更されても検出できなくなります。
