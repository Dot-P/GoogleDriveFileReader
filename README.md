# CLI 実行方法

このツールは `uv run` で実行します。

```bash
uv run python main.py <file_id>
```

例:

```bash
uv run python main.py 1AbCdEfGhIjKlMnOpQrStUvWxYz
```

必要に応じて、`uv run` の後ろに `main.py` の引数を追加できます（例: `--credentials`, `--max-chars`, `--oauth-port`）。

## token の取得方法（初回実行時）

初回実行時は OAuth 認証のため、ターミナルに認可用 URL が表示されます。

1. 表示された URL をブラウザで開く
2. Google の認可画面でアクセスを許可する
3. 最後に遷移した URL（通常は `http://localhost:8000/` で始まる）を確認し、`code` クエリパラメータの値をコピーする  
   例: `http://localhost:8000/?code=4/0AQSTg...&scope=https://www.googleapis.com/auth/drive.readonly`  
   この場合は `4/0AQSTg...` の部分が `code` です
4. ターミナルの `Enter the authorization code or redirect URL:` に貼り付ける

`localhost` への接続エラー（`ERR_CONNECTION_REFUSED`）が表示されても、URL に `code=...` が含まれていればその値で続行できます。  
認証が完了すると `token.json` が生成され、次回以降は再認証なしで実行できます（トークン期限切れ時は自動更新）。
