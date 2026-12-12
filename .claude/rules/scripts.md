---
paths:
  - "scripts/**/*.py"
---

# Regra: Scripts

| | |
|---|---|
| **Onde** | `scripts/` |
| **Nome** | verbo: `build.py` |
| **Cabeçalho** | obrigatório: o que faz e o que precisa para rodar |

## Padrão obrigatório

- Rodam com `uv run python scripts/<nome>.py`, a partir da raiz.
- `argparse` para argumentos, com `help` em cada um.
- Caminhos a partir de `ROOT = Path(__file__).resolve().parents[1]`, nunca do diretório atual.
- Falha com `sys.exit("<mensagem que diz o que fazer>")` e código diferente de zero.
- `subprocess.run(..., check=True)` com lista de argumentos, nunca `shell=True`.
- Funções pequenas e `main()` protegido por `if __name__ == "__main__":`.

## Proibições

- Instalar pacote, baixar arquivo ou alterar configuração do Blender do usuário.
- Script que só funciona em um sistema operacional sem dizer isso no cabeçalho.
