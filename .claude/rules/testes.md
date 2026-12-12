---
paths:
  - "tests/**/*.py"
---

# Regra: Testes

| | |
|---|---|
| **Onde** | `tests/wf_<etapa>/` para a etapa; `tests/test_*.py` para políticas da coleção |
| **Runner** | `pytest` com o módulo `bpy` do PyPI (ADR 0003) |
| **Nome do arquivo** | `test_<modulo do core>.py` ou `test_<acao do operator>.py` |

## Padrão obrigatório

- Nome do teste: `test_<unidade>_<cenario>_<resultado>`, em inglês. Ex.: `test_place_landscape_image_scales_display_size_by_aspect`.
- Funções soltas, sem classe. Estrutura arrange/act/assert separada por **linha em branco**, sem comentário `# Arrange`.
- Um comportamento por teste; variações do mesmo comportamento com `@pytest.mark.parametrize`.
- Teste de núcleo não abre cena e não usa fixture de Blender.
- Teste que toca o `.blend` declara `pytestmark = pytest.mark.blender` e usa a fixture `scene` (cena vazia de fábrica com a etapa registrada).
- A etapa é registrada **uma vez por sessão** (fixture `addon` em `tests/wf_<etapa>/conftest.py`); o `unregister` roda no fim e qualquer erro nele falha a suíte.
- Arquivos de entrada (imagem, malha) são **gerados no teste** em `tmp_path` (veja `make_image`). Nada binário no repositório.
- Operator é testado pela porta da frente: `bpy.ops.wf_<etapa>.<acao>(...)`. Caminho de erro: `pytest.raises(RuntimeError, match=<mensagem do report>)` e asserção de que nada foi criado.
- Comparação de float com `pytest.approx`.
- Dublês manuais e simples; sem biblioteca de mock para o Blender.

## Exemplo canônico

```python
def test_import_image_applies_scene_settings(scene, make_image):
    scene.wf_reference.target_height = 3.0
    scene.wf_reference.opacity = 0.25
    path = make_image("tall", 100, 200)

    bpy.ops.wf_reference.import_image(filepath=str(path))

    reference = bpy.data.objects["REF_tall"]
    assert reference.empty_display_size == pytest.approx(3.0)
    assert reference.location.z == pytest.approx(1.5)
```

## O que toda etapa testa

- Cada função pública do `core/`: caminho feliz e cada erro.
- Cada operator: resultado no `.blend`, aplicação das configurações da cena, contrato na saída, seleção final, idempotência quando rodado duas vezes, cada caminho de `CANCELLED` sem lixo.

## Proibições

- Enfraquecer asserção, `skip` ou `xfail` para ficar verde.
- Teste que depende da ordem de outro.
- Ler arquivo fora de `tmp_path` ou depender da configuração do Blender da máquina.

## Checklist

- [ ] Visto vermelho antes do verde
- [ ] `uv run pytest` inteiro verde
