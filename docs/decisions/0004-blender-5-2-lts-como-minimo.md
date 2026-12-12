# ADR 0004: Blender 5.2 LTS como versão mínima

- **Status:** Aceito
- **Data:** 2026-12-12

## Contexto

O formato de extensões existe desde o Blender 4.2. Entre 4.2 e 5.x houve mudanças de API e de Python (3.11 para 3.13). Suportar todas as versões exige testar em várias e evitar APIs novas. A versão LTS atual é a 5.2, lançada em julho de 2026 e com suporte até julho de 2028; a mais recente é a 5.3.

## Decisão

Todas as etapas declaram `blender_version_min = "5.2.0"`. O ambiente de testes usa `bpy==5.2.*`. `tests/test_manifests.py` garante o mesmo mínimo em todas.

## Alternativas consideradas

### Mínimo 4.2 (primeira versão com extensões)

- **Prós:** alcança quem ainda está em 4.x.
- **Contras:** duas linhas de Python e de API para testar; projeto novo sem usuários legados.
- **Por que não:** custo de compatibilidade sem demanda.

### Sempre a última versão (5.3)

- **Prós:** APIs mais novas.
- **Contras:** estúdios e artistas costumam ficar na LTS.
- **Por que não:** a LTS dá dois anos de estabilidade.

## Consequências

- **Positivas:** um alvo só, testado no CI; API e Python atuais.
- **Negativas:** quem usa 4.x não instala as extensões.

## Como reverter

Baixar o `blender_version_min` nos manifests e no teste, e adicionar ao CI uma matriz com o `bpy` da versão antiga.
